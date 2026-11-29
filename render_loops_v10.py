#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #10 (Diesel vs Bensin): Colab T4 hero-loop
renderer (Cycles).

Renders ONE hero loop from engine_v10.blend (bright white Jared Owen look)
at 720p / 32 samples with OIDN (Albedo + Normal passes), GPU OptiX
(fallback CUDA). Aborts loudly if no GPU is found — a CPU fallback would
take hours and is never what you want on Colab.

    Loop 1 (~10 s, 240 frames @24 fps): COMPRESSION — two pistons rise
        side by side to TDC. Petrol stops lower (clearance ~0.05, ~10:1);
        diesel rises higher (clearance ~0.025, ~16-20:1) and its chamber
        air glows orange from compression heat (DieselDriver heat 0 -> 1).
        3 camera angles, 80 frames each (hard cuts).
    Loop 2 (~10 s, 240 frames @24 fps): PETROL IGNITION — spark plug
        flashes blue at TDC (angle 360, frame ~121), flame kernel grows
        as the flame front expands and the piston is driven down.
        3 camera angles.
    Loop 3 (~10 s, 240 frames @24 fps): DIESEL IGNITION — glow plug
        pre-heats (glow 0 -> 1), injector sprays a solar mist into the
        hot air at TDC (spray 0 -> 1), the mist auto-ignites (heat 0 -> 1)
        with no spark at all. Glow plug switches off once running.
        3 camera angles.
    Stills (--stills): 2 thumbnail stills at 1440p / 64 samples —
        thumb_duel (wide, both engines at TDC, clean metal) and
        thumb_diesel (macro injector spray, glow = 1, spray = 1, heat = 1).
    Check (--check): 1 fast still per loop (16 samples) at a
        representative frame, for framing verification before the queue.

Frames are written straight to --out (a Drive folder on Colab), one file
per frame as it finishes, and already-rendered frames are SKIPPED on a
re-run (use_overwrite=False), so a disconnect mid-queue loses nothing and
the queue resumes where it stopped.

USAGE (inside Colab, after Blender is installed and the .blend is on disk):
    blender -b --python-exit-code 1 --python render_loops_v10.py -- \\
        --blend /content/engine_v10.blend --loop 1 \\
        --out /content/drive/MyDrive/Otomotif3D/Video10/loops/loop1

Smoke test (local CPU, 2 tiny frames — validates the script, not the look):
    blender -b --python-exit-code 1 --python render_loops_v10.py -- \\
        --blend engine_v10.blend --loop 1 --frames 2 --width 320 \\
        --height 180 --samples 8 --device CPU --out /tmp/loop1-smoke

Check still (local, Workbench — fast framing verification):
    blender -b --python-exit-code 1 --python render_loops_v10.py -- \\
        --blend engine_v10.blend --loop 1 --check --workbench \\
        --width 640 --height 360 --out /tmp/check1

OUTPUT: frame_####.png sequence in --out (assemble with ffmpeg, see notebook).
"""
import argparse
import math
import os
import sys

import bpy
from mathutils import Vector

FPS = 24
FRAMES_PER_LOOP = 240          # 10 s @ 24 fps, angle 0 -> 720 (3 deg/frame)
ANGLE_PER_FRAME = 720.0 / FRAMES_PER_LOOP
SEGMENT_FRAMES = 80            # 3 camera angles x 80 frames per loop

# (camera location, target location) per segment — hard cuts at frames
# 1 / 81 / 161, CONSTANT interpolation so the framing holds inside a segment.
# Scene centre is x = -0.5 (petrol engine at 0, diesel module at -1.35).
LOOP_CAMERAS = {
    "1": [((0.6, 3.4, 1.9), (-0.5, 0.0, 1.35)),    # A macro two pistons at TDC
          ((0.8, 4.2, 1.3), (-0.5, 0.0, 1.1)),     # B side cutaway two chambers
          ((1.8, 6.5, 2.4), (-0.5, 0.0, 0.9))],    # C wide both engines
    "2": [((0.9, 2.4, 1.7), (0.0, -0.05, 1.55)),   # A macro plug gap (spark)
          ((1.1, 2.6, 1.3), (0.0, 0.0, 1.3)),      # B flame kernel in cylinder
          ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))],    # C wide petrol engine
    "3": [((-0.5, 2.4, 1.7), (-1.25, -0.05, 1.55)),  # A macro injector spray
          ((-0.6, 2.2, 1.9), (-1.49, -0.05, 1.65)),  # B glow plug close-up
          ((0.3, 6.5, 2.4), (-0.7, 0.0, 0.9))],     # C wide diesel + petrol
}

# Representative frame for --check (one per loop, mid-segment). Loop 2
# checks just after the spark (frame 130, segment 2) — the kernel must be
# visible. Loop 3 checks at frame 130 (segment 2, glow-plug camera) with
# the spray just fired and the glow plug lit.
CHECK_FRAME = {"1": 40, "2": 130, "3": 130}

# Per-loop object visibility (prefix match). Everything else stays as saved.
# GasVolume is the petrol chamber volume (v1 object); it belongs to Loop 1
# only (compression comparison). DieselPiston* covers DieselPistonRing1/2.
LOOP_SETS = {
    "1": ("DieselLiner", "DieselPiston", "DieselHead", "DieselGlowPlug",
          "DieselInjector", "DieselHeatVolume", "DieselBase", "DieselBlock",
          "GasVolume"),
    "2": ("SparkFlash", "PetrolFlameKernel"),
    "3": ("DieselLiner", "DieselPiston", "DieselHead", "DieselGlowPlug",
          "DieselInjector", "DieselSpray", "DieselHeatVolume", "DieselBase",
          "DieselBlock"),
}
ALL_V10_PREFIXES = tuple(p for s in LOOP_SETS.values() for p in s)


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--blend", required=True)
    p.add_argument("--loop", choices=["1", "2", "3"], default="1")
    p.add_argument("--stills", action="store_true",
                   help="render the 2 thumbnail stills instead of a loop")
    p.add_argument("--check", action="store_true",
                   help="render 1 fast still for framing verification")
    p.add_argument("--workbench", action="store_true",
                   help="use Workbench for --check (fast local validation)")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=None,
                   help="override frame count (default 240)")
    p.add_argument("--frame-start", type=int, default=1)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--samples", type=int, default=32)
    p.add_argument("--device", default="AUTO",
                   choices=["AUTO", "OPTIX", "CUDA", "CPU"])
    return p.parse_args(argv)


def configure_gpu(scene, device_pref):
    """Mirror the ITM renderer: OptiX first, then CUDA. Abort if no GPU
    unless the caller explicitly asked for CPU (smoke test only)."""
    prefs = bpy.context.preferences.addons["cycles"].preferences
    if device_pref == "CPU":
        scene.cycles.device = "CPU"
        print("[DEVICE] Forced CPU (smoke test)", flush=True)
        return "CPU"
    order = ("OPTIX", "CUDA") if device_pref == "AUTO" else (device_pref,)
    for backend in order:
        try:
            prefs.compute_device_type = backend
            prefs.get_devices()
            gpus = [d for d in prefs.devices if d.type == backend]
            if gpus:
                for d in prefs.devices:
                    d.use = (d.type == backend)
                scene.cycles.device = "GPU"
                print("[DEVICE] GPU backend=%s devices=%s"
                      % (backend, [d.name for d in gpus]), flush=True)
                return backend
        except Exception as e:  # noqa: BLE001 - try next backend
            print("[DEVICE] backend %s failed: %s" % (backend, e), flush=True)
    print("[DEVICE] FATAL: no GPU found. On Colab: Runtime > Change runtime "
          "type > T4 GPU, then re-run. Refusing CPU fallback.", flush=True)
    sys.exit(2)


def set_loop_visibility(loop):
    """Show only the objects that belong to this loop; hide the other two
    loops' sets. (AngleLabel / GasVolume stay hidden, as saved — except
    GasVolume, which Loop 1 unhides via its set.)"""
    want = LOOP_SETS[loop]
    for o in bpy.data.objects:
        if o.name.startswith(ALL_V10_PREFIXES):
            o.hide_render = not o.name.startswith(want)
    print("[VIS] loop %s set visible: %s" % (loop, want), flush=True)


def set_camera_segment(scene, loop, seg_index):
    """Jump the camera + its TRACK_TO target to one segment's framing.
    Keyframes use CONSTANT interpolation (hard cuts, static framing)."""
    cam = scene.camera
    target = bpy.data.objects["CameraTarget"]
    loc, tgt = LOOP_CAMERAS[loop][seg_index]
    cam.location = Vector(loc)
    target.location = Vector(tgt)
    bpy.context.view_layer.update()


def keyframe_camera_segments(scene, loop, nframes):
    """Keyframe camera + target at segment boundaries (frames 1, 81, 161)
    with CONSTANT interpolation."""
    cam = scene.camera
    target = bpy.data.objects["CameraTarget"]
    for seg_index, f in enumerate((1, SEGMENT_FRAMES + 1, 2 * SEGMENT_FRAMES + 1)):
        if f > nframes:
            break
        loc, tgt = LOOP_CAMERAS[loop][seg_index]
        cam.location = Vector(loc)
        target.location = Vector(tgt)
        cam.keyframe_insert(data_path="location", frame=f)
        target.keyframe_insert(data_path="location", frame=f)
    for o in (cam, target):
        for fc in o.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"
    bpy.context.view_layer.update()
    print("[CAM] loop %s: 3 segments keyed (frames 1/%d/%d, CONSTANT)"
          % (loop, SEGMENT_FRAMES + 1, 2 * SEGMENT_FRAMES + 1), flush=True)


def keyframe_angle(ctrl, frame_start, nframes):
    for f in range(frame_start, frame_start + nframes):
        ctrl["angle"] = ((f - 1) * ANGLE_PER_FRAME) % 720.0
        ctrl.keyframe_insert(data_path='["angle"]', frame=f)
    ctrl["angle"] = 0.0


def keyframe_diesel_prop(prop, keys):
    """Keyframe one DieselDriver 0..1 prop: keys = [(frame, value), ...].
    LINEAR interpolation."""
    diesel = bpy.data.objects["DieselDriver"]
    for f, v in keys:
        diesel[prop] = v
        diesel.keyframe_insert(data_path='["%s"]' % prop, frame=f)
    for fc in diesel.animation_data.action.fcurves:
        if fc.data_path == '["%s"]' % prop:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    print("[DIESEL] %s keyed: %s" % (prop, keys), flush=True)


def setup_loop1_heat(frame_start, nframes):
    """Chamber air glows from compression heat (heat 0 -> 1 over the loop).
    The diesel piston reaches TDC twice (angle 0/360/720); the glow peaks
    with each compression."""
    keyframe_diesel_prop("heat", [(frame_start, 0.0),
                                  (frame_start + nframes - 1, 1.0)])


def setup_loop2_spark_and_kernel():
    """Spark flash at TDC (angle 360 == frame 121): emission 0 -> 800 for
    a few frames, then off. Flame kernel grows 0.2 -> 1.0 as the piston is
    driven down (frames 121-181), then shrinks back as the cycle returns."""
    spark_mat = bpy.data.materials["SparkFlashMat"]
    em = spark_mat.node_tree.nodes.get("Emission")
    strength = em.inputs["Strength"]
    for f, s in ((1, 0.0), (118, 0.0), (121, 800.0), (125, 800.0),
                 (135, 0.0), (240, 0.0)):
        strength.default_value = s
        strength.keyframe_insert(data_path="default_value", frame=f)
    for fc in spark_mat.node_tree.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"

    kernel = bpy.data.objects["PetrolFlameKernel"]
    for f, s in ((1, 0.2), (118, 0.2), (181, 1.0), (240, 0.2)):
        kernel.scale = (s, s, s)
        kernel.keyframe_insert(data_path="scale", frame=f)
    for fc in kernel.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    print("[LOOP2] spark flash f121-125 + flame kernel 0.2->1.0 keyed",
          flush=True)


def setup_loop3_diesel_ignition(frame_start, nframes):
    """Glow plug pre-heats (0 -> 1, frames 1-60), injector sprays at TDC
    (angle 360 == frame 121; spray 0 -> 1 over frames 118-130), the mist
    auto-ignites (heat 0 -> 1, frames 121-180), then spray stops and the
    glow plug switches off once the engine is running."""
    keyframe_diesel_prop("glow", [(frame_start, 0.0), (60, 1.0),
                                  (180, 1.0), (210, 0.0), (240, 0.0)])
    keyframe_diesel_prop("spray", [(frame_start, 0.0), (118, 0.0),
                                   (130, 1.0), (180, 1.0), (200, 0.0),
                                   (240, 0.0)])
    keyframe_diesel_prop("heat", [(frame_start, 0.0), (121, 0.0),
                                  (180, 1.0), (210, 0.0), (240, 0.0)])


def render_stills(scene, ctrl, args):
    """2 thumbnail stills (Gate A: side-by-side duel + diesel ignition).
    Resolution/samples come from --width/--height/--samples: the notebook
    passes 2560/1440/64. Each still is one direct render, no keyframes."""
    os.makedirs(args.out, exist_ok=True)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.cycles.samples = args.samples
    scene.render.image_settings.file_format = "PNG"

    # Still A: the duel — both engines at TDC (angle 0), clean metal
    # (heat volumes hidden), wide camera. This is the Gate A top-rec
    # thumbnail (side-by-side split).
    for o in bpy.data.objects:
        if o.name.startswith(ALL_V10_PREFIXES):
            o.hide_render = True
    for prefix in ("DieselLiner", "DieselPiston", "DieselHead",
                   "DieselGlowPlug", "DieselInjector", "DieselBase",
                   "DieselBlock"):
        for o in bpy.data.objects:
            if o.name.startswith(prefix):
                o.hide_render = False
    set_camera_segment(scene, "1", 2)  # wide both engines
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_duel.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_duel.png (wide, both engines, angle 0)", flush=True)

    # Still B: diesel ignition — Loop 3 set visible, macro injector camera,
    # glow = 1, spray = 1, heat = 1, angle 360 (TDC, injection moment).
    set_loop_visibility("3")
    set_camera_segment(scene, "3", 0)
    diesel = bpy.data.objects["DieselDriver"]
    diesel["glow"] = 1.0
    diesel["spray"] = 1.0
    diesel["heat"] = 1.0
    diesel.update_tag()
    ctrl["angle"] = 360.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_diesel.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_diesel.png (macro injector, glow=spray=heat=1, "
          "angle 360)", flush=True)


def render_check(scene, ctrl, args):
    """1 fast still for framing verification: the loop's set visible,
    its segment camera, animation state at the representative frame."""
    f = CHECK_FRAME[args.loop]
    os.makedirs(args.out, exist_ok=True)
    if args.workbench:
        scene.render.engine = "BLENDER_WORKBENCH"
        print("[CHECK] Workbench still", flush=True)
    else:
        scene.cycles.samples = 16
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.image_settings.file_format = "PNG"
    set_loop_visibility(args.loop)
    seg = 0 if f <= SEGMENT_FRAMES else (1 if f <= 2 * SEGMENT_FRAMES else 2)
    set_camera_segment(scene, args.loop, seg)
    ctrl["angle"] = ((f - 1) * ANGLE_PER_FRAME) % 720.0
    ctrl.update_tag()
    diesel = bpy.data.objects["DieselDriver"]
    if args.loop == "1":
        diesel["heat"] = (f - 1) / float(FRAMES_PER_LOOP - 1)
    elif args.loop == "2":
        spark_mat = bpy.data.materials["SparkFlashMat"]
        em = spark_mat.node_tree.nodes.get("Emission")
        em.inputs["Strength"].default_value = 800.0 if 121 <= f <= 125 else 0.0
        kernel = bpy.data.objects["PetrolFlameKernel"]
        s = 0.2 if f <= 118 else min(1.0, 0.2 + 0.8 * (f - 118) / 63.0)
        kernel.scale = (s, s, s)
    else:
        diesel["glow"] = 1.0 if f >= 60 else (f - 1) / 59.0
        diesel["spray"] = 0.0 if f <= 118 else min(1.0, (f - 118) / 12.0)
        diesel["heat"] = 0.0 if f <= 121 else min(1.0, (f - 121) / 59.0)
    diesel.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "loop%s_check.png" % args.loop)
    bpy.ops.render.render(write_still=True)
    print("[CHECK] loop%s_check.png (frame %d, segment %d, angle %.0f)"
          % (args.loop, f, seg + 1, ctrl["angle"]), flush=True)


def main():
    args = parse_args()
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    ctrl = bpy.data.objects["EngineDriver"]

    # --- fail fast if this is the WRONG .blend (v1, v2, or an older v10) ---
    missing = [n for n in ("DieselLiner", "DieselPiston", "DieselInjectorBody",
                           "DieselGlowPlugTip", "DieselDriver", "SparkFlash",
                           "PetrolFlameKernel") if n not in bpy.data.objects]
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    white = (abs(bg.inputs[0].default_value[0] - 1.0) < 0.01
             and abs(bg.inputs[1].default_value - 1.0) < 0.01)
    if missing or not white:
        print("[FATAL] %s is not the Video #10 .blend (missing=%s, white=%s). "
              "Upload engine_v10.blend from the VM "
              "(~/workspace/otomotif-3d-indonesia/blender/) to Drive first."
              % (args.blend, missing, white), flush=True)
        sys.exit(3)
    print("[CHECK] engine_v10.blend confirmed (v10 objects present, white world)",
          flush=True)

    # --- QC label is a verification artifact: never in the hero render -----
    bpy.data.objects["AngleLabel"].hide_render = True
    bpy.data.objects["GasVolume"].hide_render = True

    # --- Cycles, 720p/32, OIDN with Albedo + Normal passes -----------------
    scene.render.engine = "CYCLES"
    scene.cycles.samples = args.samples
    scene.cycles.use_denoising = True
    scene.cycles.denoiser = "OPENIMAGEDENOISE"
    try:
        scene.cycles.denoising_input_passes = "RGB_ALBEDO_NORMAL"
    except Exception:
        pass
    for vl in scene.view_layers:
        try:
            vl.cycles.use_denoising_albedo = True
            vl.cycles.use_denoising_normal = True
        except Exception:
            pass
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    # Resume-safe: already-rendered frames are skipped on a re-run, so a
    # disconnect mid-queue loses nothing and the queue restarts cleanly.
    scene.render.use_overwrite = False

    # Workbench check stills need no GPU at all; Cycles checks and all
    # real renders go through the GPU gate below.
    if not (args.check and args.workbench):
        configure_gpu(scene, args.device)

    if args.check:
        render_check(scene, ctrl, args)
        print("[DONE] check still in %s" % args.out, flush=True)
        return

    if args.stills:
        render_stills(scene, ctrl, args)
        print("[DONE] stills in %s" % args.out, flush=True)
        return

    set_loop_visibility(args.loop)
    if args.loop == "1":
        setup_loop1_heat(args.frame_start,
                         args.frames if args.frames else FRAMES_PER_LOOP)
    elif args.loop == "2":
        setup_loop2_spark_and_kernel()
    else:
        setup_loop3_diesel_ignition(args.frame_start,
                                    args.frames if args.frames else FRAMES_PER_LOOP)

    nframes = args.frames if args.frames else FRAMES_PER_LOOP
    keyframe_camera_segments(scene, args.loop, nframes)
    keyframe_angle(ctrl, args.frame_start, nframes)

    scene.frame_start = args.frame_start
    scene.frame_end = args.frame_start + nframes - 1
    os.makedirs(args.out, exist_ok=True)
    scene.render.filepath = os.path.join(args.out, "frame_####")

    # ---- save the render-ready blend (record, not the source) -------------
    root = os.path.normpath(os.path.join(args.out, "..", ".."))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(root, "engine_v10_pbr.blend"))

    print("[RENDER] loop %s: frames %d-%d, %dx%d, %d samples, device %s"
          % (args.loop, scene.frame_start, scene.frame_end,
             args.width, args.height, args.samples,
             scene.cycles.device), flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] loop %s frames in %s" % (args.loop, args.out), flush=True)


if __name__ == "__main__":
    main()
