#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #8 (Ban Selip Saat Hujan): Colab T4 hero-loop
renderer (Cycles).

Renders ONE hero loop from engine_v8.blend (bright white Jared Owen look)
at 720p / 32 samples with OIDN (Albedo + Normal passes), GPU OptiX
(fallback CUDA). Aborts loudly if no GPU is found — a CPU fallback would
take hours and is never what you want on Colab.

    Loop 1 (~10 s, 240 frames @24 fps): GROOVES — tyre rolls on a wet
        road, tread grooves channel water out; 6 water jets thrown
        backwards off the contact patch (alpha 0 -> 0.7), water film
        sheet over the asphalt. 3 camera angles, 80 frames each.
    Loop 2 (~10 s, 240 frames @24 fps): AQUAPLANING — water wedge piles
        up in front of the tyre (LiftDriver 0 -> 1), tyre lifts off the
        asphalt (0.55 -> 0.62) and rides on the water. 3 camera angles.
    Loop 3 (~10 s, 240 frames @24 fps): NEW VS WORN — split screen, new
        tyre (deep tread) vs worn tyre (shallow tread, TWI) side by side
        on the wet road. 3 camera angles.
    Stills (--stills): 2 thumbnail stills at 1440p / 64 samples —
        thumb_aqua (loop 2 set, lift = 1, side wedge camera — the Gate A
        top-rec thumbnail "BAN MELAYANG?") and thumb_tread (loop 1 set,
        macro grooves camera).
    Check (--check): 1 fast still per loop (16 samples) at a
        representative frame, for framing verification before the queue.

Frames are written straight to --out (a Drive folder on Colab), one file
per frame as it finishes, and already-rendered frames are SKIPPED on a
re-run (use_overwrite=False), so a disconnect mid-queue loses nothing and
the queue resumes where it stopped.

USAGE (inside Colab, after Blender is installed and the .blend is on disk):
    blender -b --python-exit-code 1 --python render_loops_v8.py -- \\
        --blend /content/engine_v8.blend --loop 1 \\
        --out /content/drive/MyDrive/Otomotif3D/Video08/loops/loop1

Smoke test (local CPU, 2 tiny frames — validates the script, not the look):
    blender -b --python-exit-code 1 --python render_loops_v8.py -- \\
        --blend engine_v8.blend --loop 1 --frames 2 --width 320 \\
        --height 180 --samples 8 --device CPU --out /tmp/loop1-smoke

Check still (local, Workbench — fast framing verification):
    blender -b --python-exit-code 1 --python render_loops_v8.py -- \\
        --blend engine_v8.blend --loop 1 --check --workbench \\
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
# TyreNew centre is (0, 0, 0.55), outer radius 0.55, road slab z=0;
# TireWorn centre is (1.5, 0, 0.535). The tyre rolls toward +X.
LOOP_CAMERAS = {
    "1": [((0.9, 1.6, 0.9), (0.0, 0.0, 0.45)),     # A macro tread grooves
          ((1.4, 2.2, 0.8), (0.3, 0.0, 0.3)),      # B side rear, water jets
          ((0.0, 0.6, 2.4), (0.0, 0.0, 0.5))],     # C top-down tread
    "2": [((0.4, 2.6, 0.7), (0.45, 0.0, 0.25)),    # A side cutaway, water wedge
          ((1.1, 1.8, 0.6), (0.0, 0.0, 0.35)),     # B macro tyre lifted off asphalt
          ((2.4, 4.5, 1.8), (0.0, 0.0, 0.5))],     # C wide tyre "swimming"
    "3": [((0.2, 4.2, 1.6), (0.75, 0.0, 0.55)),    # A split screen, both tyres
          ((0.7, 1.5, 1.0), (0.0, 0.0, 0.55)),     # B macro new tread
          ((2.2, 1.5, 1.0), (1.5, 0.0, 0.55))],    # C macro worn tread + TWI
}

# Representative frame for --check (one per loop, mid-segment). Loop 2
# checks the macro lift camera (segment 1) at lift ~0.5 — it is also the
# thumb_aqua camera family, so its framing must be proven before the queue.
CHECK_FRAME = {"1": 40, "2": 120, "3": 40}

# Per-loop object visibility (prefix match). RoadSlab / WaterFilm / Puddle
# are in every loop (the wet road is the stage); the rest is per-loop.
BASE_SET = ("RoadSlab", "WaterFilm", "Puddle")
LOOP_SETS = {
    "1": BASE_SET + ("TireNew", "TreadBarNew", "RimNew", "SpokeNew",
                     "HubNew", "GrooveNew", "WaterJet"),
    "2": BASE_SET + ("TireNew", "TreadBarNew", "RimNew", "SpokeNew",
                     "HubNew", "GrooveNew", "WaterWedge"),
    "3": BASE_SET + ("TireNew", "TreadBarNew", "RimNew", "SpokeNew",
                     "HubNew", "GrooveNew", "TireWorn", "TreadBarWorn",
                     "RimWorn", "SpokeWorn", "HubWorn"),
}
ALL_V8_PREFIXES = tuple(p for s in LOOP_SETS.values() for p in s)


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
    loops' sets. (AngleLabel / GasVolume / v1 engine meshes stay hidden,
    as saved.)"""
    want = LOOP_SETS[loop]
    for o in bpy.data.objects:
        if o.name.startswith(ALL_V8_PREFIXES):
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


def setup_loop1_jets():
    """Water jets fade in (alpha 0 -> 0.7) as the tyre gets up to speed;
    the water film sheet stays at its saved 0.45."""
    jet_mat = bpy.data.materials["WaterJetMat"]
    alpha = jet_mat.node_tree.nodes.get("Principled BSDF").inputs["Alpha"]
    for f, a in ((1, 0.0), (60, 0.7), (240, 0.7)):
        alpha.default_value = a
        alpha.keyframe_insert(data_path="default_value", frame=f)
    for fc in jet_mat.node_tree.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    print("[LOOP1] water jets alpha 0->0.7 keyed (f1-60)", flush=True)


def setup_loop2_lift(frame_start, nframes):
    """LiftDriver 0 -> 1 over the loop (drives tyre lift 0.55 -> 0.62 and
    water-wedge growth 0.3 -> 1.0 via the drivers in the .blend)."""
    lift = bpy.data.objects["LiftDriver"]
    for f, v in ((frame_start, 0.0), (frame_start + nframes - 1, 1.0)):
        lift["lift"] = v
        lift.keyframe_insert(data_path='["lift"]', frame=f)
    for fc in lift.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    print("[LOOP2] lift 0->1 keyed over %d frames" % nframes, flush=True)


def render_stills(scene, ctrl, args):
    """2 thumbnail stills (Gate A: aquaplaning hero + tread macro).
    Resolution/samples come from --width/--height/--samples: the notebook
    passes 2560/1440/64. Each still is one direct render, no keyframes."""
    os.makedirs(args.out, exist_ok=True)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.cycles.samples = args.samples
    scene.render.image_settings.file_format = "PNG"

    # Still A: aquaplaning hero — loop 2 set visible, side wedge camera,
    # lift = 1 (tyre riding on the water), angle 0. Gate A top-rec
    # thumbnail concept ("BAN MELAYANG?").
    set_loop_visibility("2")
    set_camera_segment(scene, "2", 0)
    bpy.data.objects["LiftDriver"]["lift"] = 1.0
    bpy.data.objects["LiftDriver"].update_tag()
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_aqua.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_aqua.png (side wedge camera, lift=1, angle 0)",
          flush=True)

    # Still B: tread macro — loop 1 set visible, jets at full alpha,
    # macro grooves camera, angle 0. NOTE: reset LiftDriver to 0 first —
    # the tyre's Z location is driven by lift, and still A left it at 1.
    set_loop_visibility("1")
    set_camera_segment(scene, "1", 0)
    bpy.data.objects["LiftDriver"]["lift"] = 0.0
    bpy.data.objects["LiftDriver"].update_tag()
    bpy.data.materials["WaterJetMat"].node_tree.nodes.get(
        "Principled BSDF").inputs["Alpha"].default_value = 0.7
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_tread.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_tread.png (macro grooves camera, jets=0.7, angle 0)",
          flush=True)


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
    if args.loop == "1":
        bpy.data.materials["WaterJetMat"].node_tree.nodes.get(
            "Principled BSDF").inputs["Alpha"].default_value = 0.7
    if args.loop == "2":
        bpy.data.objects["LiftDriver"]["lift"] = (f - 1) / float(FRAMES_PER_LOOP - 1)
        bpy.data.objects["LiftDriver"].update_tag()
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

    # --- fail fast if this is the WRONG .blend (v1, v2, or an older v8) ----
    missing = [n for n in ("TireNew", "RoadSlab", "WaterFilm",
                           "LiftDriver") if n not in bpy.data.objects]
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    white = (abs(bg.inputs[0].default_value[0] - 1.0) < 0.01
             and abs(bg.inputs[1].default_value - 1.0) < 0.01)
    if missing or not white:
        print("[FATAL] %s is not the Video #8 .blend (missing=%s, white=%s). "
              "Upload engine_v8.blend from the VM "
              "(~/workspace/otomotif-3d-indonesia/blender/) to Drive first."
              % (args.blend, missing, white), flush=True)
        sys.exit(3)
    print("[CHECK] engine_v8.blend confirmed (v8 objects present, white world)",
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
        setup_loop1_jets()
    elif args.loop == "2":
        setup_loop2_lift(args.frame_start,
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
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(root, "engine_v8_pbr.blend"))

    print("[RENDER] loop %s: frames %d-%d, %dx%d, %d samples, device %s"
          % (args.loop, scene.frame_start, scene.frame_end,
             args.width, args.height, args.samples,
             scene.cycles.device), flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] loop %s frames in %s" % (args.loop, args.out), flush=True)


if __name__ == "__main__":
    main()
