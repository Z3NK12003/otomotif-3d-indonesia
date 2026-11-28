#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #5 (Rem Cakram vs Tromol): Colab T4 hero-loop
renderer (Cycles).

Renders ONE hero loop from engine_v5.blend (bright white Jared Owen look)
at 720p / 32 samples with OIDN (Albedo + Normal passes), GPU OptiX
(fallback CUDA). Aborts loudly if no GPU is found — a CPU fallback would
take hours and is never what you want on Colab.

    Loop 1 (~10 s, 240 frames @24 fps): DISC — caliper cutaway, pads close
        in and bite the spinning disc (pads +/-0.0245 -> +/-0.0145,
        frames 60-120, hold to 180, release to 240); disc spins one full
        revolution over the loop. 3 camera angles, 80 frames each (hard cuts).
    Loop 2 (~10 s, 240 frames @24 fps): DRUM — cam rotates 0 -> 35 deg
        (frames 60-120) pushing both brake shoes outward against the drum
        wall, return springs hold them; hold to 180, release to 240.
        3 camera angles.
    Loop 3 (~10 s, 240 frames @24 fps): HEAT — side-by-side thermal
        heatmap comparison: HeatDriver 0 -> 1 over the loop. The disc
        ramp stops at orange (heat sheds to the air); the drum ramp runs
        to full red (heat trapped in the closed bowl). Clean ColorRamp
        shader (blue -> cyan -> orange -> red), NOT a glowing disc.
        3 camera angles.
    Stills (--stills): 2 thumbnail stills at 1440p / 64 samples —
        thumb_cutaway (default camera, angle 0, clean engine) and
        thumb_heat (side-by-side thermal view, heat = 1, drum red).
    Check (--check): 1 fast still per loop (16 samples) at a
        representative frame, for framing verification before the queue.

Frames are written straight to --out (a Drive folder on Colab), one file
per frame as it finishes, and already-rendered frames are SKIPPED on a
re-run (use_overwrite=False), so a disconnect mid-queue loses nothing and
the queue resumes where it stopped.

USAGE (inside Colab, after Blender is installed and the .blend is on disk):
    blender -b --python-exit-code 1 --python render_loops_v5.py -- \\
        --blend /content/engine_v5.blend --loop 1 \\
        --out /content/drive/MyDrive/Otomotif3D/Video05/loops/loop1

Smoke test (local CPU, 2 tiny frames — validates the script, not the look):
    blender -b --python-exit-code 1 --python render_loops_v5.py -- \\
        --blend engine_v5.blend --loop 1 --frames 2 --width 320 \\
        --height 180 --samples 8 --device CPU --out /tmp/loop1-smoke

Check still (local, Workbench — fast framing verification):
    blender -b --python-exit-code 1 --python render_loops_v5.py -- \\
        --blend engine_v5.blend --loop 1 --check --workbench \\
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
FRAMES_PER_LOOP = 240          # 10 s @ 24 fps
SEGMENT_FRAMES = 80            # 3 camera angles x 80 frames per loop

# (camera location, target location) per segment — hard cuts at frames
# 1 / 81 / 161, CONSTANT interpolation so the framing holds inside a segment.
# Disc centre (1.55, 0, 0.95); drum centre (3.05, 0, 0.95).
LOOP_CAMERAS = {
    "1": [((2.3, 2.4, 1.6), (1.55, 0.0, 1.24)),   # A macro caliper bite
          ((2.2, 3.0, 2.3), (1.30, 0.0, 1.60)),   # B master cylinder + hose
          ((2.8, 4.6, 1.8), (1.55, 0.0, 0.90))],  # C wide wheel
    "2": [((3.6, 1.6, 1.3), (3.05, 0.0, 0.95)),   # A cam + shoes macro (CLOSE)
          ((3.9, 1.9, 1.2), (3.20, -0.10, 1.00)), # B lever arm (paha ayam)
          ((4.2, 4.6, 1.9), (3.05, 0.0, 0.95))],  # C wide drum
    "3": [((2.3, 6.2, 2.2), (2.30, 0.0, 0.95)),   # A side-by-side thermal
          ((2.0, 1.7, 1.3), (1.55, 0.0, 0.95)),   # B disc heat close-up (CLOSE)
          ((3.5, 1.7, 1.3), (3.05, 0.0, 0.95))],  # C drum heat close-up (CLOSE)
}

# Representative frame for --check (one per loop). Loop 3 checks the disc
# close-up at heat ~0.5 (mid-ramp orange) — the heatmap must be proven
# before the queue.
CHECK_FRAME = {"1": 40, "2": 120, "3": 120}

# Per-loop object visibility (prefix match). Everything else stays as saved.
LOOP_SETS = {
    "1": ("BrakeDisc", "DiscVentMark", "DiscHub", "TireRing", "Caliper",
          "BrakePad", "CaliperPiston", "MasterCylinder", "BrakeLever",
          "BrakeHose", "ForkLeg"),
    "2": ("DrumShell", "DrumHub", "Axle", "BrakeShoe", "DrumCam",
          "CamLobe", "BrakeLeverArm", "ReturnSpring"),
    "3": ("DiscThermal", "DrumThermal", "Caliper"),
}
ALL_V5_PREFIXES = tuple(p for s in LOOP_SETS.values() for p in s)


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
    loops' sets. (AngleLabel / GasVolume stay hidden, as saved.)"""
    want = LOOP_SETS[loop]
    for o in bpy.data.objects:
        if o.name.startswith(ALL_V5_PREFIXES):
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


def setup_loop1_pads(nframes):
    """Pads close in (y +/-0.0245 -> +/-0.0145) + pistons follow, frames
    60-120, hold to 180, release to 240 (ends at rest = seamless loop).
    Disc spins one full revolution over the loop."""
    pad_f = bpy.data.objects["BrakePadF"]
    pad_b = bpy.data.objects["BrakePadB"]
    pis_f = bpy.data.objects["CaliperPistonF"]
    pis_b = bpy.data.objects["CaliperPistonB"]
    for obj, rest, closed in ((pad_f, 0.0245, 0.0145), (pad_b, -0.0245, -0.0145),
                              (pis_f, 0.05, 0.04), (pis_b, -0.05, -0.04)):
        for f, y in ((1, rest), (60, rest), (120, closed), (180, closed),
                     (240, rest)):
            if f > nframes:
                continue
            obj.location.y = y
            obj.keyframe_insert(data_path="location", frame=f)
        for fc in obj.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    disc = bpy.data.objects["BrakeDisc"]
    for f, ang in ((1, 0.0), (nframes, 2.0 * math.pi)):
        disc.rotation_euler.y = ang
        disc.keyframe_insert(data_path="rotation_euler", frame=f)
    for fc in disc.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    print("[LOOP1] pads +/-0.0245->+/-0.0145 (f60-120, hold, release f240)"
          " + disc 1 revolution", flush=True)


def setup_loop2_drum(nframes):
    """Cam rotates 0 -> 35 deg (frames 60-120), pushing both shoes outward
    (+/-0.01 in X, outer edge 0.29 -> 0.30 = the drum wall); hold to 180,
    release to 240 (ends at rest). The lever arm is parented to the cam,
    so it rides along."""
    cam = bpy.data.objects["DrumCam"]
    shoe_l = bpy.data.objects["BrakeShoeL"]
    shoe_r = bpy.data.objects["BrakeShoeR"]
    for f, ang in ((1, 0.0), (60, 0.0), (120, math.radians(35.0)),
                   (180, math.radians(35.0)), (240, 0.0)):
        if f > nframes:
            continue
        cam.rotation_euler.y = ang
        cam.keyframe_insert(data_path="rotation_euler", frame=f)
    for fc in cam.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    for obj, rest, out in ((shoe_l, 0.0, -0.01), (shoe_r, 0.0, 0.01)):
        for f, x in ((1, rest), (60, rest), (120, out), (180, out), (240, rest)):
            if f > nframes:
                continue
            obj.location.x = x
            obj.keyframe_insert(data_path="location", frame=f)
        for fc in obj.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    print("[LOOP2] cam 0->35deg + shoes +/-0.01 out (f60-120, hold,"
          " release f240)", flush=True)


def setup_loop3_heat(frame_start, nframes):
    """HeatDriver 0 -> 1 over the loop (drives both thermal ramps via the
    drivers in the .blend: disc stops at orange, drum runs to red)."""
    heat = bpy.data.objects["HeatDriver"]
    for f, v in ((frame_start, 0.0), (frame_start + nframes - 1, 1.0)):
        heat["heat"] = v
        heat.keyframe_insert(data_path='["heat"]', frame=f)
    for fc in heat.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    print("[LOOP3] heat 0->1 keyed over %d frames" % nframes, flush=True)


def render_stills(scene, ctrl, args):
    """2 thumbnail stills (Gate A: hero cutaway + heat moment).
    Resolution/samples come from --width/--height/--samples: the notebook
    passes 2560/1440/64. Each still is one direct render, no keyframes."""
    os.makedirs(args.out, exist_ok=True)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.cycles.samples = args.samples
    scene.render.image_settings.file_format = "PNG"

    # Still A: hero cutaway, default camera, angle 0, clean engine
    # (all per-loop sets hidden).
    for o in bpy.data.objects:
        if o.name.startswith(ALL_V5_PREFIXES):
            o.hide_render = True
    cam = scene.camera
    target = bpy.data.objects["CameraTarget"]
    cam.location = Vector((2.2, 6.0, 2.3))
    target.location = Vector((0.0, 0.0, 0.75))
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_cutaway.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_cutaway.png (default camera, angle 0)", flush=True)

    # Still B: heat moment — loop 3 set visible, side-by-side thermal
    # camera, heat = 1 (disc orange, drum red), angle 0.
    set_loop_visibility("3")
    set_camera_segment(scene, "3", 0)
    bpy.data.objects["HeatDriver"]["heat"] = 1.0
    bpy.data.objects["HeatDriver"].update_tag()
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_heat.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_heat.png (side-by-side thermal, heat=1, angle 0)",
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
    ctrl["angle"] = ((f - 1) * 720.0 / FRAMES_PER_LOOP) % 720.0
    ctrl.update_tag()
    if args.loop == "1":
        # Mid-bite: pads half-closed at frame 40 -> interpolate manually.
        t = max(0.0, min(1.0, (f - 60) / 60.0))
        bpy.data.objects["BrakePadF"].location.y = 0.0245 - 0.010 * t
        bpy.data.objects["BrakePadB"].location.y = -0.0245 + 0.010 * t
        bpy.data.objects["BrakeDisc"].rotation_euler.y = (f - 1) / 239.0 * 2.0 * math.pi
    elif args.loop == "2":
        # Mid-expansion at frame 120: cam 35 deg, shoes fully out.
        bpy.data.objects["DrumCam"].rotation_euler.y = math.radians(35.0)
        bpy.data.objects["BrakeShoeL"].location.x = -0.01
        bpy.data.objects["BrakeShoeR"].location.x = 0.01
    elif args.loop == "3":
        bpy.data.objects["HeatDriver"]["heat"] = (f - 1) / float(FRAMES_PER_LOOP - 1)
        bpy.data.objects["HeatDriver"].update_tag()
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

    # --- fail fast if this is the WRONG .blend (v1, or an older version) ----
    missing = [n for n in ("BrakeDisc", "Caliper", "DrumShell",
                           "BrakeShoeL", "HeatDriver") if n not in bpy.data.objects]
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    white = (abs(bg.inputs[0].default_value[0] - 1.0) < 0.01
             and abs(bg.inputs[1].default_value - 1.0) < 0.01)
    if missing or not white:
        print("[FATAL] %s is not the Video #5 .blend (missing=%s, white=%s). "
              "Upload engine_v5.blend from the VM "
              "(~/workspace/otomotif-3d-indonesia/blender/) to Drive first."
              % (args.blend, missing, white), flush=True)
        sys.exit(3)
    print("[CHECK] engine_v5.blend confirmed (v5 objects present, white world)",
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
        setup_loop1_pads(args.frames if args.frames else FRAMES_PER_LOOP)
    elif args.loop == "2":
        setup_loop2_drum(args.frames if args.frames else FRAMES_PER_LOOP)
    else:
        setup_loop3_heat(args.frame_start,
                          args.frames if args.frames else FRAMES_PER_LOOP)

    nframes = args.frames if args.frames else FRAMES_PER_LOOP
    keyframe_camera_segments(scene, args.loop, nframes)

    # Engine angle 0 -> 720 over the loop (same as v2: seamless, 720 == 0).
    for f in range(args.frame_start, args.frame_start + nframes):
        ctrl["angle"] = ((f - 1) * 720.0 / FRAMES_PER_LOOP) % 720.0
        ctrl.keyframe_insert(data_path='["angle"]', frame=f)
    ctrl["angle"] = 0.0

    scene.frame_start = args.frame_start
    scene.frame_end = args.frame_start + nframes - 1
    os.makedirs(args.out, exist_ok=True)
    scene.render.filepath = os.path.join(args.out, "frame_####")

    # ---- save the render-ready blend (record, not the source) -------------
    root = os.path.normpath(os.path.join(args.out, "..", ".."))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(root, "engine_v5_pbr.blend"))

    print("[RENDER] loop %s: frames %d-%d, %dx%d, %d samples, device %s"
          % (args.loop, scene.frame_start, scene.frame_end,
             args.width, args.height, args.samples,
             scene.cycles.device), flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] loop %s frames in %s" % (args.loop, args.out), flush=True)


if __name__ == "__main__":
    main()
