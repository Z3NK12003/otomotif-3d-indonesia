#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #6 (Kopling): Colab T4 hero-loop renderer (Cycles).

Renders ONE hero loop from engine_v6.blend (bright white Jared Owen look)
at 720p / 32 samples with OIDN (Albedo + Normal passes), GPU OptiX
(fallback CUDA). Aborts loudly if no GPU is found — a CPU fallback would
take hours and is never what you want on Colab.

    Loop 1 (~10 s, 240 frames @24 fps): ANATOMY — exploded view of the
        clutch plate stack floating and slowly rotating (1 revolution):
        clutch basket, alternating brown friction plates (kampas kopling)
        and silver steel plates, pressed by clutch springs. Plates explode
        apart (ClutchDriver sep 0->1 over the first 60 frames, then hold).
        3 camera angles, 80 frames each (hard cuts).
    Loop 2 (~10 s, 240 frames @24 fps): DISCONNECT — pressure-plate
        movement. Cable pulled (lift 0->1, frames 1-80): pressure plate
        lifts against spring pressure, gaps open between plates. Held
        (frames 81-160). Lever released (lift 1->0, frames 161-240):
        springs press the plates together and friction locks them.
        3 camera angles.
    Loop 3 (~10 s, 240 frames @24 fps): SLIPPING CLUTCH — side cutaway
        of the engine. Basket spins 10 revolutions; the hub (steel
        plates) lags more and more as ClutchDriver slip goes 0->1, so
        the steel plates rotate slower than the friction plates — worn
        kampas, RPM rises but speed doesn't. No graph/text is baked in;
        the RPM overlay is POST. 3 camera angles.
    Stills (--stills): 2 thumbnail stills at 1440p / 64 samples —
        thumb_cutaway (default camera, angle 0, clean engine) and
        thumb_clutch (macro exploded stack, sep=1, basket spun 90 deg).
    Check (--check): 1 fast still per loop (16 samples) at a
        representative frame, for framing verification before the queue.

Frames are written straight to --out (a Drive folder on Colab), one file
per frame as it finishes, and already-rendered frames are SKIPPED on a
re-run (use_overwrite=False), so a disconnect mid-queue loses nothing and
the queue resumes where it stopped.

USAGE (inside Colab, after Blender is installed and the .blend is on disk):
    blender -b --python-exit-code 1 --python render_loops_v6.py -- \\
        --blend /content/engine_v6.blend --loop 1 \\
        --out /content/drive/MyDrive/Otomotif3D/Video06/loops/loop1

Smoke test (local CPU, 2 tiny frames — validates the script, not the look):
    blender -b --python-exit-code 1 --python render_loops_v6.py -- \\
        --blend engine_v6.blend --loop 1 --frames 2 --width 320 \\
        --height 180 --samples 8 --device CPU --out /tmp/loop1-smoke

Check still (local, Workbench — fast framing verification):
    blender -b --python-exit-code 1 --python render_loops_v6.py -- \\
        --blend engine_v6.blend --loop 1 --check --workbench \\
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
LOOP1_SPIN_DEG = 360.0         # basket turns once over Loop 1 (slow orbit)
LOOP3_SPIN_DEG = 3600.0        # basket turns 10x over Loop 3 (fast slip)

# Clutch centre in the .blend (build_video06.py).
CLUTCH = (0.85, 0.0, 0.05)

# (camera location, target location) per segment — hard cuts at frames
# 1 / 81 / 161, CONSTANT interpolation so the framing holds inside a segment.
# Distances kept ~1.5-2.6u: the v7 lesson was that a 3.6u camera leaves the
# subject at ~25% of the frame.
LOOP_CAMERAS = {
    "1": [((3.0, 2.9, 1.55), (0.85, 0.05, 0.05)),  # A 3/4 view, floating stack
          ((2.5, 2.6, 0.6), (0.85, 0.1, 0.05)),    # B close-up: low side-front,
          # plate faces at an angle (head-on hid the stack behind the
          # pressure plate); target = centre of the exploded assembly
          ((3.7, 0.8, 0.55), (0.85, 0.05, 0.15))], # C side: springs + pressure plate
    "2": [((1.7, 1.8, 1.35), (0.85, 0.42, 1.0)),   # A cable pulled (lever)
          ((2.4, 2.6, 0.85), (0.85, 0.05, 0.1)),   # B pressure plate lifted, gaps open
          ((2.4, 2.5, 0.7), (0.85, 0.05, 0.05))],  # C pressing back, plates locked
    "3": [((3.7, 0.8, 0.55), (0.85, 0.05, 0.05)),  # A side cutaway, slipping plates
          ((2.4, 2.8, 1.2), (0.85, 0.0, 0.05)),    # B front 3/4, slipping stack
          ((1.7, 1.8, 1.35), (0.85, 0.42, 1.0))],  # C cable free-play adjust (lever)
}

# v1 default camera, used for the thumb_cutaway still (clean engine).
DEFAULT_CAM = ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))

# Representative frame for --check (one per loop, mid-segment). Loop 2
# checks segment 2 (lift = 1, gaps open); Loop 3 checks segment 2
# (slip ~0.5, speed difference clearly visible).
CHECK_FRAME = {"1": 40, "2": 120, "3": 120}

# Per-loop object visibility (prefix match). Everything else stays as saved.
# The basket set is shared by all three loops; the cable/lever set joins
# Loops 2 and 3. ClutchDriver never matches a prefix (it is an empty and
# would not render anyway).
LOOP_SETS = {
    "1": ("ClutchBasket", "ClutchFriction", "ClutchSteel", "ClutchHub",
          "ClutchSpring", "PressurePlate"),
    "2": ("ClutchBasket", "ClutchFriction", "ClutchSteel", "ClutchHub",
          "ClutchSpring", "PressurePlate",
          "ClutchCable", "ClutchLever", "ClutchPushrod"),
    "3": ("ClutchBasket", "ClutchFriction", "ClutchSteel", "ClutchHub",
          "ClutchSpring", "PressurePlate",
          "ClutchCable", "ClutchLever", "ClutchPushrod"),
}
ALL_V6_PREFIXES = tuple(p for s in LOOP_SETS.values() for p in s)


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
        if o.name.startswith(ALL_V6_PREFIXES):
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


def _key_prop(obj, prop, points, frame_start, nframes):
    """Keyframe a ClutchDriver custom prop from (frame_offset, value)
    points, clipped to the loop range, LINEAR interpolation."""
    end = frame_start + nframes - 1
    seen = set()
    kept = []
    for off, val in points:
        f = frame_start + off
        if f > end or f in seen:
            continue
        seen.add(f)
        kept.append((f, val))
    if (end, points[-1][1]) not in kept and end not in seen:
        kept.append((end, points[-1][1]))
    kept.sort()
    for f, v in kept:
        obj[prop] = v
        obj.keyframe_insert(data_path='["%s"]' % prop, frame=f)
    for fc in obj.animation_data.action.fcurves:
        if fc.data_path == '["%s"]' % prop:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    print("[DRV] %s keyed: %s" % (prop, kept), flush=True)


def setup_loop1_explode(frame_start, nframes):
    """Plates explode apart (sep 0->1 over the first 60 frames, then hold)
    while the basket turns one slow revolution."""
    drv = bpy.data.objects["ClutchDriver"]
    _key_prop(drv, "sep", [(0, 0.0), (59, 1.0), (nframes - 1, 1.0)],
              frame_start, nframes)
    _key_prop(drv, "spin", [(0, 0.0), (nframes - 1, LOOP1_SPIN_DEG)],
              frame_start, nframes)
    print("[LOOP1] sep 0->1 (first 60 frames), spin 0->360 deg", flush=True)


def setup_loop2_lift(frame_start, nframes):
    """Cable pulled (lift 0->1, frames 1-80), held (81-160), released
    (lift 1->0, frames 161-240): pressure plate lifts, gaps open, then
    the springs press the plates locked again."""
    drv = bpy.data.objects["ClutchDriver"]
    _key_prop(drv, "lift",
              [(0, 0.0), (79, 1.0), (159, 1.0), (nframes - 1, 0.0)],
              frame_start, nframes)
    print("[LOOP2] lift 0->1 (f1-80), hold (f81-160), 1->0 (f161-240)", flush=True)


def setup_loop3_slip(frame_start, nframes):
    """Basket spins 10 revolutions while slip goes 0->1: the hub (steel
    plates) lags further and further behind the friction plates."""
    drv = bpy.data.objects["ClutchDriver"]
    _key_prop(drv, "spin", [(0, 0.0), (nframes - 1, LOOP3_SPIN_DEG)],
              frame_start, nframes)
    _key_prop(drv, "slip", [(0, 0.0), (nframes - 1, 1.0)],
              frame_start, nframes)
    print("[LOOP3] spin 0->3600 deg, slip 0->1 over %d frames" % nframes,
          flush=True)


def render_stills(scene, ctrl, args):
    """2 thumbnail stills (Gate A: hero exploded stack + clean engine).
    Resolution/samples come from --width/--height/--samples: the notebook
    passes 2560/1440/64. Each still is one direct render, no keyframes."""
    os.makedirs(args.out, exist_ok=True)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.cycles.samples = args.samples
    scene.render.image_settings.file_format = "PNG"
    drv = bpy.data.objects["ClutchDriver"]

    # Still A: hero cutaway, default camera, TDC (angle 0), clean engine
    # (all per-loop sets hidden).
    for o in bpy.data.objects:
        if o.name.startswith(ALL_V6_PREFIXES):
            o.hide_render = True
    cam = scene.camera
    target = bpy.data.objects["CameraTarget"]
    cam.location = Vector(DEFAULT_CAM[0])
    target.location = Vector(DEFAULT_CAM[1])
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_cutaway.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_cutaway.png (default camera, angle 0)", flush=True)

    # Still B: clutch moment — loop 1 set visible, macro stack camera,
    # plates exploded (sep=1), basket spun a quarter turn, angle 0.
    set_loop_visibility("1")
    set_camera_segment(scene, "1", 0)
    drv["sep"] = 1.0
    drv["spin"] = 90.0
    drv.update_tag()
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_clutch.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_clutch.png (macro stack camera, sep=1, spin=90 deg, angle 0)",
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
    drv = bpy.data.objects["ClutchDriver"]
    if args.loop == "1":
        drv["sep"] = min(1.0, (f - 1) / 59.0)
        drv["spin"] = (f - 1) / float(FRAMES_PER_LOOP - 1) * LOOP1_SPIN_DEG
    elif args.loop == "2":
        if f <= SEGMENT_FRAMES:
            drv["lift"] = (f - 1) / 79.0
        elif f <= 2 * SEGMENT_FRAMES:
            drv["lift"] = 1.0
        else:
            drv["lift"] = (FRAMES_PER_LOOP - f) / 79.0
    else:
        drv["spin"] = (f - 1) / float(FRAMES_PER_LOOP - 1) * LOOP3_SPIN_DEG
        drv["slip"] = (f - 1) / float(FRAMES_PER_LOOP - 1)
    drv.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "loop%s_check.png" % args.loop)
    bpy.ops.render.render(write_still=True)
    print("[CHECK] loop%s_check.png (frame %d, segment %d, angle %.0f, "
          "sep %.2f lift %.2f slip %.2f spin %.0f)"
          % (args.loop, f, seg + 1, ctrl["angle"], drv["sep"], drv["lift"],
             drv["slip"], drv["spin"]), flush=True)


def main():
    args = parse_args()
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    ctrl = bpy.data.objects["EngineDriver"]

    # --- fail fast if this is the WRONG .blend (v1, or another video) ------
    missing = [n for n in ("ClutchBasket", "ClutchFriction1", "PressurePlate",
                           "ClutchDriver") if n not in bpy.data.objects]
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    white = (abs(bg.inputs[0].default_value[0] - 1.0) < 0.01
             and abs(bg.inputs[1].default_value - 1.0) < 0.01)
    if missing or not white:
        print("[FATAL] %s is not the Video #6 .blend (missing=%s, white=%s). "
              "Upload engine_v6.blend from the VM "
              "(~/workspace/otomotif-3d-indonesia/blender/) to Drive first."
              % (args.blend, missing, white), flush=True)
        sys.exit(3)
    print("[CHECK] engine_v6.blend confirmed (v6 objects present, white world)",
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
    nframes = args.frames if args.frames else FRAMES_PER_LOOP
    if args.loop == "1":
        setup_loop1_explode(args.frame_start, nframes)
    elif args.loop == "2":
        setup_loop2_lift(args.frame_start, nframes)
    else:
        setup_loop3_slip(args.frame_start, nframes)

    keyframe_camera_segments(scene, args.loop, nframes)
    keyframe_angle(ctrl, args.frame_start, nframes)

    scene.frame_start = args.frame_start
    scene.frame_end = args.frame_start + nframes - 1
    os.makedirs(args.out, exist_ok=True)
    scene.render.filepath = os.path.join(args.out, "frame_####")

    # ---- save the render-ready blend (record, not the source) -------------
    root = os.path.normpath(os.path.join(args.out, "..", ".."))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(root, "engine_v6_pbr.blend"))

    print("[RENDER] loop %s: frames %d-%d, %dx%d, %d samples, device %s"
          % (args.loop, scene.frame_start, scene.frame_end,
             args.width, args.height, args.samples,
             scene.cycles.device), flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] loop %s frames in %s" % (args.loop, args.out), flush=True)


if __name__ == "__main__":
    main()
