#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #9 (ABS): Colab T4 hero-loop renderer (Cycles).

Renders ONE hero loop from engine_v9.blend (bright white Jared Owen look)
at 720p / 32 samples with OIDN (Albedo + Normal passes), GPU OptiX
(fallback CUDA). Aborts loudly if no GPU is found — a CPU fallback would
take hours and is never what you want on Colab.

    Loop 1 (~10 s, 240 frames @24 fps): WET COMPARISON — locked wheel vs
        ABS wheel on a wet road. The locked wheel spins, then locks at
        ~frame 60 and slides; the ABS wheel keeps rotating with a pulsing
        rhythm. 3 camera angles, 80 frames each (hard cuts).
    Loop 2 (~10 s, 240 frames @24 fps): SENSOR + MODULE — tone ring and
        wheel-speed sensor on the ABS hub, ABS module pulsing brake
        pressure (PulseDriver 0..1, pulse-LED emission 6*pulse).
        3 camera angles.
    Loop 3 (~10 s, 240 frames @24 fps): MODULATOR CUTAWAY — solenoid
        valves riding up and down on the pulse (base + 0.03*pulse),
        return pump, accumulator, blue oil channels. 3 camera angles.
    Stills (--stills): 2 thumbnail stills at 1440p / 64 samples —
        thumb_cutaway (default camera, angle 0, clean engine) and
        thumb_abs (locked-wheel macro camera, wheel locked mid-slide).
    Check (--check): 1 fast still per loop (16 samples) at a
        representative frame, for framing verification before the queue.

Frames are written straight to --out (a Drive folder on Colab), one file
per frame as it finishes, and already-rendered frames are SKIPPED on a
re-run (use_overwrite=False), so a disconnect mid-queue loses nothing and
the queue resumes where it stopped.

USAGE (inside Colab, after Blender is installed and the .blend is on disk):
    blender -b --python-exit-code 1 --python render_loops_v9.py -- \\
        --blend /content/engine_v9.blend --loop 1 \\
        --out /content/drive/MyDrive/Otomotif3D/Video09/loops/loop1

Smoke test (local CPU, 2 tiny frames — validates the script, not the look):
    blender -b --python-exit-code 1 --python render_loops_v9.py -- \\
        --blend engine_v9.blend --loop 1 --frames 2 --width 320 \\
        --height 180 --samples 8 --device CPU --out /tmp/loop1-smoke

Check still (local, Workbench — fast framing verification):
    blender -b --python-exit-code 1 --python render_loops_v9.py -- \\
        --blend engine_v9.blend --loop 1 --check --workbench \\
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
# Wheel rig sits at x 1.5 (locked) / 2.9 (ABS), z 0.51; module at (2.2, -0.35,
# 1.45); modulator block at (1.6, -0.45, 1.20).
LOOP_CAMERAS = {
    "1": [((2.2, 5.5, 1.6), (2.2, 0.0, 0.6)),     # A wide both wheels
          ((1.5, 2.6, 1.0), (1.5, 0.0, 0.5)),     # B locked wheel macro
          ((2.9, 2.6, 1.0), (2.9, 0.0, 0.5))],    # C ABS wheel macro
    "2": [((2.2, 4.5, 2.2), (2.2, 0.0, 1.2)),     # A module orbit wide
          ((2.9, 0.85, 0.83), (2.9, -0.10, 0.55)),  # B tone ring + sensor macro (pulled in 2026-11-27: was 1.98u away, ring only ~13% of frame in check still)
          ((3.4, 3.0, 1.8), (2.2, 0.0, 1.2))],    # C pulse lines to calipers
    "3": [((1.6, 1.72, 1.56), (1.6, -0.45, 1.2)),  # A modulator cutaway wide (pulled in 2026-11-27: was 3.7u away, module cluster only ~11% of frame in check still)
          ((1.6, 1.6, 1.5), (1.6, -0.45, 1.25)),  # B solenoid valves macro
          ((2.6, 2.4, 1.0), (1.7, -0.45, 1.05))], # C pump + oil channels
}

# Representative frame for --check (one per loop, mid-segment). Loop 2
# checks the tone-ring macro camera (segment 2).
CHECK_FRAME = {"1": 40, "2": 120, "3": 40}

# Per-loop object visibility (prefix match). Everything else stays as saved.
LOOP_SETS = {
    "1": ("WheelLocked", "WheelABS", "WetRoad"),
    "2": ("ToneRing", "SpeedSensor", "ABSModule", "BrakeLine"),
    "3": ("Modulator", "SolenoidValve", "ReturnPump", "Accumulator",
          "OilChannel"),
}
ALL_V9_PREFIXES = tuple(p for s in LOOP_SETS.values() for p in s)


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
        if o.name.startswith(ALL_V9_PREFIXES):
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


def keyframe_pulse(pulse_ctrl, frame_start, nframes):
    """PulseDriver 0..1, one full pulse per second (24-frame period) so the
    LED / solenoid motion reads clearly at 24 fps. Keyframed every 6 frames."""
    for f in range(frame_start, frame_start + nframes, 6):
        v = 0.5 + 0.5 * math.sin(2.0 * math.pi * (f - frame_start) / 24.0)
        pulse_ctrl["pulse"] = v
        pulse_ctrl.keyframe_insert(data_path='["pulse"]', frame=f)
    pulse_ctrl["pulse"] = 0.0


def setup_loop1_wheels(frame_start, nframes):
    """Locked wheel: spins up, then LOCKS at ~frame 60 (rotation holds
    constant while the car keeps sliding). ABS wheel: keeps rotating with a
    small pulsing hesitation (rotation advances with a sinusoidal wobble).
    Wheels spin about their local Y (axle); keyframed every 10 frames."""
    locked = bpy.data.objects["WheelLocked"]
    abs_wheel = bpy.data.objects["WheelABS"]
    for f in range(frame_start, frame_start + nframes, 10):
        t = f - frame_start
        # Locked: 0 -> ~2.0 rad by frame 60, then frozen.
        locked_rot = min(t, 60) * 0.033
        locked.rotation_euler[1] = locked_rot
        locked.keyframe_insert(data_path="rotation_euler", frame=f)
        # ABS: steady advance + pulsing wobble (never fully stops).
        abs_rot = t * 0.033 + 0.15 * math.sin(2.0 * math.pi * t / 24.0)
        abs_wheel.rotation_euler[1] = abs_rot
        abs_wheel.keyframe_insert(data_path="rotation_euler", frame=f)
    locked.rotation_euler[1] = 0.0
    abs_wheel.rotation_euler[1] = 0.0
    print("[LOOP1] locked wheel spins then locks @f60; ABS wheel pulses",
          flush=True)


def setup_loop2_pulse(frame_start, nframes):
    """PulseDriver 0..1 over the loop (drives the module pulse-LED emission
    via the driver in the .blend). The ABS wheel also spins steadily so the
    tone ring teeth pass the sensor."""
    pulse_ctrl = bpy.data.objects["PulseDriver"]
    keyframe_pulse(pulse_ctrl, frame_start, nframes)
    abs_wheel = bpy.data.objects["WheelABS"]
    for f in range(frame_start, frame_start + nframes, 10):
        abs_wheel.rotation_euler[1] = (f - frame_start) * 0.033
        abs_wheel.keyframe_insert(data_path="rotation_euler", frame=f)
    abs_wheel.rotation_euler[1] = 0.0
    print("[LOOP2] pulse 0..1 keyed (24-frame period) + ABS wheel spinning",
          flush=True)


def setup_loop3_pulse(frame_start, nframes):
    """PulseDriver 0..1 over the loop (drives solenoid valve Z travel via
    the drivers in the .blend)."""
    pulse_ctrl = bpy.data.objects["PulseDriver"]
    keyframe_pulse(pulse_ctrl, frame_start, nframes)
    print("[LOOP3] pulse 0..1 keyed (24-frame period); valves ride on it",
          flush=True)


def render_stills(scene, ctrl, args):
    """2 thumbnail stills (Gate A: hero cutaway + locked-wheel moment).
    Resolution/samples come from --width/--height/--samples: the notebook
    passes 2560/1440/64. Each still is one direct render, no keyframes."""
    os.makedirs(args.out, exist_ok=True)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.cycles.samples = args.samples
    scene.render.image_settings.file_format = "PNG"

    # Still A: hero cutaway, default camera, TDC (angle 0), clean engine
    # (all per-loop sets hidden).
    for o in bpy.data.objects:
        if o.name.startswith(ALL_V9_PREFIXES):
            o.hide_render = True
    set_camera_segment(scene, "3", 2)  # default wide view
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_cutaway.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_cutaway.png (default camera, angle 0)", flush=True)

    # Still B: locked-wheel moment — loop 1 set visible, locked-wheel macro
    # camera, locked wheel frozen mid-slide (rotation held at the f60 lock
    # value), ABS wheel mid-pulse.
    set_loop_visibility("1")
    set_camera_segment(scene, "1", 1)
    bpy.data.objects["WheelLocked"].rotation_euler[1] = 60 * 0.033
    bpy.data.objects["WheelLocked"].update_tag()
    bpy.data.objects["WheelABS"].rotation_euler[1] = 120 * 0.033
    bpy.data.objects["WheelABS"].update_tag()
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_abs.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_abs.png (locked-wheel macro camera, wheel locked)",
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
        t = f - 1
        bpy.data.objects["WheelLocked"].rotation_euler[1] = min(t, 60) * 0.033
        bpy.data.objects["WheelLocked"].update_tag()
        bpy.data.objects["WheelABS"].rotation_euler[1] = (
            t * 0.033 + 0.15 * math.sin(2.0 * math.pi * t / 24.0))
        bpy.data.objects["WheelABS"].update_tag()
    elif args.loop == "2":
        bpy.data.objects["PulseDriver"]["pulse"] = (
            0.5 + 0.5 * math.sin(2.0 * math.pi * (f - 1) / 24.0))
        bpy.data.objects["PulseDriver"].update_tag()
        bpy.data.objects["WheelABS"].rotation_euler[1] = (f - 1) * 0.033
        bpy.data.objects["WheelABS"].update_tag()
    else:
        bpy.data.objects["PulseDriver"]["pulse"] = (
            0.5 + 0.5 * math.sin(2.0 * math.pi * (f - 1) / 24.0))
        bpy.data.objects["PulseDriver"].update_tag()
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

    # --- fail fast if this is the WRONG .blend (v1, or another video) ------
    missing = [n for n in ("WheelLocked", "WheelABS", "ToneRing",
                           "SpeedSensor", "ABSModule", "ModulatorBlock",
                           "PulseDriver") if n not in bpy.data.objects]
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    white = (abs(bg.inputs[0].default_value[0] - 1.0) < 0.01
             and abs(bg.inputs[1].default_value - 1.0) < 0.01)
    if missing or not white:
        print("[FATAL] %s is not the Video #9 .blend (missing=%s, white=%s). "
              "Upload engine_v9.blend from the VM "
              "(~/workspace/otomotif-3d-indonesia/blender/) to Drive first."
              % (args.blend, missing, white), flush=True)
        sys.exit(3)
    print("[CHECK] engine_v9.blend confirmed (v9 objects present, white world)",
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
        setup_loop1_wheels(args.frame_start, nframes)
    elif args.loop == "2":
        setup_loop2_pulse(args.frame_start, nframes)
    else:
        setup_loop3_pulse(args.frame_start, nframes)

    keyframe_camera_segments(scene, args.loop, nframes)
    keyframe_angle(ctrl, args.frame_start, nframes)

    scene.frame_start = args.frame_start
    scene.frame_end = args.frame_start + nframes - 1
    os.makedirs(args.out, exist_ok=True)
    scene.render.filepath = os.path.join(args.out, "frame_####")

    # ---- save the render-ready blend (record, not the source) -------------
    root = os.path.normpath(os.path.join(args.out, "..", ".."))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(root, "engine_v9_pbr.blend"))

    print("[RENDER] loop %s: frames %d-%d, %dx%d, %d samples, device %s"
          % (args.loop, scene.frame_start, scene.frame_end,
             args.width, args.height, args.samples,
             scene.cycles.device), flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] loop %s frames in %s" % (args.loop, args.out), flush=True)


if __name__ == "__main__":
    main()
