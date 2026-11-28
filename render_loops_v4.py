#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #4 (CVT): Colab T4 hero-loop renderer (Cycles).

Renders ONE hero loop from engine_v4.blend (bright white Jared Owen look)
at 720p / 32 samples with OIDN (Albedo + Normal passes), GPU OptiX
(fallback CUDA). Aborts loudly if no GPU is found — a CPU fallback would
take hours and is never what you want on Colab.

The CVT unit is one assembly (CvtDriver: ratio / clutch / explode) floating
left of the engine, facing +Y. All three loops show the SAME unit with
different animation (unlike v2's disjoint per-loop object sets); the belt
straight runs are re-computed with exact tangent math every frame they move.

    Loop 1 (~10 s, 240 frames @24 fps): ANATOMY — whole unit, exploded
        view assembling (explode 1 -> 0) while both pulleys spin slowly
        (variator 0 -> 360 deg, driven 0 -> 304 deg at ratio 0.5).
        3 camera angles, 80 frames each (hard cuts).
    Loop 2 (~10 s, 240 frames @24 fps): SYNC — ratio 0 -> 1: variator
        closes (belt rides 0.20 -> 0.34), driven opens (belt drops
        0.36 -> 0.28), spring compresses. Belt runs re-tangent every
        frame. 3 camera angles.
    Loop 3 (~10 s, 240 frames @24 fps): CLUTCH — clutch 0 -> 1 at ratio
        0.7: shoes expand (r 0.20 -> 0.28) and grip the open bell, which
        spins with the crank angle once engaged. 3 camera angles.
    Stills (--stills): 2 thumbnail stills at 1440p / 64 samples —
        thumb_cvt (whole unit, Loop 1 camera A, ratio 0.5) and thumb_belt
        (macro V-belt + roller, variator close-up, ratio 0.5).
    Check (--check): 1 fast still per loop (16 samples) at a
        representative frame, for framing verification before the queue.
        Loop 1 frame 120 (mid-assembly), Loop 2 frame 120 (ratio 0.5),
        Loop 3 frame 200 (clutch 0.83, shoes engaged).

Frames are written straight to --out (a Drive folder on Colab), one file
per frame as it finishes, and already-rendered frames are SKIPPED on a
re-run (use_overwrite=False), so a disconnect mid-queue loses nothing and
the queue resumes where it stopped.

USAGE (inside Colab, after Blender is installed and the .blend is on disk):
    blender -b --python-exit-code 1 --python render_loops_v4.py -- \\
        --blend /content/engine_v4.blend --loop 1 \\
        --out /content/drive/MyDrive/Otomotif3D/Video04/loops/loop1

Smoke test (local CPU, 2 tiny frames — validates the script, not the look):
    blender -b --python-exit-code 1 --python render_loops_v4.py -- \\
        --blend engine_v4.blend --loop 1 --frames 2 --width 320 \\
        --height 180 --samples 8 --device CPU --out /tmp/loop1-smoke

Check still (local, Workbench — fast framing verification):
    blender -b --python-exit-code 1 --python render_loops_v4.py -- \\
        --blend engine_v4.blend --loop 1 --check --workbench \\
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

# CVT pulley centres (x, z); belt radii at ratio r:
#   variator 0.20 + 0.14*r, driven 0.36 - 0.08*r (same as build_video04.py)
VAR_C = (-2.05, 0.75)
DRV_C = (-1.05, 0.75)
CENTRE_DIST = DRV_C[0] - VAR_C[0]

# (camera location, target location) per segment — hard cuts at frames
# 1 / 81 / 161, CONSTANT interpolation so the framing holds inside a segment.
LOOP_CAMERAS = {
    "1": [((-0.1, 4.3, 1.9), (-1.55, 0.0, 0.75)),   # A front 45 deg
          ((-5.2, 2.0, 1.7), (-1.55, 0.0, 0.75)),   # B side three-quarter
          ((-1.55, 0.5, 4.8), (-1.55, 0.0, 0.75))],  # C top down
    "2": [((-5.2, 0.7, 1.1), (-1.55, 0.0, 0.75)),   # A side profile
          ((-0.3, -3.6, 1.4), (-1.05, -0.15, 0.75)),  # B spring detail (rear)
          ((-3.2, -3.4, 2.0), (-1.05, 0.0, 0.75))],  # C rear 45 deg
    "3": [((-0.5, 3.9, 1.8), (-1.05, 0.15, 0.75)),  # A section view
          ((-0.4, 2.6, 1.3), (-1.05, 0.25, 0.75)),  # B shoe close-up
          ((-1.15, 4.6, 1.0), (-1.15, 0.1, 0.75))],  # C front view
}

# Macro camera for the thumb_belt still (Gate A thumbnail Concept A).
THUMB_BELT_CAM = ((-1.6, 2.6, 1.5), (-2.05, 0.05, 0.75))

# Representative frame for --check (one per loop). Loop 3 checks late
# (clutch engaged) — an early frame would show retracted shoes.
CHECK_FRAME = {"1": 120, "2": 120, "3": 200}

# The CVT unit (visible in every loop). Wear parts + see-through cover
# stay hidden — they belong to EEVEE segments, never to a Hero Loop.
UNIT_PREFIXES = ("Cvt", "Var", "Drv", "Roller", "Clutch", "SpringRig")
EXCLUDED_UNIT = ("CvtCover",)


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


def set_cvt_state(ratio=None, clutch=None, explode=None, angle=None):
    """Set CvtDriver / EngineDriver properties DIRECTLY (stills + checks).
    update_tag() is mandatory: without it the drivers do not re-evaluate
    in background mode (proven during v4 validation)."""
    cvt = bpy.data.objects["CvtDriver"]
    if ratio is not None:
        cvt["ratio"] = ratio
    if clutch is not None:
        cvt["clutch"] = clutch
    if explode is not None:
        cvt["explode"] = explode
    cvt.update_tag()
    if angle is not None:
        eng = bpy.data.objects["EngineDriver"]
        eng["angle"] = angle
        eng.update_tag()
    bpy.context.view_layer.update()


def set_unit_visibility():
    """Show the whole CVT unit; keep wear parts + see-through cover hidden
    (AngleLabel / GasVolume stay hidden, as saved)."""
    for o in bpy.data.objects:
        if o.name.startswith(UNIT_PREFIXES) and o.name not in EXCLUDED_UNIT:
            o.hide_render = False
        if o.name.startswith("Worn") or o.name == "CvtCover":
            o.hide_render = True
    print("[VIS] CVT unit visible (Worn* + CvtCover hidden)", flush=True)


def set_camera_segment(scene, loop, seg_index, cameras=None):
    """Jump the camera + its TRACK_TO target to one segment's framing.
    Keyframes use CONSTANT interpolation (hard cuts, static framing)."""
    cam = scene.camera
    target = bpy.data.objects["CameraTarget"]
    loc, tgt = (cameras or LOOP_CAMERAS[loop])[seg_index]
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


def keyframe_prop(ctrl, prop, frame_start, nframes, value_at):
    """Keyframe a CvtDriver property 0..1 over the loop (LINEAR)."""
    for f in (frame_start, frame_start + nframes - 1):
        ctrl[prop] = value_at(f)
        ctrl.keyframe_insert(data_path='["%s"]' % prop, frame=f)
    for fc in ctrl.animation_data.action.fcurves:
        if fc.data_path == '["%s"]' % prop:
            for kp in fc.keyframe_points:
                kp.interpolation = "LINEAR"
    ctrl[prop] = value_at(frame_start)


def belt_radii(ratio):
    return 0.20 + 0.14 * ratio, 0.36 - 0.08 * ratio


def belt_run_geometry(ratio):
    """Exact tangent geometry of the two straight belt runs.
    Returns [(mid_x, mid_z, length, rot_y_rad), ...] for top, bottom."""
    rv, rd = belt_radii(ratio)
    theta = math.asin((rd - rv) / CENTRE_DIST)
    runs = []
    for sign in (+1, -1):
        nx, nz = -sign * math.sin(theta), sign * math.cos(theta)
        p1 = (VAR_C[0] + rv * nx, VAR_C[1] + rv * nz)
        p2 = (DRV_C[0] + rd * nx, DRV_C[1] + rd * nz)
        mx, mz = (p1[0] + p2[0]) / 2.0, (p1[1] + p2[1]) / 2.0
        length = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        runs.append((mx, mz, length, -theta))
    return runs


def set_belt_runs(ratio, frame=None, y_override=None):
    """Place both straight belt runs for a ratio (belt plane
    y = -0.05*ratio, unless y_override is given — Loop 1 explode).
    With frame given, keyframe location/rotation/scale (LINEAR);
    without, set directly (stills / checks)."""
    y = -0.05 * ratio if y_override is None else y_override
    for name, (mx, mz, length, rot_y) in zip(
            ("CvtBeltRunTop", "CvtBeltRunBot"), belt_run_geometry(ratio)):
        run = bpy.data.objects[name]
        run.location = (mx, y, mz)
        run.rotation_euler = (0, rot_y, 0)
        run.scale = (length * 1.03, 0.10, 0.055)
        if frame is not None:
            run.keyframe_insert(data_path="location", frame=frame)
            run.keyframe_insert(data_path="rotation_euler", frame=frame)
            run.keyframe_insert(data_path="scale", frame=frame)
    if frame is not None:
        for name in ("CvtBeltRunTop", "CvtBeltRunBot"):
            for fc in bpy.data.objects[name].animation_data.action.fcurves:
                for kp in fc.keyframe_points:
                    kp.interpolation = "LINEAR"


def keyframe_rotor(rotor_name, frame_start, nframes, total_deg):
    """Slow spin of one pulley rotor about its own Y axis (LINEAR)."""
    rotor = bpy.data.objects[rotor_name]
    for f in (frame_start, frame_start + nframes - 1):
        rotor.rotation_euler.y = math.radians(
            total_deg * (f - frame_start) / max(nframes - 1, 1))
        rotor.keyframe_insert(data_path="rotation_euler", index=1, frame=f)
    for fc in rotor.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    rotor.rotation_euler.y = 0.0


def setup_loop1_explode_and_spin(frame_start, nframes):
    """Exploded view assembles (explode 1 -> 0) while both pulleys spin.
    Ratio fixed 0.5; clutch 0."""
    cvt = bpy.data.objects["CvtDriver"]
    set_cvt_state(ratio=0.5, clutch=0.0)
    keyframe_prop(cvt, "explode", frame_start, nframes,
                  lambda f: 1.0 - (f - frame_start) / float(nframes - 1))
    keyframe_rotor("VariatorRotor", frame_start, nframes, 360.0)
    # driven spins slower: omega ratio rv/rd at 0.5 = 0.27/0.32
    keyframe_rotor("DrivenRotor", frame_start, nframes, 304.0)
    # runs: ratio 0.5 geometry, y follows explode (0.125 -> -0.025)
    for f in (frame_start, frame_start + nframes - 1):
        set_belt_runs(0.5, frame=f,
                      y_override=-0.025 + 0.15 * (
                          1.0 - (f - frame_start) / float(nframes - 1)))
    print("[LOOP1] explode 1->0 + rotors 360/304 deg keyed", flush=True)


def setup_loop2_ratio(frame_start, nframes):
    """Ratio 0 -> 1 over the loop; belt runs re-tangent every frame."""
    cvt = bpy.data.objects["CvtDriver"]
    set_cvt_state(clutch=0.0, explode=0.0)
    keyframe_prop(cvt, "ratio", frame_start, nframes,
                  lambda f: (f - frame_start) / float(nframes - 1))
    for f in range(frame_start, frame_start + nframes):
        set_belt_runs((f - frame_start) / float(nframes - 1), frame=f)
    print("[LOOP2] ratio 0->1 keyed + belt runs re-tangent every frame",
          flush=True)


def setup_loop3_clutch(frame_start, nframes):
    """Clutch 0 -> 1 at ratio 0.7 (bell spins with crank angle via driver)."""
    cvt = bpy.data.objects["CvtDriver"]
    set_cvt_state(ratio=0.7, explode=0.0)
    keyframe_prop(cvt, "clutch", frame_start, nframes,
                  lambda f: (f - frame_start) / float(nframes - 1))
    set_belt_runs(0.7)
    print("[LOOP3] clutch 0->1 keyed at ratio 0.7", flush=True)


def render_stills(scene, ctrl, args):
    """2 thumbnail stills (Gate A: whole unit + V-belt/roller macro).
    Resolution/samples come from --width/--height/--samples: the notebook
    passes 2560/1440/64. Each still is one direct render, no keyframes."""
    os.makedirs(args.out, exist_ok=True)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.cycles.samples = args.samples
    scene.render.image_settings.file_format = "PNG"

    # Still A: whole CVT unit, Loop 1 camera A, ratio 0.5, assembled.
    set_unit_visibility()
    set_cvt_state(ratio=0.5, clutch=0.0, explode=0.0, angle=0.0)
    set_belt_runs(0.5)
    set_camera_segment(scene, "1", 0)
    scene.render.filepath = os.path.join(args.out, "thumb_cvt.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_cvt.png (Loop 1 camera A, ratio 0.5)", flush=True)

    # Still B: macro V-belt + roller (Gate A thumbnail Concept A).
    set_camera_segment(scene, "1", 0, cameras=[THUMB_BELT_CAM])
    scene.render.filepath = os.path.join(args.out, "thumb_belt.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_belt.png (macro variator + roller, ratio 0.5)",
          flush=True)


def render_check(scene, ctrl, args):
    """1 fast still for framing verification: the loop's animation state
    at the representative frame, its segment camera."""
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
    set_unit_visibility()
    seg = 0 if f <= SEGMENT_FRAMES else (1 if f <= 2 * SEGMENT_FRAMES else 2)
    set_camera_segment(scene, args.loop, seg)
    t = (f - 1) / float(FRAMES_PER_LOOP - 1)
    if args.loop == "1":
        set_cvt_state(ratio=0.5, clutch=0.0, explode=1.0 - t, angle=0.0)
        bpy.data.objects["VariatorRotor"].rotation_euler.y = math.radians(360.0 * t)
        bpy.data.objects["DrivenRotor"].rotation_euler.y = math.radians(304.0 * t)
        set_belt_runs(0.5)
        for name in ("CvtBeltRunTop", "CvtBeltRunBot"):
            bpy.data.objects[name].location.y = -0.025 + 0.15 * (1.0 - t)
    elif args.loop == "2":
        set_cvt_state(ratio=t, clutch=0.0, explode=0.0, angle=0.0)
        set_belt_runs(t)
    else:
        set_cvt_state(ratio=0.7, clutch=t, explode=0.0,
                      angle=((f - 1) * ANGLE_PER_FRAME) % 720.0)
        set_belt_runs(0.7)
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "loop%s_check.png" % args.loop)
    bpy.ops.render.render(write_still=True)
    print("[CHECK] loop%s_check.png (frame %d, segment %d)"
          % (args.loop, f, seg + 1), flush=True)


def main():
    args = parse_args()
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    ctrl = bpy.data.objects["EngineDriver"]

    # --- fail fast if this is the WRONG .blend (v1/v2, or an older v4) -----
    missing = [n for n in ("CvtDriver", "VariatorRotor", "DrivenRotor",
                           "CvtBeltArcVar", "CvtBeltArcDrv", "CvtCover")
               if n not in bpy.data.objects]
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    white = (abs(bg.inputs[0].default_value[0] - 1.0) < 0.01
             and abs(bg.inputs[1].default_value - 1.0) < 0.01)
    if missing or not white:
        print("[FATAL] %s is not the Video #4 .blend (missing=%s, white=%s). "
              "Upload engine_v4.blend from the VM "
              "(~/workspace/otomotif-3d-indonesia/blender/) to Drive first."
              % (args.blend, missing, white), flush=True)
        sys.exit(3)
    print("[CHECK] engine_v4.blend confirmed (v4 objects present, white world)",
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

    set_unit_visibility()
    if args.loop == "1":
        setup_loop1_explode_and_spin(args.frame_start,
                                     args.frames if args.frames else FRAMES_PER_LOOP)
    elif args.loop == "2":
        setup_loop2_ratio(args.frame_start,
                          args.frames if args.frames else FRAMES_PER_LOOP)
    else:
        setup_loop3_clutch(args.frame_start,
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
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(root, "engine_v4_pbr.blend"))

    print("[RENDER] loop %s: frames %d-%d, %dx%d, %d samples, device %s"
          % (args.loop, scene.frame_start, scene.frame_end,
             args.width, args.height, args.samples,
             scene.cycles.device), flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] loop %s frames in %s" % (args.loop, args.out), flush=True)


if __name__ == "__main__":
    main()
