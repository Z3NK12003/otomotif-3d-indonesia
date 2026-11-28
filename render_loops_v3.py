#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #3 (Busi / Spark Plug): Colab T4 hero-loop
renderer (Cycles).

Renders ONE hero loop from engine_v3.blend (bright white Jared Owen look)
at 720p / 32 samples with OIDN (Albedo + Normal passes), GPU OptiX
(fallback CUDA). Aborts loudly if no GPU is found — a CPU fallback would
take hours and is never what you want on Colab.

    Loop 1 (~10 s, 240 frames @24 fps): CUTAWAY — hero plug floating in
        white space, front-cut open to show the copper core, ceramic
        insulator and 0.7 mm gap; PlugRig rotates 0 -> 360 deg over the
        loop (orbit). 3 camera angles, 80 frames each (hard cuts).
    Loop 2 (~10 s, 240 frames @24 fps): 720-DEGREE CYCLE — transparent
        engine runs one full 4-stroke cycle (angle 0 -> 720). The spark
        fires ONLY at angle 360 (frame 121, TDC at the top of the
        compression stroke) — wasted-spark-safe: no spark on the exhaust
        stroke, no visual that contradicts the "ledakan efektif hanya
        sekali tiap dua putaran kruk as" narration. 3 camera angles.
    Loop 3 (~10 s, 240 frames @24 fps): 3-CONDITION COMPARISON — three
        mini plugs side by side: Healthy (clean brown tip) / Fouled
        (carbon-crust tip) / Melted-Overheated (pale blistered tip +
        melt blob), with heat-path arrows beside the melted plug.
        3 camera angles.
    Stills (--stills): 2 thumbnail stills at 1440p / 64 samples —
        thumb_cutaway (hero plug cross-section, angle 0) and
        thumb_spark (macro plug gap, angle 360, spark firing).
    Check (--check): 1 fast still per loop (16 samples) at a
        representative frame, for framing verification before the queue.

Frames are written straight to --out (a Drive folder on Colab), one file
per frame as it finishes, and already-rendered frames are SKIPPED on a
re-run (use_overwrite=False), so a disconnect mid-queue loses nothing and
the queue resumes where it stopped.

USAGE (inside Colab, after Blender is installed and the .blend is on disk):
    blender -b --python-exit-code 1 --python render_loops_v3.py -- \\
        --blend /content/engine_v3.blend --loop 1 \\
        --out /content/drive/MyDrive/Otomotif3D/Video03/loops/loop1

Smoke test (local CPU, 2 tiny frames — validates the script, not the look):
    blender -b --python-exit-code 1 --python render_loops_v3.py -- \\
        --blend engine_v3.blend --loop 1 --frames 2 --width 320 \\
        --height 180 --samples 8 --device CPU --out /tmp/loop1-smoke

Check still (local, Workbench — fast framing verification):
    blender -b --python-exit-code 1 --python render_loops_v3.py -- \\
        --blend engine_v3.blend --loop 1 --check --workbench \\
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

# Hero plug centre (2.0, 0, 1.2); engine plug tip (0, -0.05, 1.566);
# mini-plug trio at y=2.2, z=1.3: Healthy x=-1.4, Fouled x=0, Melted x=+1.4.
# (camera location, target location) per segment — hard cuts at frames
# 1 / 81 / 161, CONSTANT interpolation so the framing holds inside a segment.
LOOP_CAMERAS = {
    "1": [((3.2, 2.8, 1.6), (2.0, 0.0, 1.2)),      # A orbit 360, hero plug
          ((2.0, 2.4, 0.1), (2.0, 0.0, 0.9)),      # B low-angle gap view
          # (a true top-down of a vertical plug sees only the terminal;
          # this low front angle frames the tip + ground-electrode gap)
          ((2.0, 2.6, 1.35), (2.0, 0.0, 1.2))],    # C cross-section cutaway
    "2": [((1.2, 2.9, 1.6), (0.0, 0.0, 1.25)),     # A side cutaway engine
          ((1.8, 3.6, 1.2), (0.0, -0.2, 0.1)),     # B crank counter-weight
          ((0.3, 1.2, 3.4), (0.0, -0.05, 1.3))],   # C top-down piston at TDC
    "3": [((2.2, 6.8, 2.4), (0.0, 2.2, 1.25)),     # A split screen, 3 plugs
          # (3/4 angle: parallax separates the centre plug from the
          # engine piston behind it — head-on they overlap exactly)
          ((0.12, 2.65, 1.12), (0.0, 2.2, 1.06)),  # B macro fouled tip
          ((1.8, 4.0, 1.85), (1.4, 2.2, 1.25))],   # C melted plug + heat path
}

# Representative frame for --check (one per loop, mid-segment). Loop 2
# checks frame 120 (angle 357, piston essentially at TDC compression,
# spark about to fire) — it is also the thumb_spark framing, so it must
# be proven before the queue.
CHECK_FRAME = {"1": 40, "2": 120, "3": 40}
# Loop 2 spark fires at angle 360 = frame 121 (compression TDC).
SPARK_FRAME = 121

# Per-loop object visibility (prefix match). Everything else stays as saved.
LOOP_SETS = {
    "1": ("HeroPlug", "PlugRig"),
    "2": ("Spark", "CrankMarker", "PlugGround"),
    "3": ("MiniPlug", "CarbonCrust", "HeatPath"),
}
ALL_V3_PREFIXES = tuple(p for s in LOOP_SETS.values() for p in s)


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
        if o.name.startswith(ALL_V3_PREFIXES):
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


def setup_loop1_plug_spin(frame_start, nframes):
    """PlugRig rotates 0 -> 360 deg over the loop (the 'orbit 360'
    angle); the cut face sweeps past the camera once per loop."""
    rig = bpy.data.objects["PlugRig"]
    for f, rz in ((frame_start, 0.0),
                  (frame_start + nframes - 1, math.radians(360.0))):
        rig.rotation_euler.z = rz
        rig.keyframe_insert(data_path="rotation_euler", frame=f)
    for fc in rig.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    print("[LOOP1] PlugRig spin 0->360 deg keyed over %d frames" % nframes,
          flush=True)


def _spark_keyframes(spark_mat, light, frames_values):
    """Keyframe spark emission strength + point-light energy together.
    frames_values: list of (frame, strength, energy)."""
    em = spark_mat.node_tree.nodes.get("Emission")
    for f, s, e in frames_values:
        em.inputs["Strength"].default_value = s
        em.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
        light.data.energy = e
        light.data.keyframe_insert(data_path="energy", frame=f)
    for fc in spark_mat.node_tree.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"


def setup_loop2_spark(frame_start, nframes):
    """WASTED-SPARK-SAFE: the spark fires ONLY at angle 360 (frame 121,
    TDC at the top of the compression stroke) — one effective spark per
    two crank revolutions, matching the narration. Silent everywhere
    else in the 720-degree cycle."""
    spark_mat = bpy.data.materials["SparkBlueMat"]
    light = bpy.data.objects["SparkLight"]
    sf = SPARK_FRAME
    _spark_keyframes(spark_mat, light,
                     ((frame_start, 0.0, 0.0),
                      (sf - 2, 0.0, 0.0),
                      (sf, 800.0, 600.0),
                      (sf + 2, 800.0, 600.0),
                      (sf + 7, 0.0, 0.0),
                      (frame_start + nframes - 1, 0.0, 0.0)))
    print("[LOOP2] spark keyed ONLY at frame %d (angle 360, compression TDC)"
          % sf, flush=True)


def set_spark_state(on):
    """Direct (non-keyframed) spark state for stills/checks."""
    spark_mat = bpy.data.materials["SparkBlueMat"]
    em = spark_mat.node_tree.nodes.get("Emission")
    em.inputs["Strength"].default_value = 800.0 if on else 0.0
    bpy.data.objects["SparkLight"].data.energy = 600.0 if on else 0.0


def render_stills(scene, ctrl, args):
    """2 thumbnail stills (Gate A: hero cutaway + spark moment).
    Resolution/samples come from --width/--height/--samples: the notebook
    passes 2560/1440/64. Each still is one direct render, no keyframes."""
    os.makedirs(args.out, exist_ok=True)
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.cycles.samples = args.samples
    scene.render.image_settings.file_format = "PNG"

    # Still A: hero plug cutaway, cross-section camera (segment 2),
    # PlugRig at 0 deg so the cut face points at the camera.
    for o in bpy.data.objects:
        if o.name.startswith(ALL_V3_PREFIXES):
            o.hide_render = True
    set_loop_visibility("1")
    set_camera_segment(scene, "1", 2)
    bpy.data.objects["PlugRig"].rotation_euler.z = 0.0
    bpy.data.objects["PlugRig"].update_tag()
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_cutaway.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_cutaway.png (hero plug cross-section, rig 0 deg)",
          flush=True)

    # Still B: spark moment — loop 2 set visible, side-cutaway camera,
    # angle 360 (piston at compression TDC), spark firing.
    set_loop_visibility("2")
    set_camera_segment(scene, "2", 0)
    ctrl["angle"] = 360.0
    ctrl.update_tag()
    set_spark_state(True)
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_spark.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_spark.png (macro gap, angle 360, spark ON)",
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
        bpy.data.objects["PlugRig"].rotation_euler.z = (
            math.radians((f - 1) / float(FRAMES_PER_LOOP) * 360.0))
        bpy.data.objects["PlugRig"].update_tag()
    if args.loop == "2":
        # Frame 120 is 3 deg short of the spark frame (121): show the
        # spark so the check still proves the firing framing.
        set_spark_state(True)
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

    # --- fail fast if this is the WRONG .blend (v1, or an older v2) --------
    missing = [n for n in ("HeroPlugHex", "SparkBall", "MiniPlugHealthyHex",
                           "PlugRig") if n not in bpy.data.objects]
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    white = (abs(bg.inputs[0].default_value[0] - 1.0) < 0.01
             and abs(bg.inputs[1].default_value - 1.0) < 0.01)
    if missing or not white:
        print("[FATAL] %s is not the Video #3 .blend (missing=%s, white=%s). "
              "Upload engine_v3.blend from the VM "
              "(~/workspace/otomotif-3d-indonesia/blender/) to Drive first."
              % (args.blend, missing, white), flush=True)
        sys.exit(3)
    print("[CHECK] engine_v3.blend confirmed (v3 objects present, white world)",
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
        setup_loop1_plug_spin(args.frame_start, nframes)
    elif args.loop == "2":
        setup_loop2_spark(args.frame_start, nframes)
    # Loop 3 is a static 3-condition comparison: no per-frame keyframes
    # beyond the camera segments and the crank angle below.

    keyframe_camera_segments(scene, args.loop, nframes)
    keyframe_angle(ctrl, args.frame_start, nframes)

    scene.frame_start = args.frame_start
    scene.frame_end = args.frame_start + nframes - 1
    os.makedirs(args.out, exist_ok=True)
    scene.render.filepath = os.path.join(args.out, "frame_####")

    # ---- save the render-ready blend (record, not the source) -------------
    root = os.path.normpath(os.path.join(args.out, "..", ".."))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(root, "engine_v3_pbr.blend"))

    print("[RENDER] loop %s: frames %d-%d, %dx%d, %d samples, device %s"
          % (args.loop, scene.frame_start, scene.frame_end,
             args.width, args.height, args.samples,
             scene.cycles.device), flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] loop %s frames in %s" % (args.loop, args.out), flush=True)


if __name__ == "__main__":
    main()
