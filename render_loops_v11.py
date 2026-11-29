#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #11 (Oil starvation): Colab T4 hero-loop renderer (Cycles).

Renders ONE hero loop from engine_v11.blend (bright white Jared Owen look)
at 720p / 32 samples with OIDN (Albedo + Normal passes), GPU OptiX
(fallback CUDA). Aborts loudly if no GPU is found — a CPU fallback would
take hours and is never what you want on Colab.

    Loop 1 (~10 s, 240 frames @24 fps): CIRCULATION — healthy oil flow:
        pump + pickup in the sump, gallery up the back of the block, golden
        oil film intact on the cylinder wall. 3 camera angles, 80 frames
        each (hard cuts).
    Loop 2 (~10 s, 240 frames @24 fps): FILM COLLAPSE — golden oil film
        on the cylinder wall thins and breaks (alpha 0.55 -> 0.05),
        scoring grooves appear, then metal-to-metal contact with friction
        micro-sparks. 3 camera angles.
    Loop 3 (~10 s, 240 frames @24 fps): SEIZURE — piston expands as it
        overheats (gap 0.03 mm -> 0, OilStarveDriver 0 -> 1), heat ring
        glows (clean heatmap shader, never ember glow), block crack opens.
        3 camera angles.
    Stills (--stills): 2 thumbnail stills at 1440p / 64 samples —
        thumb_cutaway (default camera, angle 0, clean engine) and
        thumb_seize (macro piston gap, starve = 1, heat ring glowing).
    Check (--check): 1 fast still per loop (16 samples) at a
        representative frame, for framing verification before the queue.

Frames are written straight to --out (a Drive folder on Colab), one file
per frame as it finishes, and already-rendered frames are SKIPPED on a
re-run (use_overwrite=False), so a disconnect mid-queue loses nothing and
the queue resumes where it stopped.

USAGE (inside Colab, after Blender is installed and the .blend is on disk):
    blender -b --python-exit-code 1 --python render_loops_v11.py -- \\
        --blend /content/engine_v11.blend --loop 1 \\
        --out /content/drive/MyDrive/Otomotif3D/Video11/loops/loop1

Smoke test (local CPU, 2 tiny frames — validates the script, not the look):
    blender -b --python-exit-code 1 --python render_loops_v11.py -- \\
        --blend engine_v11.blend --loop 1 --frames 2 --width 320 \\
        --height 180 --samples 8 --device CPU --out /tmp/loop1-smoke

Check still (local, Workbench — fast framing verification):
    blender -b --python-exit-code 1 --python render_loops_v11.py -- \\
        --blend engine_v11.blend --loop 1 --check --workbench \\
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
LOOP_CAMERAS = {
    "1": [((1.2, 2.8, 1.45), (0.0, 0.0, 1.1)),     # A macro oil film on wall
          ((1.6, 2.6, 0.8), (0.38, 0.0, 0.3)),     # B oil pump + pickup in sump
          ((1.2, 2.6, 2.2), (0.0, -0.05, 1.95))],  # C gallery up to camshaft
    "2": [((1.2, 2.7, 1.45), (0.0, 0.0, 1.15)),    # A macro film thinning
          ((0.9, 2.0, 1.15), (0.0, 0.0, 1.05)),    # B scoring grooves close-up
          ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))],    # C wide dry cylinder
    "3": [((1.2, 2.7, 1.45), (0.0, 0.0, 1.15)),    # A macro piston gap
          ((1.4, 2.8, 0.9), (0.30, 0.28, 0.55)),   # B block crack + heat ring
          ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))],    # C wide seized piston
}

# Representative frame for --check (one per loop, mid-segment). Loop 3
# checks the macro gap camera (segment 1) — it is also the thumb_seize
# camera, so its framing must be proven before the queue.
CHECK_FRAME = {"1": 40, "2": 120, "3": 40}

# Per-loop object visibility (prefix match). Everything else stays as saved.
# OilFilm belongs to Loop 1 (healthy) AND Loop 2 (it thins there).
LOOP_SETS = {
    "1": ("OilPump", "OilPickup", "OilGallery", "OilFilm"),
    "2": ("OilFilm", "ScoreGroove"),
    "3": ("HeatRing", "BlockCrack"),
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


def setup_loop2_film_and_sparks(scene, ctrl):
    """Oil film thins and breaks (alpha 0.55 -> 0.05); friction micro-sparks
    (3 tiny emissive spheres parented to the piston) spike as the film
    breaks, frames ~180-200. Sparks are created here, not saved in the
    .blend — same pattern as the v2 Loop #1 sparks."""
    film_mat = bpy.data.materials["OilFilmMat6"]
    alpha = film_mat.node_tree.nodes.get("Principled BSDF").inputs["Alpha"]
    for f, a in ((1, 0.55), (120, 0.55), (200, 0.08), (240, 0.05)):
        alpha.default_value = a
        alpha.keyframe_insert(data_path="default_value", frame=f)
    for fc in film_mat.node_tree.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"

    spark_mat = bpy.data.materials.new("FrictionSparkMat6")
    spark_mat.use_nodes = True
    nt = spark_mat.node_tree
    nt.nodes.clear()
    out = nt.nodes.new("ShaderNodeOutputMaterial")
    em = nt.nodes.new("ShaderNodeEmission")
    em.inputs["Color"].default_value = (1.0, 0.75, 0.35, 1.0)
    em.inputs["Strength"].default_value = 0.0
    nt.links.new(em.outputs["Emission"], out.inputs["Surface"])
    spark_mat.diffuse_color = (1.0, 0.75, 0.35, 1.0)
    piston = bpy.data.objects["Piston"]
    for i, (x, y, z) in enumerate(((0.22, 0.12, 0.16), (-0.22, 0.12, 0.21),
                                   (0.0, 0.25, 0.16)), 1):
        bpy.ops.mesh.primitive_uv_sphere_add(radius=0.012, location=(x, y, z))
        s = bpy.context.active_object
        s.name = "FrictionSpark%d" % i
        s.data.materials.append(spark_mat)
        s.parent = piston
        s.matrix_parent_inverse = piston.matrix_world.inverted()
    for f, s in ((160, 0.0), (180, 800.0), (200, 800.0), (220, 0.0)):
        em.inputs["Strength"].default_value = s
        em.inputs["Strength"].keyframe_insert(data_path="default_value", frame=f)
    print("[LOOP2] oil film alpha 0.55->0.05 + friction sparks keyed (f180-200)",
          flush=True)


def setup_loop3_starve(frame_start, nframes):
    """OilStarveDriver 0 -> 1 over the loop (drives piston scale, heat-ring
    emission, block crack via the drivers in the .blend)."""
    starve = bpy.data.objects["OilStarveDriver"]
    for f, v in ((frame_start, 0.0), (frame_start + nframes - 1, 1.0)):
        starve["starve"] = v
        starve.keyframe_insert(data_path='["starve"]', frame=f)
    for fc in starve.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    print("[LOOP3] starve 0->1 keyed over %d frames" % nframes, flush=True)


def render_stills(scene, ctrl, args):
    """2 thumbnail stills (Gate A: hero cutaway + seizure moment).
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
        if o.name.startswith(ALL_V6_PREFIXES):
            o.hide_render = True
    set_camera_segment(scene, "3", 2)  # default wide view
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_cutaway.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_cutaway.png (default camera, angle 0)", flush=True)

    # Still B: seizure moment — loop 3 set visible, macro gap camera,
    # starve = 1 (gap closed, heat ring glowing), angle 0 (piston at TDC).
    set_loop_visibility("3")
    set_camera_segment(scene, "3", 0)
    bpy.data.objects["OilStarveDriver"]["starve"] = 1.0
    bpy.data.objects["OilStarveDriver"].update_tag()
    ctrl["angle"] = 0.0
    ctrl.update_tag()
    bpy.context.view_layer.update()
    scene.render.filepath = os.path.join(args.out, "thumb_seize.png")
    bpy.ops.render.render(write_still=True)
    print("[STILL] thumb_seize.png (macro gap camera, starve=1, angle 0)",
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
    if args.loop == "2":
        # Mid-collapse at the check frame: film half gone.
        bpy.data.materials["OilFilmMat6"].node_tree.nodes.get(
            "Principled BSDF").inputs["Alpha"].default_value = 0.3
    if args.loop == "3":
        bpy.data.objects["OilStarveDriver"]["starve"] = (f - 1) / float(FRAMES_PER_LOOP - 1)
        bpy.data.objects["OilStarveDriver"].update_tag()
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

    # --- fail fast if this is the WRONG .blend (v1, or an older version) --------
    missing = [n for n in ("OilPump", "OilFilm", "ScoreGroove1",
                           "OilStarveDriver") if n not in bpy.data.objects]
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    white = (abs(bg.inputs[0].default_value[0] - 1.0) < 0.01
             and abs(bg.inputs[1].default_value - 1.0) < 0.01)
    if missing or not white:
        print("[FATAL] %s is not the Video #11 .blend (missing=%s, white=%s). "
              "Upload engine_v11.blend from the VM "
              "(~/workspace/otomotif-3d-indonesia/blender/) to Drive first."
              % (args.blend, missing, white), flush=True)
        sys.exit(3)
    print("[CHECK] engine_v11.blend confirmed (v11 objects present, white world)",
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
        print("[LOOP1] healthy circulation (film alpha steady 0.55)", flush=True)
    elif args.loop == "2":
        setup_loop2_film_and_sparks(scene, ctrl)
    else:
        setup_loop3_starve(args.frame_start,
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
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(root, "engine_v11_pbr.blend"))

    print("[RENDER] loop %s: frames %d-%d, %dx%d, %d samples, device %s"
          % (args.loop, scene.frame_start, scene.frame_end,
             args.width, args.height, args.samples,
             scene.cycles.device), flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] loop %s frames in %s" % (args.loop, args.out), flush=True)


if __name__ == "__main__":
    main()
