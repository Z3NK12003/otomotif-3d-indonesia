#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #1 (4-Tak): EEVEE segment renderer.

Renders ONE EEVEE segment from its eevee_v1_segN.blend (DARK PBR look, same
world/lights as the PBR hero loops) at 720p, EEVEE-Next. Mirrors
render_eevee_seg.py (Video #2) patterns: hard camera cuts with CONSTANT
interpolation, resume-safe frames (use_overwrite=False), fail-fast on the
wrong .blend, --check stills for framing verification (Workbench variant for
the fastest local check).

Segments (durations locked to the Charon TTS clips, ffprobe 2026-11-28):
    Seg 3 Hisap    (557 fr = 23.18 s): angle sweep 0 -> 180 deg.
        Piston TDC->BDC, intake valve opens, blue gas fills the chamber.
        2 cameras (wide cutaway, then closer 3/4 on piston/valves/gas).
    Seg 4 Kompresi (526 fr = 21.88 s): angle sweep 180 -> 360 deg.
        Both valves shut, piston BDC->TDC, orange gas compressed.
        2 cameras (same framings as seg 3).
    Seg 6 Buang    (490 fr = 20.40 s): angle sweep 540 -> 720 deg.
        Exhaust valve opens, piston BDC->TDC, grey gas pushed out.
        2 cameras (same framings as seg 3).

The angle sweep is ONE slow pass over the stroke (an explainer, not a race
engine): the narration describes the stroke while it plays once, slowly.
GasVolume colour follows the angle drivers already in the .blend
(blue 0-180, orange 180-360, grey 540-720). No spark: the flash lives in
Loop 2 (Seg 5 Kerja), not in these segments.

USAGE (local CPU/llvmpipe — 1 core, nice; check stills only):
    taskset -c 0 nice -n 10 blender -b --python-exit-code 1 \\
        --python render_eevee_v1.py -- --blend eevee_v1_seg3.blend \\
        --seg 3 --check --out out/v1seg3/check
    taskset -c 0 nice -n 10 blender -b --python-exit-code 1 \\
        --python render_eevee_v1.py -- --blend eevee_v1_seg3.blend \\
        --seg 3 --check --workbench --out out/v1seg3/check   (fastest)

Full render (NOT on this VM: ~77-88 s/frame on 1-core llvmpipe at 720p/32
samples, measured 2026-11-28; 1,573 frames total. Run on Kaggle T4):
    ... --seg 3 --out <outdir>   (same script, EEVEE uses the GPU there)

OUTPUT: frame_####.png sequence in --out (assemble with ffmpeg).
"""
import argparse
import os
import sys

import bpy
from mathutils import Vector

FPS = 24

# Frame counts = ceil(TTS duration * 24), so the picture never runs short
# of the audio. TTS durations (ffprobe): 23.18 / 21.88 / 20.40 s.
SEG_FRAMES = {"3": 557, "4": 526, "6": 490}

# Angle sweep per segment (deg, EngineDriver["angle"]): one slow pass over
# the stroke. LINEAR interpolation.
SEG_ANGLE = {"3": (0.0, 180.0), "4": (180.0, 360.0), "6": (540.0, 720.0)}

# (start_frame, (camera loc, target loc)) per segment. Hard cuts at the
# listed frames; CONSTANT interpolation holds the framing inside a segment.
# Cam A: the .blend default wide cutaway. Cam B: closer 3/4 on the chamber.
# Cam B pulled back 30 Nov 2026 ((1.6, 3.2, 1.6) -> (1.9, 3.8, 1.8)): the
# first check stills cut the spark-plug tops at the top edge.
SEG_CAMERAS = {
    "3": [(1, ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))),
          (279, ((1.9, 3.8, 1.8), (0.0, 0.0, 1.05)))],
    "4": [(1, ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))),
          (263, ((1.9, 3.8, 1.8), (0.0, 0.0, 1.05)))],
    "6": [(1, ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))),
          (245, ((1.9, 3.8, 1.8), (0.0, 0.0, 1.05)))],
}
# Segment index of each camera entry above (for check stills).
SEG_CAM_INDEX = {"3": [0, 1], "4": [0, 1], "6": [0, 1]}

# Representative frame per camera angle, for --check stills (mid-segment).
CHECK_FRAMES = {
    "3": [140, 420],
    "4": [130, 400],
    "6": [120, 370],
}

# Marker objects that MUST exist in the segment .blend (fail-fast).
SEG_MARKERS = ("EngineDriver", "GasVolume", "CameraTarget")


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--blend", required=True)
    p.add_argument("--seg", choices=["3", "4", "6"], default="3")
    p.add_argument("--check", action="store_true",
                   help="render 1 fast still per camera angle")
    p.add_argument("--workbench", action="store_true",
                   help="use Workbench for --check (fastest local framing check)")
    p.add_argument("--out", required=True)
    p.add_argument("--frames", type=int, default=None,
                   help="override frame count (default: segment length)")
    p.add_argument("--frame-start", type=int, default=1)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--samples", type=int, default=None,
                   help="TAA samples (default 16 for --check, 32 for full)")
    return p.parse_args(argv)


def set_camera_segment(scene, seg, seg_index):
    cam = scene.camera
    target = bpy.data.objects["CameraTarget"]
    loc, tgt = SEG_CAMERAS[seg][seg_index][1]
    cam.location = Vector(loc)
    target.location = Vector(tgt)
    bpy.context.view_layer.update()


def keyframe_camera_segments(scene, seg, nframes):
    """Keyframe camera + target at segment boundaries. CONSTANT (hard cuts)."""
    cam = scene.camera
    target = bpy.data.objects["CameraTarget"]
    entries = SEG_CAMERAS[seg]
    for i, (f, (loc, tgt)) in enumerate(entries):
        if f > nframes:
            break
        cam.location = Vector(loc)
        target.location = Vector(tgt)
        cam.keyframe_insert(data_path="location", frame=f)
        target.keyframe_insert(data_path="location", frame=f)
    for o in (cam, target):
        for fc in o.animation_data.action.fcurves:
            for kp in fc.keyframe_points:
                kp.interpolation = "CONSTANT"
    bpy.context.view_layer.update()
    print("[CAM] seg %s: %d camera keys (frames %s)"
          % (seg, len(entries), [f for f, _ in entries]), flush=True)


def keyframe_angle_sweep(scene, ctrl, seg, nframes):
    """Keyframe EngineDriver angle over the stroke range, LINEAR (one slow
    pass). Removes any stale angle fcurve first."""
    a0, a1 = SEG_ANGLE[seg]
    if ctrl.animation_data is not None and ctrl.animation_data.action is not None:
        for fc in list(ctrl.animation_data.action.fcurves):
            if fc.data_path == '["angle"]':
                ctrl.animation_data.action.fcurves.remove(fc)
    ctrl["angle"] = a0
    ctrl.keyframe_insert(data_path='["angle"]', frame=1)
    ctrl["angle"] = a1
    ctrl.keyframe_insert(data_path='["angle"]', frame=nframes)
    for fc in ctrl.animation_data.action.fcurves:
        for kp in fc.keyframe_points:
            kp.interpolation = "LINEAR"
    print("[ANGLE] seg %s: sweep %.0f -> %.0f deg over %d frames"
          % (seg, a0, a1, nframes), flush=True)


def render_check(scene, ctrl, args):
    """1 fast still per camera angle at the representative frames."""
    nframes = args.frames if args.frames else SEG_FRAMES[args.seg]
    os.makedirs(args.out, exist_ok=True)
    if args.workbench:
        scene.render.engine = "BLENDER_WORKBENCH"
        print("[CHECK] Workbench stills", flush=True)
    else:
        scene.render.engine = "BLENDER_EEVEE_NEXT"
        scene.eevee.taa_render_samples = args.samples if args.samples else 16
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.image_settings.file_format = "PNG"
    for i, f in enumerate(CHECK_FRAMES[args.seg]):
        set_camera_segment(scene, args.seg, SEG_CAM_INDEX[args.seg][i])
        # CRITICAL: set the scene frame BEFORE rendering, so the keyframed
        # angle sweep and every driver (gas height/colour) evaluates at the
        # check frame instead of frame 1.
        scene.frame_set(f)
        ctrl.update_tag()
        bpy.context.view_layer.update()
        scene.render.filepath = os.path.join(
            args.out, "v1seg%s_cam%d_check.png" % (args.seg, i + 1))
        bpy.ops.render.render(write_still=True)
        print("[CHECK] v1seg%s_cam%d_check.png (frame %d, angle %.1f)"
              % (args.seg, i + 1, f, ctrl["angle"]), flush=True)


def main():
    args = parse_args()
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    ctrl = bpy.data.objects["EngineDriver"]

    # --- fail fast if this is the WRONG .blend ------------------------------
    missing = [n for n in SEG_MARKERS if n not in bpy.data.objects]
    gas = bpy.data.objects.get("GasVolume")
    gas_hidden = gas.hide_render if gas is not None else True
    world = bpy.data.worlds[0]
    bg = world.node_tree.nodes.get("Background")
    dark = max(bg.inputs[0].default_value[0],
               bg.inputs[0].default_value[1],
               bg.inputs[0].default_value[2]) < 0.1
    if missing or gas_hidden or not dark:
        print("[FATAL] %s is not a Video #1 EEVEE seg %s .blend "
              "(missing=%s, gas_hidden=%s, dark_world=%s)."
              % (args.blend, args.seg, missing, gas_hidden, dark),
              flush=True)
        sys.exit(3)
    print("[CHECK] eevee_v1_seg%s.blend confirmed "
          "(markers present, GasVolume visible, dark world)" % args.seg,
          flush=True)

    # --- QC label is a verification artifact: never in the render -----------
    label = bpy.data.objects.get("AngleLabel")
    if label is not None:
        label.hide_render = True

    nframes = args.frames if args.frames else SEG_FRAMES[args.seg]
    keyframe_angle_sweep(scene, ctrl, args.seg, nframes)
    keyframe_camera_segments(scene, args.seg, nframes)
    if args.check:
        render_check(scene, ctrl, args)
        print("[DONE] check stills in %s" % args.out, flush=True)
        return

    # --- EEVEE, 720p, TAA samples -------------------------------------------
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = args.samples if args.samples else 32
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    # Resume-safe: already-rendered frames are skipped on a re-run.
    scene.render.use_overwrite = False

    scene.frame_start = args.frame_start
    scene.frame_end = args.frame_start + nframes - 1
    os.makedirs(args.out, exist_ok=True)
    scene.render.filepath = os.path.join(args.out, "frame_####")

    print("[RENDER] seg %s: frames %d-%d, %dx%d, %d TAA samples, EEVEE"
          % (args.seg, scene.frame_start, scene.frame_end,
             args.width, args.height, scene.eevee.taa_render_samples),
          flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] seg %s frames in %s" % (args.seg, args.out), flush=True)


if __name__ == "__main__":
    main()
