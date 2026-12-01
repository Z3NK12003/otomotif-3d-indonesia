#!/usr/bin/env python3
"""
Otomotif 3D Indonesia — Video #1 (4-Tak): EEVEE segment CHUNK renderer.

Renders ONE chunk [frame_start, frame_end] of ONE EEVEE segment, with the
angle sweep and camera cuts keyframed at ABSOLUTE frame numbers — so the
frames are pixel-identical to a full-segment render by render_eevee_v1.py.

WHY THIS EXISTS (read before "fixing" it away):
render_eevee_v1.py keys its angle sweep at frames 1..N where N = --frames,
and its camera cuts at absolute frames (1/279, 1/263, 1/245) with
`if f > N: break`. Rendering a mid-segment chunk with --frame-start/--frames
would therefore render every frame at the END angle (180/360/720 deg) with
the wrong camera. This wrapper keys the sweep at frames 1..SEG_FRAMES[seg]
(the full segment) and renders only the requested absolute range.
Nothing else differs: same .blend fail-fast validation, same EEVEE settings
(720p, 32 TAA samples), same output naming (frame_####.png, ABSOLUTE frame
numbers, so chunks of one segment merge by filename), same
use_overwrite=False.

Chunks (split at the hard camera cuts, so each chunk is a single camera;
the cut takes effect AT the keyframe under CONSTANT interpolation —
verified by probe: seg 3 frame 278 = cam A, frame 279 = cam B):
    seg 3 Hisap    557f: a = 1-278 (cam A), b = 279-557 (cam B)
    seg 4 Kompresi 526f: a = 1-262 (cam A), b = 263-526 (cam B)
    seg 6 Buang    490f: a = 1-244 (cam A), b = 245-490 (cam B)
Total 6 chunks = 1,573 frames. Each chunk is one GitHub Actions matrix job
(workflow otomotif_video01_eevee_cpu_render.yml).

The segment constants are imported from render_eevee_v1.py when it sits
next to this file (same repo root); the inline copies below are the fallback
and MUST match render_eevee_v1.py (md5 d5bcba678c4b76601515cd5daa28a8df).

USAGE (Blender 4.5.3, -b; CPU/llvmpipe on GitHub Actions):
    blender -b --python-exit-code 1 --python render_eevee_v1_chunk.py -- \
        --blend eevee_v1_seg3.blend --seg 3 \
        --frame-start 280 --frame-end 557 --out out/v1seg3b

OUTPUT: frame_####.png sequence in --out (assemble with ffmpeg).
"""
import argparse
import os
import sys

import bpy
from mathutils import Vector

FPS = 24

try:
    import render_eevee_v1 as _v1
    SEG_FRAMES = _v1.SEG_FRAMES
    SEG_ANGLE = _v1.SEG_ANGLE
    SEG_CAMERAS = _v1.SEG_CAMERAS
    SEG_MARKERS = _v1.SEG_MARKERS
    _SRC = "render_eevee_v1.py"
except Exception:
    # Fallback copies — MUST match render_eevee_v1.py verbatim.
    SEG_FRAMES = {"3": 557, "4": 526, "6": 490}
    SEG_ANGLE = {"3": (0.0, 180.0), "4": (180.0, 360.0), "6": (540.0, 720.0)}
    SEG_CAMERAS = {
        "3": [(1, ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))),
              (279, ((1.9, 3.8, 1.8), (0.0, 0.0, 1.05)))],
        "4": [(1, ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))),
              (263, ((1.9, 3.8, 1.8), (0.0, 0.0, 1.05)))],
        "6": [(1, ((2.2, 6.0, 2.3), (0.0, 0.0, 0.75))),
              (245, ((1.9, 3.8, 1.8), (0.0, 0.0, 1.05)))],
    }
    SEG_MARKERS = ("EngineDriver", "GasVolume", "CameraTarget")
    _SRC = "inline fallback"


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    p = argparse.ArgumentParser()
    p.add_argument("--blend", required=True)
    p.add_argument("--seg", choices=["3", "4", "6"], required=True)
    p.add_argument("--frame-start", type=int, required=True,
                   help="absolute first frame of this chunk (inclusive)")
    p.add_argument("--frame-end", type=int, required=True,
                   help="absolute last frame of this chunk (inclusive)")
    p.add_argument("--out", required=True)
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--samples", type=int, default=32,
                   help="TAA samples (32 = as verified in the check stills)")
    return p.parse_args(argv)


def keyframe_angle_sweep_abs(scene, ctrl, seg):
    """Keyframe EngineDriver angle over the FULL segment range, LINEAR.
    Absolute frames 1..SEG_FRAMES[seg] — identical keys to a full-segment
    render by render_eevee_v1.py, so every frame evaluates the same angle."""
    nframes = SEG_FRAMES[seg]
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
    print("[ANGLE] seg %s: sweep %.0f -> %.0f deg over frames 1-%d (absolute)"
          % (seg, a0, a1, nframes), flush=True)


def keyframe_camera_segments_abs(scene, seg):
    """Keyframe camera + target at the segment's absolute cut frames.
    CONSTANT (hard cuts). Same keys as render_eevee_v1.py for a full render."""
    cam = scene.camera
    target = bpy.data.objects["CameraTarget"]
    entries = SEG_CAMERAS[seg]
    for i, (f, (loc, tgt)) in enumerate(entries):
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


def main():
    args = parse_args()
    print("[CHUNK] constants from %s; seg %s frames %d-%d"
          % (_SRC, args.seg, args.frame_start, args.frame_end), flush=True)
    if not (1 <= args.frame_start <= args.frame_end <= SEG_FRAMES[args.seg]):
        print("[FATAL] chunk %d-%d outside seg %s range 1-%d."
              % (args.frame_start, args.frame_end, args.seg,
                 SEG_FRAMES[args.seg]), flush=True)
        sys.exit(2)
    bpy.ops.wm.open_mainfile(filepath=args.blend)
    scene = bpy.context.scene
    ctrl = bpy.data.objects["EngineDriver"]

    # --- fail fast if this is the WRONG .blend (same check as
    # render_eevee_v1.py) -----------------------------------------------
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

    keyframe_angle_sweep_abs(scene, ctrl, args.seg)
    keyframe_camera_segments_abs(scene, args.seg)

    # --- EEVEE, 720p, TAA samples (same as render_eevee_v1.py) -------------
    scene.render.engine = "BLENDER_EEVEE_NEXT"
    scene.eevee.taa_render_samples = args.samples
    scene.render.resolution_x = args.width
    scene.render.resolution_y = args.height
    scene.render.resolution_percentage = 100
    scene.render.fps = FPS
    scene.render.image_settings.file_format = "PNG"
    # Resume-safe: already-rendered frames are skipped on a re-run.
    scene.render.use_overwrite = False

    scene.frame_start = args.frame_start
    scene.frame_end = args.frame_end
    os.makedirs(args.out, exist_ok=True)
    scene.render.filepath = os.path.join(args.out, "frame_####")

    print("[RENDER] seg %s chunk: frames %d-%d (%d frames), %dx%d, "
          "%d TAA samples, EEVEE"
          % (args.seg, scene.frame_start, scene.frame_end,
             args.frame_end - args.frame_start + 1,
             args.width, args.height, scene.eevee.taa_render_samples),
          flush=True)
    bpy.ops.render.render(animation=True)
    print("[DONE] seg %s chunk frames %d-%d in %s"
          % (args.seg, args.frame_start, args.frame_end, args.out),
          flush=True)


if __name__ == "__main__":
    main()
