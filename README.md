# GitHub Actions CPU fallback — Otomotif 3D Indonesia Video #2

Draft prepared Fri 27 Nov 2026 ~17:20 WIB, after Colab refused a GPU on both
accounts (axl ~16:30 WIB, usage limits; andry ~17:04 WIB, no backend
available). The user asked "selain pakai colab?" at 17:04 WIB; the main-chat
answer offered GitHub Actions as the free fallback. This folder is the
prepared answer — nothing here has been pushed or run.

## Files

- `otomotif_video02_cpu_render.yml` — the workflow (read its header comment
  first: why it exists, what it renders, how it differs from Colab, and the
  honest "time estimate unknown" note). Validated YAML syntax on disk
  (python yaml.safe_load) on 27 Nov 2026.
- This README.

## What it renders

Exactly the Colab queue, same script (`render_loops_v2.py`, already supports
`--device CPU`) and same `engine_v2.blend` (bright white Jared Owen look):
Loop 1 / 2 / 3 at 1280x720, 32 samples, 240 frames each, plus 2 thumbnail
stills at 2560x1440 / 64 samples. 4 parallel matrix jobs, 360 min timeout
each. Frames + preview mp4s land as Actions artifacts (14-day retention).

## To use it (needs the user's go-ahead)

1. Create a PUBLIC GitHub repo (public = free Actions minutes; the
   2,000-min/month quota is private repos only).
2. Commit: `engine_v2.blend`, `render_loops_v2.py`, and the workflow file at
   `.github/workflows/otomotif_video02_cpu_render.yml`.
3. Actions tab → Run workflow → target `all` (or a single loop/stills).
4. Download the 4 artifacts; assembly + QC on the VM as usual. Note: the
   Sat 28 Nov 07:30 WIB Drive check only covers Colab output — check the
   Actions run page instead if this route was used.

## Order of attempts (as agreed in chat)

1. Retry Colab at 20:00 WIB tonight (19:45 WIB reminder is set, now warning
   to click Cancel — not Connect — if the GPU dialog refuses again).
2. Only if Colab still refuses: say "go" and Muse sets up this Actions run.
   Do NOT run both at once — the two routes would render the same frames
   twice and waste the night.

---

# GitHub Actions CPU fallback — Otomotif 3D Indonesia Videos #3+#4+#5

Added Sat 28 Nov 2026 ~19:00 WIB, after Colab refused a GPU again on axl
(~18:54 WIB, "Cannot connect to GPU backend — usage limits") and the
combined #3+#4+#5 queue produced 0/2,160 frames (18:30 WIB Drive check).
The user said "Go, siapkan GitHub Actions" at ~18:56 WIB. Nothing here has
been pushed or run.

## Files

- `otomotif_video030405_cpu_render.yml` — the workflow (read its header
  comment first: why it exists, what it renders, the script-interface
  verification, and the honest "time estimate unknown" note). Validated
  YAML syntax on disk (python yaml.safe_load) on 28 Nov 2026; matrix
  simulation confirmed exactly 12 jobs and correct `if:` filtering for
  video/target combinations.
- This README.

## What it renders

The full Colab queue for Videos #3 (Busi), #4 (CVT), #5 (Rem): 9 hero
loops x 240 frames @24fps, 1280x720, 32 samples, OIDN, plus 2 thumbnail
stills per video at 2560x1440 / 64 samples — 2,160 frames + 6 stills.
12 parallel matrix jobs (3 videos x loop1/loop2/loop3/stills), 360 min
timeout each. Frames + preview mp4s land as Actions artifacts (14-day
retention), named `otomotif-video0N-loopM-cpu` / `otomotif-video0N-stills-cpu`.

## Script interface — verified, no differences

`render_loops_v3.py`, `render_loops_v4.py`, `render_loops_v5.py` share
`render_loops_v2.py`'s argparse exactly (`--blend`, `--loop`, `--stills`,
`--out`, `--frames`, `--frame-start`, `--width`, `--height`, `--samples`,
`--device CPU`). Each script enforces its own script/.blend pairing with a
`[CHECK]` (exits 3 on a wrong .blend). Still filenames differ per video
(v3: thumb_cutaway/thumb_spark; v4: thumb_cvt/thumb_belt; v5:
thumb_cutaway/thumb_heat) — handled by the wildcard upload, no flag change.

## To use it (needs the user's go-ahead to create the repo / push)

1. Create a PUBLIC GitHub repo (public = free Actions minutes; the
   2,000-min/month quota is private repos only).
2. Commit into it:
   - `engine_v3.blend` (2,160,524 B, md5 `25d3e9b7fe261c0af7c78318036b271e`)
   - `engine_v4.blend` (2,132,020 B, md5 `fedf1bc8108790c9c831ee5b3ddf032c`)
   - `engine_v5.blend` (2,108,552 B, md5 `b70a6202bafb661bdea958b22e160247`)
   - `render_loops_v3.py`, `render_loops_v4.py`, `render_loops_v5.py`
   - this workflow at `.github/workflows/otomotif_video030405_cpu_render.yml`
   - this README (optional, for context)
3. Actions tab → this workflow → Run workflow → video `all`, target `all`
   (or one video / one loop / stills), samples `32`.
4. Download the 12 artifacts when done; assembly + QC on the VM as usual.
   The Drive check does NOT cover Actions output — check the Actions run
   page instead. Do NOT run this and Colab at the same time.

## Known notes

- Time estimate honestly unknown (never run); the first loop job's progress
  is the first real data point. 360-min timeout per job is the guardrail.
- A re-run of one loop restarts that loop from frame 1 (artifacts are
  per-run); dispatch a single video/loop only if that one failed.
- Cosmetic pre-existing issue in the Video #2 workflow (not touched here):
  its `name:` line is unquoted so YAML truncates it at `#2`; the #3–5
  workflow quotes its name to avoid the same truncation.
