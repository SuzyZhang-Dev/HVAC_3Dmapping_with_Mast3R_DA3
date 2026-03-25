# HVAC Mapping Pipeline

Local algorithm validation pipeline (Epic 2).  
Hardware integration (OAK-D + Jetson) starts in Epic 3.

---

## Environment Setup

| Environment | Used for | Activate |
|---|---|---|
| `mast3r` | Steps 1, 2, 4, 5 | `conda activate mast3r` |
| `da3` | Step 3 | `conda activate da3` |

> **DA3 note:** always prefix with `KMP_DUPLICATE_LIB_OK=TRUE` on macOS.

Machine-specific paths (edit once, never again):
- `MAST3R_ROOT` in `extract_poses_mast3r.py` line ~20
- `DA3_ROOT` in `generate_depth_da3.py` line ~20  
- Or set as env vars: `export MAST3R_ROOT=/path/to/mast3r`

---

## Experiment Directory Structure

```
data/
  raw_videos/
    exp_001_corridor.mp4         ← copied here by new_experiment.py
  experiments/
    exp_001/
      config.txt                 ← parameters + auto-written results
      frames/
        frame_000000/
          rgb.jpg                ← video frame (Epic 2) / OAK-D RGB (Epic 3)
          mono_left.jpg          ← OAK-D left mono (Epic 3)
          mono_right.jpg         ← OAK-D right mono (Epic 3; role TBC in Epic 4 — may be used for stereo MASt3R)
          depth_stereo.npy       ← OAK-D VPU depth, uint16 mm (Epic 3)
          depth_da3.npy          ← DA3 output (Step 3)
          depth_fused.npy        ← fused depth (Epic 3+)
        frame_000001/
          ...
      mast3r_output/
        poses.npy                ← (N, 4, 4) cam-to-world
        focals.npy               ← (N,) focal lengths in pixels
        principal_points.npy     ← (N, 2) cx, cy
        poses_readable.txt       ← human-readable version
        sparse_pointcloud.ply    ← coloured sparse point cloud
        cache/                   ← MASt3R intermediate files (.gitignore)
      final_output/
        dense_pointcloud.ply     ← back-projection output
        measurements.json        ← Epic 5 placeholder
      eval/
        pose_trajectory.png
        depth_scale_fit.png
        quality_report.txt
```

---

## config.txt Fields

Fields you fill before each experiment:

| Field | Description | Example |
|---|---|---|
| `scene_type` | Scene geometry | `straight` / `corner` / `mixed` |
| `lighting` | Lighting condition | `indoor_bright` / `dark_simulated` |
| `video_source` | Filename in `raw_videos/` | `exp_001_corridor.mp4` |
| `input_source` | Data source | `video` (Epic 2) / `oakd` (Epic 3) |
| `depth_source` | Depth to use in back-projection | `da3` / `stereo` / `fused` |
| `extract_fps` | Target frame rate for extraction | `2` |
| `extract_max_frames` | Max frames to extract | `50` |
| `da3_model` | DA3 model variant | `DA3-SMALL` |

Fields auto-written by `evaluate_quality.py` — do not fill manually:

| Field | Written by |
|---|---|
| `pose_check_result` | `evaluate_quality.py` |
| `depth_scale_result` | `evaluate_quality.py` |
| `overall_verdict` | `evaluate_quality.py` |

MASt3R hyperparameters (`mast3r_lr1`, `mast3r_niter1`, etc.) have sensible
defaults. Only change them if you are deliberately experimenting.

---

## Pipeline Steps

### Step 0 — Create experiment

```bash
conda activate mast3r
python script/new_experiment.py \
  --video ~/path/to/video.mp4 \
  --note "indoor corridor, straight section"
```

Then open the generated `config.txt` and fill in:
- `scene_type`
- `lighting`
- `video_source` (just the filename, e.g. `exp_002_corridor.mp4`)

---

### Step 1 — Extract frames

**Environment:** `mast3r` (or any env with opencv)

```bash
python script/extract_frames_from_video.py --exp_dir data/experiments/exp_NNN
```

**Override config values on the fly if needed:**
```bash
python script/extract_frames_from_video.py --exp_dir data/experiments/exp_NNN \
  --fps 3 --max_frames 60
```

**Input:** `raw_videos/<video_source>`  
**Output:** `frames/frame_NNNNNN/rgb.jpg`  
**Also generates:** `frames/_preview.jpg` — contact sheet for quick quality check

**What to check:**
- Open `_preview.jpg` and visually scan for dark, blurry, or duplicate frames
- Delete bad frame bundles manually if needed (whole `frame_NNNNNN/` directory)
- Console will warn if fewer than 10 frames were saved

---

### Step 2 — MASt3R pose extraction

**Environment:** `mast3r`

```bash
conda activate mast3r
python script/extract_poses_mast3r.py --exp_dir data/experiments/exp_NNN
```

**Input:** `frames/frame_NNNNNN/rgb.jpg`  
**Output:**
- `mast3r_output/poses.npy` — (N, 4, 4) camera-to-world transforms
- `mast3r_output/focals.npy` — focal lengths
- `mast3r_output/principal_points.npy` — principal points
- `mast3r_output/poses_readable.txt` — human-readable version
- `mast3r_output/sparse_pointcloud.ply` — coloured sparse cloud

**What to check:**
- Console sanity check: all `det(R)` should be `1.0000 [OK]`
- If any show `WARN det≠1`, the pose for that frame is unreliable
- Runtime: ~5–15 min on M3 Pro depending on frame count

---

### Step 3 — DA3 depth estimation

**Environment:** `da3`

```bash
conda activate da3
KMP_DUPLICATE_LIB_OK=TRUE python script/generate_depth_da3.py \
  --exp_dir data/experiments/exp_NNN
```

**Input:** `frames/frame_NNNNNN/rgb.jpg`  
**Output:**
- `frames/frame_NNNNNN/depth_da3.npy` — float32 relative depth, for back-projection
- `frames/frame_NNNNNN/depth_da3.png` — uint8 preview, for visual inspection

**What to check:**
- Open a few `depth_da3.png` files — brighter = closer, darker = further
- Depth should look spatially consistent across the sequence
- `gsplat` warning on startup is harmless, ignore it

---

### Step 4 — Back-projection

**Environment:** `mast3r` (needs open3d + numpy)

```bash
conda activate mast3r
python script/back_projection.py --exp_dir data/experiments/exp_NNN
```

Add `--no_viewer` to skip the interactive Open3D window (e.g. on headless machines):
```bash
python script/back_projection.py --exp_dir data/experiments/exp_NNN --no_viewer
```

**Input:**
- `mast3r_output/poses.npy`, `focals.npy`, `principal_points.npy`
- `frames/frame_NNNNNN/depth_da3.npy` (or `depth_stereo.npy` / `depth_fused.npy` depending on `depth_source`)

**Output:** `final_output/dense_pointcloud.ply`

**What to check:**
- Open3D viewer opens automatically (close to continue)
- Point cloud should show a recognisable scene shape
- Obvious signs of failure: all points collapsed to one location, or extreme outliers far from the main cloud

---

### Step 5 — Quality evaluation

**Environment:** `mast3r`

```bash
python script/evaluate_quality.py --exp_dir data/experiments/exp_NNN
```

**Input:**
- `mast3r_output/poses.npy`, `focals.npy`, `principal_points.npy`
- `mast3r_output/sparse_pointcloud.ply`
- `frames/frame_NNNNNN/depth_da3.npy`

**Output:**
- `eval/pose_trajectory.png` — 3D camera path + step size bar chart
- `eval/depth_scale_fit.png` — DA3 vs MASt3R depth scatter plots per frame
- `eval/quality_report.txt` — full text report
- `config.txt` — auto-updated with `pose_check_result`, `depth_scale_result`, `overall_verdict`

**What the checks mean:**

*Check 1 — Pose continuity*
- Step size between consecutive frames should be < 0.5 m
- Rotation between frames should be < 45°
- FAIL = pose jump, likely a reconstruction error for that frame pair

*Check 2 — Depth scale alignment*
- Pearson r between DA3 relative depth and MASt3R metric depth
- r > 0.7 = PASS, depth can be reliably scaled to metric
- r < 0.7 = FAIL, DA3 and MASt3R disagree — back-projection result is unreliable
- WARN (few sparse pts) = not enough MASt3R points projected into that frame to judge

**Verdict guide:**

| Verdict | Meaning | Action |
|---|---|---|
| `GOOD` | All checks pass | Proceed, result is usable |
| `WARN` | 1–2 issues | Check flagged frames, may still be usable |
| `FAIL` | 3+ issues | Re-run MASt3R, consider changing parameters |

---

## Switching to OAK-D Input (Epic 3)

Step 1 (`extract_frames_from_video.py`) is replaced by `capture_and_save.py` running
on the Jetson. Steps 2–5 run on Mac as before and are completely unaware of the data source.

### Step 0b — Capture frames on Jetson (replaces Step 1)

```bash
# On Jetson (SSH in first)
ssh iml@192.168.50.15 / ssh jetson
python3 ~/scripts/capture_and_save.py --delay 10 --save_fps 2 --max_frames 50
```

Key parameters (mirror pipeline.md config fields):

| Flag | Config field | Default |
|---|---|---|
| `--save_fps` | `extract_fps` | 2 |
| `--max_frames` | `extract_max_frames` | 50 |
| `--delay` | — | 0 (seconds countdown before recording starts) |

### Transfer to Mac

```bash
# On Mac
scp -r iml@192.168.50.15:/home/iml/duct_capture/exp_<timestamp> ~/data/experiments/
```

Then open `config.txt` inside the experiment directory and fill in `scene_type` and
`lighting` before running Step 2. The `frames/frame_NNNNNN/` layout is identical to
Epic 2 — Steps 2–5 continue unchanged.

> In `config.txt`, set:
> ```
> input_source : oakd
> depth_source : stereo   # or fused, once DA3 fusion is validated in Epic 4
> ```

Steps 2–5 are completely unaware of the data source.

---

## Quick Reference

```bash
# ── Epic 2: video input (Mac only) ──────────────────────────────────────────
conda activate mast3r

python script/new_experiment.py --video raw_videos/xxx.mp4 --note "your note"
# → edit config.txt: fill scene_type, lighting, video_source

python script/extract_frames_from_video.py  --exp_dir data/experiments/exp_NNN
python script/extract_poses_mast3r.py       --exp_dir data/experiments/exp_NNN

# ── Epic 3: OAK-D input (Jetson capture → Mac processing) ───────────────────
# On Jetson:
#   ssh iml@192.168.50.15
#   python3 ~/scripts/capture_and_save.py --delay 10 --save_fps 2 --max_frames 50
#
# On Mac:
#   scp -r iml@192.168.50.15:/home/iml/duct_capture/exp_<ts> ~/data/experiments/
#   → edit config.txt: fill scene_type, lighting; set input_source=oakd
#
# Then continue from Step 2 on Mac as normal:
conda activate mast3r
python script/extract_poses_mast3r.py       --exp_dir data/experiments/exp_NNN

conda activate da3
KMP_DUPLICATE_LIB_OK=TRUE \
python script/generate_depth_da3.py         --exp_dir data/experiments/exp_NNN

conda activate mast3r
python script/back_projection.py            --exp_dir data/experiments/exp_NNN
python script/evaluate_quality.py           --exp_dir data/experiments/exp_NNN
```

---

## Known Issues & Gotchas

**MASt3R memory on M3 Pro (18 GB)**
- Keep `extract_max_frames` ≤ 50–60
- If MASt3R crashes with OOM, reduce to 30 and re-run

**DA3 OpenMP conflict on macOS**
- Always use `KMP_DUPLICATE_LIB_OK=TRUE` prefix
- This is a known conda/macOS issue, does not affect results

**Frame count mismatch**
- If poses and depth maps have different counts, scripts use `min(N_poses, N_depths)`
- Root cause: usually a crash mid-run — check which step produced fewer outputs

**Low Pearson r on depth scale check**
- Common in low-texture scenes (plain walls, uniform surfaces)
- MASt3R produces few sparse points in these areas → not enough reference points for scale fitting
- Mitigation: add supplemental LED lighting, or use `mast3r_min_conf_thr : 1.0` to keep more (noisier) points

**`sparse_pointcloud.ply` missing**
- Generated in Step 2 as optional export
- If missing, depth scale check (Step 5) is skipped automatically
- Re-run Step 2 to regenerate it