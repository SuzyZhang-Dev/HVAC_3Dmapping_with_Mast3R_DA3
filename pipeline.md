# HVAC Mapping Pipeline

Complete step-by-step guide for processing pipe inspection videos into stitched 3D point clouds.

---

## Environment Setup

| Environment | Used for | Activate |
|---|---|---|
| `mast3r` | Steps 0, 1a, 1b, 1c, 1e, 1f, 2 | `conda activate mast3r` |
| `da3` | Step 1d | `conda activate da3` |

> **DA3 note:** always prefix with `KMP_DUPLICATE_LIB_OK=TRUE` on macOS.

---

## Directory Structure

### Single experiment (legacy)
```
data/experiments/exp_NNN/
  config.txt
  frames/frame_NNNNNN/rgb.jpg, depth_da3.npy, ...
  mast3r_output/poses.npy, focals.npy, ...
  final_output/dense_pointcloud.ply, slices/
  eval/pose_trajectory.png, quality_report.txt
```

### Multi-segment session (long video)
```
data/sessions/session_<timestamp>/
  segments.json                      ← manifest
  seg_000/exp_NNN/                   ← standard exp structure
  seg_001/exp_NNN/
  ...
  merged_pointcloud.ply              ← stitch output
```

---

## Step 0 — Video Segmentation

Watch the video, mark cut points in `mm:ss` format.

**Guidelines:**
- Each segment: 20-30 seconds
- Overlap between adjacent segments: 5-10 seconds (recommend 8s)
- Place cut points at locations with visible features (bends, joints, brackets)
- Keep turns in the middle of a segment, not at edges
- Each segment should produce ~40-60 frames after adaptive extraction

```bash
conda activate mast3r

python script/segment_video.py \
  --video ~/videos/pipe_2min.mp4 \
  --segments "0:00-0:35, 0:27-1:05, 0:57-1:40, 1:32-2:00" \
  --note "Building A, 4-inch duct"
```

**Output:** `data/sessions/session_<timestamp>/` with trimmed videos and exp directories.

**Check:** Open each trimmed video to confirm cut points are correct.

---

## Step 1 — Per-Segment Pipeline

For each segment, run Steps 1a–1f. **Start with the first segment to validate, then batch the rest.**

Replace `<EXP>` with the actual exp path, e.g.:
`data/sessions/session_xxx/seg_000/exp_023`

---

### Step 1a — Frame Extraction

```bash
conda activate mast3r

python script/extract_frames_from_video.py \
  --exp_dir <EXP> \
  --adaptive
```

**Check:** Open `<EXP>/frames/_preview.jpg` contact sheet. Verify frames cover the full segment without large gaps.

---

### Step 1b — Pose Estimation (MASt3R)

```bash
python script/extract_poses_mast3r.py \
  --exp_dir <EXP>
```

---

### Step 1c — Pose Quality Check

```bash
python script/evaluate_quality.py \
  --exp_dir <EXP>
```

**Check:** Open `<EXP>/eval/pose_trajectory.png`.

| Result | Action |
|---|---|
| All steps below 0.5m red line | Proceed to Step 1d |
| Large jumps above 0.5m | Run suggest_reextract (see below) |
| Small oscillations, no big jumps | Run suggest_reextract with tight thresholds |

**If jumps detected:**

```bash
python script/suggest_reextract.py \
  --exp_dir <EXP>
```

**If small oscillations (steps pass but trajectory wobbles):**

```bash
python script/suggest_reextract.py \
  --exp_dir <EXP> \
  --max_step 0.2 --max_rot 15
```

**Then insert suggested frames and re-run:**

```bash
python script/extract_frames_from_video.py \
  --exp_dir <EXP> \
  --force_frames <comma-separated indices>

python script/extract_poses_mast3r.py --exp_dir <EXP>
python script/evaluate_quality.py     --exp_dir <EXP>
```

Repeat until pose trajectory is smooth.

---

### Step 1d — Depth Estimation (DA3)

```bash
conda activate da3

KMP_DUPLICATE_LIB_OK=TRUE python script/generate_depth_da3.py \
  --exp_dir <EXP>
```

---

### Step 1e — Back-Projection

```bash
conda activate mast3r

python script/back_projection.py \
  --exp_dir <EXP> \
  --no_viewer
```

**Check:** Open `<EXP>/final_output/dense_pointcloud.ply` in MeshLab or ccViewer.

| Result | Action |
|---|---|
| Pipe shape looks correct | Proceed to Step 2 |
| Visible bulge or protrusion | Go to Step 1f |

---

### Step 1f — Slice Inspection & Frame Skipping (if needed)

**Generate per-frame slices:**

```bash
python script/back_projection.py \
  --exp_dir <EXP> \
  --no_viewer --per_frame
```

**Inspect:** Open slices in `<EXP>/final_output/slices/frame_NNNNNN.ply` individually. Identify which frames produce the bulge.

**Re-run skipping problem frames:**

```bash
python script/back_projection.py \
  --exp_dir <EXP> \
  --no_viewer \
  --skip_frames 30,31,32,33,34,35,37
```

**Verify** the cleaned point cloud, then proceed to Step 2.

---

## Step 2 — Stitch Segments

After at least 2 segments have `dense_pointcloud.ply`:

```bash
conda activate mast3r

python script/stitch_pointclouds.py \
  --session_dir data/sessions/session_<timestamp> \
  --voxel_size 0.05
```

Segments without point clouds are automatically skipped.

**Check:** View `merged_pointcloud.ply` in MeshLab or ccViewer.

| Result | Action |
|---|---|
| Segments aligned correctly | Done, or continue adding segments |
| Misaligned | Check overlap has enough features; adjust cut points or increase overlap |

---

## Quick Reference Table

| Step | Script | Env | Key Output |
|------|--------|-----|------------|
| 0 | `segment_video.py` | mast3r | session dir + trimmed videos |
| 1a | `extract_frames_from_video.py --adaptive` | mast3r | `frames/` + `frame_map.json` |
| 1b | `extract_poses_mast3r.py` | mast3r | `poses.npy`, `focals.npy` |
| 1c | `evaluate_quality.py` | mast3r | `pose_trajectory.png` |
| 1c+ | `suggest_reextract.py` | mast3r | `--force_frames` command |
| 1d | `generate_depth_da3.py` | da3 | `depth_da3.npy` per frame |
| 1e | `back_projection.py` | mast3r | `dense_pointcloud.ply` |
| 1f | `back_projection.py --per_frame` | mast3r | `slices/frame_NNNNNN.ply` |
| 2 | `stitch_pointclouds.py --session_dir` | mast3r | `merged_pointcloud.ply` |

---

## Common Issues

| Issue | Cause | Fix |
|---|---|---|
| Point cloud has bulge/protrusion | Pose oscillation or camera lingering on debris | Step 1f: slice inspection → skip problem frames |
| ICP stitch misaligned | Low-feature overlap region (plain pipe wall) | Re-cut with overlap at geometric features |
| ICP/RANSAC very slow | Overlap point clouds too large | Increase `--voxel_size` (try 0.05 or 0.1) |
| Pose jumps in evaluate | Insufficient frames at turns | `suggest_reextract.py` → insert frames → re-run mast3r |
| DA3 OpenMP conflict (macOS) | conda/macOS issue | Prefix with `KMP_DUPLICATE_LIB_OK=TRUE` |
| MASt3R OOM | Too many frames | Keep segments under 60 frames |

---

## MASt3R Default Parameters

Set in `config.txt` per experiment (defaults from `exp_config.py`):

```
mast3r_scenegraph       : swin-12
mast3r_matching_conf_thr: 0.0
mast3r_image_size       : 512
mast3r_optim_level      : refine+depth
```
