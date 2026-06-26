# HVAC Mapping Pipeline

End-to-end guide for turning duct-inspection data into stitched 3D point clouds.

The pipeline supports **two capture sources**. **OAK-D (Track A) is the primary path.** The video path (Track B) was the project's preliminary work and is kept as an option for footage that has no stereo or IMU.

| Source | Input | Depth | Role |
|---|---|---|---|
| **OAK-D** (Track A) | Jetson + OAK-D Lite live capture | Stereo (metric) + DA3 + fused | Primary — on-site capture, metric scale, IMU-aware |
| **Video** (Track B) | A single video file | DA3 (mono) | Preliminary — phone or off-the-shelf camera, no stereo/IMU |

> After the source-specific steps the two tracks converge on the same per-segment processing (MASt3R → depth → back-projection → stitch).

---

## Environment Setup

| Environment | Used for | Activate |
|---|---|---|
| `mast3r` | All MASt3R / Open3D / fusion / stitch steps | `conda activate mast3r` |
| `da3` | DA3 depth only | `conda activate da3` |
|`.venv`| Jetson side capture | `source .venv/bin/activate` |

> **DA3 note:** always prefix with `KMP_DUPLICATE_LIB_OK=TRUE` on macOS.

> Why two envs on backend: MASt3R and DA3 pin conflicting versions of torch / numpy and ship their own CUDA extensions, so they're kept isolated for now. Merging into a single env is deferred until the algorithm side stabilizes.

---

## Directory Structure

### Single experiment (legacy / OAK-D source experiment)
```
data/experiments/exp_NNN/
  config.txt
  stereo_intrinsics.json              ← OAK-D only (left mono, rectified)
  session_log.csv                     ← OAK-D only (per-frame timestamps)
  _preview.jpg                        ← contact sheet (segment_oakd --preview_only)
  frames/frame_NNNNNN/
    rgb.jpg                           ← always
    mono_left.jpg, mono_right.jpg     ← OAK-D only
    depth_stereo.npy                  ← OAK-D only (uint16 mm)
    depth_da3.npy, conf_da3.npy       ← after Step "Depth (DA3)"
    depth_fused.npy                   ← after Step "Fuse stereo+DA3"
    imu.json                          ← OAK-D only
  mast3r_output/
    poses.npy, focals.npy, sparse_pointcloud.ply
    poses_aligned.npy, sparse_pointcloud_aligned.ply  ← after gravity align
    poses_metric.npy                  ← after back_projection w/ stereo or fused
    gravity_alignment.json
  final_output/
    dense_pointcloud.ply, projected_frames.json
    slices/frame_NNNNNN.ply           ← --per_frame
    dense_mesh.ply, dense_pointcloud_tsdf.ply  ← --tsdf
  eval/pose_trajectory.png, quality_report.txt
  fusion_report.json                  ← after fuse_stereo_da3
```

### Multi-segment session
```
data/sessions/session_<timestamp>/
  segments.json                       ← manifest (overlap_frames, source paths)
  seg_000/exp_NNN/                    ← standard exp structure (hardlinked frames)
  seg_001/exp_NNN/
  ...
  merged_pointcloud.ply               ← stitch_pointclouds_video output
  merged_multiway.ply                 ← stitch_multiway output
  multiway_poses.npy, multiway_edges.json
```

---

# Track A — OAK-D + Jetson Source

## Step A0 — Jetson Capture API (one-time setup)

The Jetson runs a FastAPI service (`script/jetson/main.py`) that wraps `capture_save2jetson.py` and serves a mobile-friendly web UI on port 8000. Setup is documented in the header of `script/jetson/oakd-capture-api.service`. Summary:

```bash
# 1. WiFi: hotspot mode (recommended, Jetson at 10.42.0.1)
sudo nmcli device wifi hotspot ifname wlan0 ssid "iml" password "iml2026"
sudo nmcli connection modify Hotspot connection.autoconnect yes \
  connection.autoconnect-priority 100

# 2. Deploy
scp -r script/jetson/ iml@<jetson-ip>:/home/iml/jetson_capture_api/

# 3. Install deps
cd /home/iml/jetson_capture_api
cp .env.example .env       # edit API_USERNAME / API_PASSWORD
pip install -r requirements.txt

# 4. systemd
sudo cp oakd-capture-api.service /etc/systemd/system/
sudo systemctl daemon-reload
sudo systemctl enable --now oakd-capture-api

# Logs / status
sudo systemctl status oakd-capture-api
journalctl -u oakd-capture-api -f
```

## Step A1 — Capture on site

Connect a phone/laptop to the Jetson hotspot and open `http://10.42.0.1:8000` (HTTP Basic auth from `.env`).

> **Sync the clock first — once per power-on.** This unit has no network card, so the Jetson cannot reach an NTP server and its system clock is wrong after every boot. Capture folders are named `exp_<YYYYMMDD_HHMMSS>` and the **Experiments** panel ("last capture" times) both read from this clock, so the names and listed times are meaningless until it is set. After each power-on, before capturing, push the current time from the connected phone/laptop over SSH:
>
> ```bash
> ssh iml@10.42.0.1 "sudo date -s @$(date -u +%s)"
> ```
>
> `date -u +%s` runs on the client and sends its UTC epoch; `date -s @…` sets the Jetson to it. The board has no battery-backed RTC, so the time is not retained — repeat after every power cycle.

Frontend controls:

| Field | Default | Notes |
|---|---|---|
| save_fps | 2 | frames written / sec |
| max_frames | 500 | hard stop |
| delay | 0 | countdown seconds before capture starts |
| fps | 30 | OAK-D hardware FPS |
| gyro_threshold | 5.0° | per-frame rotation that triggers an early save |
| uturn_threshold | 150.0° | net 5-s rotation that flags a U-turn in `imu.json` |

The status panel shows live frame count, queue depth, disk free, and the latest `rgb.jpg` thumbnail. Pause / Resume sends `SIGSTOP` / `SIGCONT`; Stop terminates and flushes the writer queue.

> Equivalent CLI on the Jetson (no UI):
> ```bash
> python3 script/jetson/capture_save2jetson.py \
>   --output /home/iml/oakd_capture --max_frames 500 --save_fps 2 \
>   --gyro_threshold 5.0 --uturn_threshold 150
> ```

**Each capture creates** `<OUTPUT_DIR>/exp_<YYYYMMDD_HHMMSS>/` with `config.txt` (input_source=oakd, depth_source=stereo), `stereo_intrinsics.json` (read from on-board calibration at the actual depth resolution), `session_log.csv`, and per-frame `rgb.jpg`, `mono_{left,right}.jpg`, `depth_stereo.npy`, `imu.json`.

**Check:** open the latest preview in the UI; the session summary printed at end shows max left↔depth (<1 ms) and left↔rgb (<10 ms) sync.

## Step A2 — Pull data off Jetson

Use **FileZilla** (SFTP) to copy `/home/iml/oakd_capture/exp_<TS>/` from the Jetson to `data/experiments/exp_<TS>/` on the workstation:

- Host: `sftp://10.42.0.1` (hotspot mode) — Username / Password as set in `.env`
- Remote: `/home/iml/oakd_capture/exp_<TS>/`
- Local: `data/experiments/exp_<TS>/`

CLI alternative if FileZilla isn't available:

```bash
rsync -avh --progress \
  iml@10.42.0.1:/home/iml/oakd_capture/exp_<TS>/ \
  data/experiments/exp_<TS>/
```

Then fill in `scene_type` / `lighting` (and `duct_diameter_mm` if known) in `config.txt`.

## Step A3 — Segment the capture

OAK-D captures are typically a single long sweep; split into MASt3R-friendly segments without re-extracting frames (the script hardlinks frame dirs into the session layout).

```bash
conda activate mast3r

# 3a. Generate the contact sheet to choose cut points
python script/segment_oakd.py \
  --exp_dir data/experiments/exp_<TS> \
  --preview_only
```

Frames flagged by the IMU show colored borders on `_preview.jpg`:
- **red** = `uturn_event` (≥150° net in 5 s)
- **yellow** = `turn_event` (≥45° accumulated since last turn)

Pick cut points at calm frames near (but not at) turns, then:

```bash
# 3b. Manual cuts
python script/segment_oakd.py \
  --exp_dir data/experiments/exp_<TS> \
  --cuts "0,68,135,203" \
  --overlap_frames 5

# 3b'. Or fully automatic (every N frames, IMU-snapped to a calm frame)
python script/segment_oakd.py \
  --exp_dir data/experiments/exp_<TS> \
  --segment_frames 70 \
  --overlap_frames 5
```

**Output:** `data/sessions/session_<timestamp>/seg_NNN/exp_<TS>/` with hardlinked frames + `segments.json` manifest. Frames are not re-extracted — the OAK-D capture already saved them at `save_fps`, so there is no separate frame-extraction step.

→ continue with **Track C** below.

---

# Track B — Video Source (Preliminary)

> This track is the project's preliminary, video-only path. It has no stereo depth and no IMU, so it cannot use gravity alignment, the metric scale step, fused depth, or seam stitching. Use it only for footage from an ordinary camera; for new captures prefer Track A (OAK-D).

## Step B0 — Video Segmentation

Watch the video, mark cut points in `mm:ss` format.

**Guidelines:**
- Each segment: 20–30 seconds
- Overlap between adjacent segments: 5–10 seconds (recommend 8s)
- Place cut points at locations with visible features (bends, joints, brackets)
- Keep turns in the middle of a segment, not at edges
- Each segment should produce ~40–60 frames after adaptive extraction

```bash
conda activate mast3r

python script/video_feed/segment_video.py \
  --video ~/videos/pipe_2min.mp4 \
  --segments "0:00-0:35, 0:27-1:05, 0:57-1:40, 1:32-2:00" \
  --note "Building A, 4-inch duct"
```

**Output:** `data/sessions/session_<timestamp>/` with trimmed videos and exp directories.

**Check:** Open each trimmed video to confirm cut points are correct.

## Step B1 — Frame Extraction (per segment)

```bash
python script/video_feed/extract_frames_from_video.py \
  --exp_dir <EXP> \
  --adaptive
```

**Check:** Open `<EXP>/frames/_preview.jpg` contact sheet. Verify frames cover the full segment without large gaps.

If pose check (Step C2) later flags jumps, re-run with `--force_frames <comma-separated indices>` based on `suggest_reextract.py` output.

→ continue with **Track C** below.

---

# Track C — Per-Segment Processing

For each `<EXP>` (e.g. `data/sessions/session_xxx/seg_000/exp_023`).
**Start with the first segment to validate, then batch the rest.**

## Step C1 — Pose Estimation (MASt3R)

```bash
conda activate mast3r
python script/extract_poses_mast3r.py --exp_dir <EXP>
```

## Step C2 — Pose Quality Check

```bash
python script/diagnostics/evaluate_quality.py --exp_dir <EXP>
```

**Check:** Open `<EXP>/eval/pose_trajectory.png`.

| Result | Action |
|---|---|
| All steps below 0.5 m red line | Proceed to next step |
| Large jumps above 0.5 m | Run `suggest_reextract.py` |
| Small oscillations, no big jumps | Run `suggest_reextract.py --max_step 0.2 --max_rot 15` |

```bash
python script/video_feed/suggest_reextract.py --exp_dir <EXP>
```

Then **Track B** re-runs `extract_frames_from_video.py --force_frames …`. **Track A** instead re-cuts in `segment_oakd.py` (frames already exist) or accepts the result if turns are unavoidable.

## Step C3 — Gravity Alignment (OAK-D only)

Required for metric, multiway-stitch-friendly output. Skipped on Track B (no IMU).

```bash
python script/align_gravity.py \
  --exp_dir <EXP> \
  --board_config script/jetson/OAK-D-LITE.json \
  --imu_sensor BMI
```

Detects static frames (per-frame gyro Δ < `--motion_threshold_deg`, default 1°), averages accel across them, rotates world so Z = up. Writes `poses_aligned.npy`, `sparse_pointcloud_aligned.ply`, `gravity_alignment.json`.

**Check:** the printed `Gravity after alignment` should be ≈ `[0, 0, -9.81]`. Need ≥3 static frames; if not, relax `--motion_threshold_deg` or include a brief static opener at capture time.

## Step C4 — Depth Estimation

### Track A (OAK-D) — pick one
| Mode | config.txt `depth_source` | Notes |
|---|---|---|
| Stereo only | `stereo` | Fastest. Metric. Has holes on textureless walls. |
| DA3 only | `da3` | Dense but unitless; relies on sparse-cloud scale alignment in C5. |
| Fused (recommended) | `fused` | Stereo where valid + DA3 elsewhere, scale-aligned per frame. |

For **fused**, run DA3 first then the fusion script:

```bash
conda activate da3
KMP_DUPLICATE_LIB_OK=TRUE python script/generate_depth_da3.py --exp_dir <EXP>

conda activate mast3r
python script/fuse_stereo_da3.py --exp_dir <EXP> \
  --min_depth 0.3 --max_depth 4.0
```

Per-frame fit `DA3 → stereo` is `affine` (lstsq on the central 5–95 percentile band, keep noises point away) or median-ratio fallback. Output `depth_fused.npy` + `fusion_report.json`. Update `config.txt`: `depth_source : fused`.

**Check:** in `fusion_report.json`, scale `a` should be roughly stable across frames; residual median should be small (< ~0.1 m). Fill % shows how much of the image DA3 contributed beyond stereo.

### Track B (video) — DA3 only
```bash
conda activate da3
KMP_DUPLICATE_LIB_OK=TRUE python script/generate_depth_da3.py --exp_dir <EXP>
```
Set `depth_source : da3` in `config.txt`.

## Step C5 — Back-Projection

```bash
conda activate mast3r

# Track A (OAK-D — use gravity-aligned poses)
python script/back_projection.py --exp_dir <EXP> --no_viewer --use_aligned

# Track B (video)
python script/back_projection.py --exp_dir <EXP> --no_viewer
```

Intrinsics are auto-selected from `depth_source`:
- `da3` → MASt3R intrinsics scaled to depth resolution
- `stereo` / `fused` → `stereo_intrinsics.json` (OAK-D factory calibration)

For `stereo`/`fused`, the script also estimates `mast3r→metric` from the sparse cloud and writes `poses_metric.npy` (used by `stitch_multiway` for shared-scale, gravity-aligned merging).

**Optional flags:**
- `--per_frame` → per-frame slices for inspection
- `--skip_frames 30,31,32` → drop bad frames
- `--tsdf --tsdf_voxel 0.03 --tsdf_trunc 0.15` → also write `dense_mesh.ply` + `dense_pointcloud_tsdf.ply` (TSDF averages out small pose drift; useful when you see ghost shells)
- `--max_depth 4.0` → cap stereo depth (default 6.0 m)

**Check:** open `<EXP>/final_output/dense_pointcloud.ply`.

| Result | Action |
|---|---|
| Pipe shape looks correct | Proceed to Step C6 if no bulges, else Step 1f below |
| Visible bulge / protrusion | Slice inspection (next) |

### Slice inspection & frame skipping (if needed)

```bash
python script/back_projection.py --exp_dir <EXP> --no_viewer --per_frame
# Inspect <EXP>/final_output/slices/frame_NNNNNN.ply individually.

python script/back_projection.py --exp_dir <EXP> --no_viewer \
  --skip_frames 30,31,32,33,34,35,37
```

---

# Step D — Stitch Segments

Two stitchers, by setting. **Seam stitch** is the method for ducts: gravity-aligned and metric per-segment poses fix pitch, roll, and scale, leaving only a yaw rotation plus a translation between adjacent segments, which the boundary cameras pin directly with no reliance on the textureless walls. **Multiway** is the method for ordinary, well-textured scenes, and also absorbs loops, U-turns, and revisits via a feature-matched pose graph. (`stitch_pointclouds_video.py` from the preliminary video path remains as a legacy sequential stitcher, D3.)

## D1 — Seam stitch (`stitch_seam.py`, `seam_markers.py`) — ducts

Snaps segment B's **entrance** camera onto segment A's **exit** camera (yaw about Z + translation; no pitch, roll, or scale). A and B must be adjacent (B's first frame follows A's last) and both gravity-aligned + metric.

```bash
conda activate mast3r

python script/stitch_seam.py \
  --a data/sessions/session_<TS>/seg_000/exp_<TS> \
  --b data/sessions/session_<TS>/seg_001/exp_<TS>
```

**Outputs:** `merged_seam.ply` (segment A tinted blue + B tinted orange + seam markers) and `merged_seam_T_BtoA.npy` (the 4×4 transform applied to B). This is a starting point; nudge B in CloudCompare if the seam needs it.

Optional manual workflow — bake alignment markers into a single segment:

```bash
python script/seam_markers.py --exp_dir <seg>/exp_* --width 0.8 --height 0.3
```

adds a GREEN entrance plane and RED exit plane (duct cross-sections at the boundary cameras). Load two segments together and snap A's RED exit plane onto B's GREEN entrance plane; since Z is up, only yaw and translation need adjusting.

## D2 — Multiway (`stitch_multiway.py`) — ordinary scenes, loops / U-turns

Tries all N×N pairs, builds a pose graph (FPFH+RANSAC → ICP, with pose-based init for adjacent pairs), runs Levenberg–Marquardt global optimization. Handles loops, U-turns, revisits.

```bash
python script/stitch_multiway.py \
  --session_dir data/sessions/session_<timestamp> \
  --reg_voxel 0.15 --voxel_size 0.01 \
  --fitness_threshold 0.15 \
  --overlap_frames 10 \
  --head_warmup_skip 0
```

Adjacent pairs use `poses_metric.npy` (preferred) → `poses_aligned.npy` → `poses.npy` for initialization, paired by physical frame index from `final_output/projected_frames.json`. Loop-closure edges are flagged `uncertain=True` so the optimizer down-weights them. Per-segment scale is computed from a BFS over Umeyama scale estimates from seg_0.

**Outputs:** `merged_multiway.ply`, `multiway_poses.npy`, `multiway_edges.json`.

**Check:** view `merged_pointcloud.ply` / `merged_multiway.ply` in MeshLab / ccViewer.

| Result | Action |
|---|---|
| Segments aligned correctly | Done |
| Misaligned | Increase overlap; lower `--fitness_threshold`; verify `align_gravity` succeeded on every segment; for ≥3 segments restore yaw-only projection in `compute_pose_based_init` |

## D3 — Sequential (`stitch_pointclouds_video.py`) — legacy (video path)

From the preliminary video path: one-way sweeps where adjacent segments overlap on the tail/head only. Superseded by seam stitch for ducts and multiway for general scenes.

```bash
conda activate mast3r

python script/video_feed/stitch_pointclouds_video.py \
  --session_dir data/sessions/session_<timestamp> \
  --voxel_size 0.05
```

---

## Quick Reference Table

| Step | Script | Env | Track | Key Output |
|------|--------|-----|---|------------|
| A0 | `jetson/oakd-capture-api.service` | system | A | API on :8000 |
| A1 | `jetson/main.py` (UI) / `jetson/capture_save2jetson.py` | system | A | `exp_<TS>/frames/...` |
| A3 | `segment_oakd.py --preview_only` / `--cuts` | mast3r | A | session dir w/ hardlinked frames |
| B0 | `segment_video.py` | mast3r | B | session dir + trimmed videos |
| B1 | `extract_frames_from_video.py --adaptive` | mast3r | B | `frames/` + `frame_map.json` |
| C1 | `extract_poses_mast3r.py` | mast3r | A+B | `poses.npy`, `focals.npy` |
| C2 | `evaluate_quality.py` | mast3r | A+B | `pose_trajectory.png` |
| C2+ | `suggest_reextract.py` | mast3r | A+B | `--force_frames` command |
| C3 | `align_gravity.py` | mast3r | A | `poses_aligned.npy`, `gravity_alignment.json` |
| C4 | `generate_depth_da3.py` | da3 | A+B | `depth_da3.npy`, `conf_da3.npy` |
| C4f | `fuse_stereo_da3.py` | mast3r | A (fused) | `depth_fused.npy`, `fusion_report.json` |
| C5 | `back_projection.py` (`--use_aligned` for A) | mast3r | A+B | `dense_pointcloud.ply`, `poses_metric.npy` |
| C5* | `back_projection.py --per_frame` / `--tsdf` | mast3r | A+B | `slices/`, `dense_mesh.ply` |
| D1 | `stitch_seam.py` / `seam_markers.py` | mast3r | A (duct) | `merged_seam.ply` |
| D2 | `stitch_multiway.py` | mast3r | A+B | `merged_multiway.ply` |
| D3 | `stitch_pointclouds_video.py` | mast3r | B (legacy) | `merged_pointcloud.ply` |

---

## Common Issues

| Issue | Cause | Fix |
|---|---|---|
| Point cloud has bulge / protrusion | Pose oscillation or camera lingering on debris | Slice inspection → `--skip_frames` |
| ICP stitch misaligned | Low-feature overlap region (plain pipe wall) | Re-cut so overlap covers a bend / joint |
| ICP/RANSAC very slow | Overlap point clouds too large | Increase `--voxel_size` / `--reg_voxel` |
| Pose jumps in evaluate_quality | Insufficient frames at turns | `suggest_reextract.py` → re-run mast3r |
| DA3 OpenMP conflict (macOS) | conda/macOS issue | Prefix with `KMP_DUPLICATE_LIB_OK=TRUE` |
| MASt3R OOM | Too many frames | Keep segments under 60 frames |
| Capture writer queue full | microSD too slow | Lower `--save_fps` or move to NVMe |
| Gravity alignment fails (`<3 static frames`) | No still moments in capture | Hold camera still 2–3 s at start; relax `--motion_threshold_deg` |
| Fused depth has visible scale jumps frame-to-frame | Stereo overlap too small for affine fit | Lower `--nbhd_thr` / increase `--max_depth` so more pixels qualify |
| Multiway stitch Z-drift across ≥3 segments | Per-segment gravity residual compounding | Re-enable yaw-only projection in `compute_pose_based_init` (currently disabled — see comment around L215) |

