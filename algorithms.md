# HVAC Mapping — Math & Algorithms Reference

A by-step inventory of every non-trivial math operation, algorithm name, and heuristic in `script/` (plus a one-paragraph summary of the two pretrained models we delegate to). Use it as a map when debugging or when a reviewer asks "why this number?".

Notation: `K` = 3×3 intrinsics, `T_c2w` = 4×4 camera→world pose, `R, t` = its rotation/translation block, `[u, v]` = pixel, `Z` = depth at that pixel.

---

## Track B0–B1 — OAK-D capture ([jetson/capture_save2jetson.py](script/jetson/capture_save2jetson.py))

### Hardware-synced multi-stream pipeline (DepthAI)
- `dai.node.StereoDepth` with **DENSITY** preset, `LeftRightCheck=True`, `Subpixel=True`, post-filters off.
- All four streams (RGB / left / right / depth) routed through `dai.node.Sync` with **±10 ms** sync window, `setSyncAttempts(-1)` (block until aligned).
- IMU node: ACCELEROMETER_RAW @ 480 Hz, GYROSCOPE_RAW @ 400 Hz, batch threshold 1.

### IMU integration (rotation accumulator)
For every consecutive gyro sample with `0 < dt < 0.1 s`:

```
dθ_axis = degrees(ω_axis · dt)        # axis ∈ {x, y, z}
gyro_accum_deg += dθ
turn_accum_deg += dθ
uturn_window  ⟵ append (t, dθ);   pop entries older than UTURN_WINDOW_S = 5s
```

### Save trigger (adaptive frame rate)
A frame is saved iff **either**
- `now − last_saved ≥ 1 / save_fps` (time gap), **or**
- `max(|gyro_accum|) ≥ gyro_threshold` (motion gap, default 5°)

After save, `gyro_accum` resets. This biases samples toward turns, where pose drift is highest.

### Turn / U-turn flags (written into `imu.json`)
- `turn_event` if `max(|turn_accum|) ≥ 45°` (constant) → resets `turn_accum`.
- `uturn_event` if `max(|sum(uturn_window)|) ≥ uturn_threshold` (default 150°) — sliding 5-s window catches *fast* U-turns while ignoring slow accumulation across multiple L-turns.

### Stereo intrinsics dump
Reads `getCameraIntrinsics(CAM_B, depth_w, depth_h)` from on-board calibration at the *actual* depth-frame resolution (so `stereo_intrinsics.json` always matches `depth_stereo.npy`).

---

## Track B3 — OAK-D segmentation ([segment_oakd.py](script/jetson/../segment_oakd.py))

### IMU calmness score
```
score(frame) = max(|gyro_integrated_deg|);   ∞ if turn/uturn flagged
```
### Cut-point refinement
For every requested target frame `t`, search ±6 frames and pick `argmin(score)`. This snaps cuts onto IMU-calm moments (so MASt3R sees a smooth velocity at segment boundaries).

### Auto-cuts
Greedy: start at 0, repeatedly add `find_cut_point(target = pos + segment_frames)` until end of capture.

### File hardlinking
`os.link(src_file, dest)` per file (not per dir) — zero disk overhead, rsync-safe.

---

## Track A0 — Video segmentation ([segment_video.py](script/video_feed/segment_video.py))

- Parses `"mm:ss-mm:ss"` strings → `(start, end)` seconds.
- Validates pairwise overlap `≥ min_overlap` (default 5 s).
- FFmpeg re-encode trim: `-ss <start> -i video -t <dur> -c:v libx264 -preset fast -crf 18` (frame-accurate).

---

## Track A1 — Adaptive frame extraction ([extract_frames_from_video.py](script/video_feed/extract_frames_from_video.py))

### Sharpness score
**Laplacian variance**: `score = var(cv2.Laplacian(gray, CV_64F))`. Used to drop motion-blurred frames; project default threshold 1.0.

### Adaptive V1 — greedy ORB walk
- **Detector**: ORB, 1000 features. **Matcher**: BFMatcher(`NORM_HAMMING`, `crossCheck=True`).
- Candidate pool sampled at 8 fps from the source video.
- Always keep frame 0; emit a new frame when **either**
  - `n_matches < min_matches` (default 80) — feature overlap too low, or
  - `time_gap ≥ max_gap = max(2.0, duration / max_frames × 3)`.
- Skip frames with blur `< 0.3 × threshold` unless gap constraint forces.

### Adaptive V2 — two-pass budget allocation
1. **Classify**: ~1-s windows; window is "turn" if `mean(matches) < 1.5 × min_matches`, else "straight". Merge same-type neighbors.
2. **Allocate** budget proportionally:
   ```
   weight(seg) = n_candidates · (1 / max(avg_matches, 1))
   ```
   each segment ≥ 2 frames, total = `max_frames`.
3. Within a segment: ORB-greedy walk (relaxed blur filter for turns).

### Forced-frame mode (Step C2 reintroduction)
Merges a list `--force_frames idx,idx,…` into existing `frame_map.json`, dedupes by `orig_idx`, re-numbers contiguously.

---

## Track C1 — MASt3R pose estimation ([extract_poses_mast3r.py](script/extract_poses_mast3r.py))

### Wrapper math
1. **Image pairing**: scenegraph string (default `"swin-8"`) → list of `(i, j)` index pairs.
   - For OAK-D captures with `uturn_event` in `imu.json`, the wrapper additionally injects cross-pairs within ±4 frames of the event so MASt3R sees both directions of the turn.
   - Optional explicit head↔tail loop pairs for closed-loop walks.
2. **Inference**: forward through `AsymmetricMASt3R` (ViT-Large encoder + asymmetric decoders).
3. **Sparse global alignment** (`mast3r.cloud_opt.sparse_ga.sparse_global_alignment`): two-stage **Levenberg–Marquardt** — coarse @ `lr1`/`niter1`, refine @ `lr2`/`niter2` (defaults 0.07/300, 0.01/300), with `optim_level ∈ {coarse, refine, refine+depth}`.

### Outputs (under `mast3r_output/`)
- `poses.npy` `[N,4,4]` (c2w, SE(3))
- `focals.npy` `[N]`, `principal_points.npy` `[N,2]`
- `mast3r_img_shape.npy` (H, W of the resized image used at inference — needed to scale K back later)
- `sparse_pointcloud.ply` (confidence-filtered 3-D points + colors)

---

## Track C2 — Pose quality ([evaluate_quality.py](script/diagnostics/evaluate_quality.py))

### Per-step metrics
```
step_m  = ‖t_{i+1} − t_i‖₂
R_rel   = R_{i+1}ᵀ · R_i
step_°  = arccos((tr(R_rel) − 1) / 2)             # rotation angle from trace
```
Fail bands: `MAX_STEP_M = 0.5`, `MAX_ROT_DEG = 45`.

### Sparse-vs-depth scale check
For each frame:
1. Project sparse cloud points into the depth image via `geometry_utils.project_sparse_to_depth(K_scaled, T_w2c)`.
2. Per-pixel keep only the **nearest** sparse hit (sort by `Z_cam`, dedupe).
3. Filter to the **2–98 percentile** depth band (kills outliers).
4. **Least-squares scale + shift**: solve `[s, t] = lstsq([d_ok, 1], z_sparse_ok)`.
5. Pearson `r` between `z_sparse` and `s·d + t`; pass if `r ≥ 0.7`.

### Verdict
GOOD (0 fails) / WARN (1–2) / FAIL (≥3) over `pose_check_result` and `depth_scale_result`.

---

## Track C2+ — Re-extraction suggestion ([suggest_reextract.py](script/video_feed/suggest_reextract.py))

For each consecutive pair flagged by the same step/rot formulas above, finds the gap between their original video indices (`gap = orig_j − orig_i`) and emits up to `insert_n` evenly spaced indices:
```
positions = [orig_i + step · (k+1) for k in range(min(insert_n, gap−1))]
```
Filters duplicates and writes a ready-to-run `extract_frames_from_video.py --force_frames …` command.

---

## Track C3 — Gravity alignment ([align_gravity.py](script/align_gravity.py))

### Static-frame detector
For consecutive frames with parsed `gyro_integrated_deg`:
```
Δaccum = max(|accum_i − accum_{i−1}|);   static if Δaccum < motion_threshold_deg (default 1°)
```
(uses **delta** because `gyro_integrated_deg` is cumulative since capture start, so absolute values grow unbounded.)

### Gravity in world frame
For every static frame `i`:
```
g_world_i = R_c2w_i · R_imu_to_cam · a_imu_i
```
- `R_imu_to_cam` from board JSON (`OAK-D-LITE.json → imuExtrinsics.sensors.BMI`), parsed via XYZ Euler RPY → 3×3.
- Aggregate: `g_world = median_axis(samples)`; sanity-check `‖g_world‖ ≈ 9.81` (warns if off by > 1.5).

### World rotation (Rodrigues)
Smallest rotation taking unit accel direction `â` to target up `(0,0,1)`:
```
v = â × b̂,   s = ‖v‖,   c = â · b̂
K = skew(v / s)                    # skew-symmetric cross-product matrix
R_align = I + K + K²·(1−c)/s²      # Rodrigues' rotation formula
```
Antipodal case (`s ≈ 0, c < 0`): explicit 180° flip about an orthogonal axis.

### Apply to all outputs
- `poses_aligned[i] = T_align · poses[i]` (4×4 left-multiply with translation = 0)
- `sparse_pointcloud_aligned = (R_align · pts.T).T`
- `gravity_alignment.json` records `R_align`, `g_world` before/after, and the static-frame indices.

---

## Track C4 — DA3 depth ([generate_depth_da3.py](script/generate_depth_da3.py))

### Wrapper math
- Loads `DepthAnything3` (one of `DA3-SMALL/BASE/LARGE` checkpoints).
- **Intrinsics priority**: OAK-D `stereo_intrinsics.json` → MASt3R focals/principal_points scaled from `mast3r_img_shape` to RGB resolution → let DA3 estimate (`--no_poses`).
- **Extrinsics**: invert MASt3R c2w → w2c batched tensor.
- Single forward pass over all frames (best cross-view consistency) or chunks of `--batch_size`.
- Resizes depth & confidence back to original RGB resolution with `cv2.INTER_LINEAR`.

---

## Track C4f — Stereo + DA3 fusion ([fuse_stereo_da3.py](script/fuse_stereo_da3.py))

### Stereo validity mask
```
valid = (depth ∈ [min_d, max_d]) & finite(depth)
ratio = uniform_filter(valid.float, size = nbhd_window)   # box filter, default 5
valid &= ratio > nbhd_thr                                  # default 0.7 → ≥70% of neighborhood valid
```

### Robust affine fit DA3 → stereo
Per frame, on overlap pixels `(da3_m, stereo_m)`:
1. Trim `stereo_m` to **5–95 percentile** band → `(xk, yk)`.
2. Least-squares: `A = [xk, 1]`,  `[a, b] = lstsq(A, yk)`.
3. **Fallback** if `a ≤ 0` or < 50 inliers: median ratio `a = median(stereo / da3)`, `b = 0`.

### Composition
```
da3_aligned       = a · da3_m + b
fused             = stereo_m  where stereo_valid
                    a·da3 + b where ¬stereo_valid ∧ da3_valid
                    0          elsewhere
```
Per-frame stats (`scale_a`, `shift_b`, residual median, fill %) saved to `fusion_report.json`.

---

## Track C5 — Back-projection ([back_projection.py](script/back_projection.py))

### Intrinsics selection
| `depth_source` | Intrinsics |
|---|---|
| `da3` | MASt3R focals/principal_points, **scaled** from `mast3r_img_shape` to depth resolution |
| `stereo` / `fused` | `stereo_intrinsics.json` (OAK-D factory) |

### Mast3r → metric scale (stereo / fused)
1. Project `sparse_pointcloud[_aligned].ply` into each depth frame (same `project_sparse_to_depth` as evaluate_quality, but using the *depth-resolution* `K`).
2. Per pixel, keep nearest sparse hit. Filter `0.2 < z < max_depth`, finite.
3. **Median ratio**: `s = median(z_sparse / depth_raw)` over inliers (or all valid pairs if < 10 inliers, fallback to `(d·z) / (d·d)`).
4. Apply: `poses_metric[:, :3, 3] = poses[:, :3, 3] / s`. Saved as `poses_metric.npy` (consumed by `stitch_multiway`).

### Per-frame depth pre-filtering
- **Range**: `0 < depth < max_depth` (default 6 m).
- **Neighborhood validity**: `valid &= uniform_filter(valid, 3) > 0.5` — drops isolated speckles.
- **Border erode**: 1-px erosion of bright-pixel mask kills stereo-rectification black borders.
- **Confidence (DA3 / fused)**: `conf > 0.3`.
- **Local-median outlier**: `|depth − medfilt(depth, 7)| > 0.3 m` → drop.
- **Optional median-blur hole-fill** (currently disabled in code; keeps original valid pixels untouched).

### Unprojection
For surviving pixels:
```
X = (u − cx) · Z / fx
Y = (v − cy) · Z / fy
P_world = (T_c2w · [X, Y, Z, 1]ᵀ)[:3]
```
Concatenated across frames, per-pixel RGB attached.

### Optional TSDF fusion (`--tsdf`)
- `o3d.pipelines.integration.ScalableTSDFVolume(voxel_length, sdf_trunc, color=RGB8)` — defaults 0.03 m / 0.15 m.
- Per frame: `volume.integrate(rgbd, K_o3d, inv(T_c2w))`. Invalid depth pixels zeroed (avoids carving).
- Outputs `dense_mesh.ply` (Marching Cubes) and `dense_pointcloud_tsdf.ply`.

### Final cloud cleanup
- Voxel downsample (default 2 cm).
- **Statistical Outlier Removal**: `nb_neighbors = 20`, `std_ratio = 3.0`.

---

## Track C — shared helpers ([geometry_utils.py](script/geometry_utils.py))

### `project_sparse_to_depth(pts_world, K, T_c2w, H, W)`
1. `T_w2c = inv(T_c2w)`; transform `pts_world` to camera frame.
2. Mask `Z_cam > 0` (in front of camera).
3. Pinhole projection: `u = fx·X/Z + cx`, `v = fy·Y/Z + cy`; mask in-bounds.
4. Returns `(u_int, v_int, Z_cam)` arrays.

### `scale_shift_align(z_sparse, depth_map, u, v)`
Implements the deduplication + percentile-band lstsq used by both `evaluate_quality.py` and `back_projection.py`.

---

## Step D1 — Sequential stitch ([stitch_pointclouds_video.py](script/video_feed/stitch_pointclouds_video.py))

### Pipeline per adjacent pair `(i, j)`
1. **Voxel downsample** both clouds (`reg_voxel`, default 0.05 m).
2. **Normals**: `KDTreeSearchParamHybrid(radius = 2·voxel, max_nn = 30)`.
3. **FPFH features**: `radius = 5·voxel, max_nn = 100`.
4. **RANSAC global registration** (`registration_ransac_based_on_feature_matching`, mutual filter, `with_scaling=False`):
   - `max_correspondence_distance = 2·voxel`
   - Checkers: `EdgeLength(0.9)`, `Distance(2·voxel)`
   - Criteria: 100 k iterations, 0.999 confidence
5. Optional **pose-based init** from MASt3R poses on the overlap window (centroid of `pose_i ∘ inv(pose_j)`, scale-aware).
6. **Point-to-Point ICP** refinement (resists axial sliding on cylindrical pipes), `max_corr = 8·voxel`, ≤200 iters.

### Two-stage scale recovery
1. **Stage 1 (bbox)**: ratio of source/target axis-aligned bounding-box diagonals; clamped to `[0.2, 5.0]`.
2. **Stage 2 (Umeyama-style refinement)**: NN correspondences after bbox prescale, median-distance inlier filter (`d < 3·median`), refit; clamped to `[0.5, 2.0]`.
3. `total_scale = bbox_scale × refine_scale`.

---

## Step D2 — Multiway stitch ([stitch_multiway.py](script/stitch_multiway.py))

### Umeyama alignment (closed-form Sim(3))
For matched point sets `src, tgt`:
```
H = (src_c.T @ tgt_c) / n
U, D, Vᵀ = svd(H)
S = diag(1, 1, sign(det(U)·det(Vᵀ)))      # reflection guard
R = Vᵀᵀ @ S @ Uᵀ
s = tr(diag(D) @ S) / var(src)
t = mean(tgt) − s · R · mean(src)
```

### Pose-based init (gravity-aligned segments)
For the `n` paired overlap frames between segments `i`, `j`:
```
T_K = poses_i[K] · inv(poses_j[K])             # per-frame estimate of T_j→i
R_avg = orthonormalize( Σ R_K )                # SO(3) chordal mean (SVD)
yaw   = atan2(R_avg[1,0], R_avg[0,0])          # only legitimate ambiguity for two
                                               # gravity-aligned worlds
R_yaw = rotZ(yaw)                              # currently disabled — see L215 comment
t_avg = median(t_i − R_yaw · t_j)              # median over frames, kills outliers
T_init = [R_yaw | t_avg]
```

### Yaw-only candidate generator (`axis_align_candidates`)
2-D PCA of XY-projected points → dominant horizontal direction per cloud. Two yaw candidates: `Δyaw` and `Δyaw + π` (corridor traversed in opposite direction is the only physical ambiguity once gravity is fixed).

### Pairwise registration loop (N×N pairs)
- Adjacent `(i, i+1)` use `pose_init`; non-adjacent ("loop closure") run PCA-yaw + FPFH+RANSAC + ICP.
- A pair is accepted iff `ICP fitness ≥ fitness_threshold` (default 0.15).

### Pose-graph global optimization (Open3D)
- One `PoseGraphNode` per segment, identity init.
- Edges: adjacent ⇒ `uncertain=False`; loop closures ⇒ `uncertain=True` (down-weighted).
- `global_optimization(LevenbergMarquardt, max_corr = 1.5·reg_voxel, prune = 0.25)`.

### Per-segment scale propagation
Pairwise scales `s(i,j)` form a graph; **BFS** from `seg_0` propagates `seg_scales[k] = ∏ s along path`. Each segment is scaled then transformed:
```
P_k_world = pose_graph.nodes[k].pose · scale(seg_scales[k]) · P_k
```

### Outputs
`merged_multiway.ply`, `multiway_poses.npy` (optimized SE(3) per segment), `multiway_edges.json` (which edges were accepted, which were loop closures).

---

## Pretrained models we delegate to

### MASt3R — *Grounding Image Matching in 3D with MASt3R* (Leroy, Cabon, Revaud — arXiv 2406.09756)
Asymmetric encoder–decoder (ViT-Large encoder, two decoders) predicts **per-pixel 3-D pointmaps** in a canonical reference frame plus a confidence map, for each image in a pair. A **dense matching head** turns reciprocal pointmap matches into pixel-level correspondences. The **sparse global aligner** (`cloud_opt.sparse_ga`) takes the per-pair pointmaps and jointly optimizes camera poses (SE(3)), focals, and per-image depth via two stages of Levenberg–Marquardt — coarse pose-only, then refine-with-depth. We use the LR-50 checkpoint and the `swin-N` scenegraph (sliding-window pairs of size N).

### Depth Anything 3 — *Depth Anything 3 (DA3)* (DepthAnything Team, 2025)
Plain DINO-style ViT backbone — *no* task-specific head architecture. The key idea is the **depth-ray representation**: each pixel emits `(depth, ray-angle)`, which lets the same network do monocular depth, multi-view depth, pose-conditioned depth, and pose estimation by changing only what is fed in / out. When camera poses (and optionally intrinsics) are supplied, DA3 fuses depth-rays across views internally, giving frame-to-frame consistent metric depth without any hand-designed multi-view module. Outputs: depth in metres + per-pixel confidence. We feed it MASt3R poses + OAK-D intrinsics (when available) to keep its scale anchored.
