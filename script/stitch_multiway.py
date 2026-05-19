#!/usr/bin/env python3
"""
stitch_multiway.py
------------------
Stitch multiple segment point clouds using Open3D multiway registration.

Unlike stitch_pointclouds.py (sequential chain), this script:
  - Does NOT assume forward-only motion or tail↔head overlap
  - Tries ALL pairs (N×N), so it handles turnarounds, loops, revisits
  - Builds a pose graph with loop closure constraints
  - Uses global optimization to distribute drift evenly

This makes it suitable for scenarios where the camera reverses direction
and re-observes previously seen pipe sections.

Algorithm:
  1. Load & downsample all segment point clouds
  2. For every pair (i, j), attempt FPFH + RANSAC coarse registration
  3. Pairs with fitness > threshold → refine with ICP → add edge to pose graph
  4. Global pose graph optimization (Levenberg-Marquardt)
  5. Transform all segments into unified frame, merge, save

Usage:
    python script/stitch_multiway.py --session_dir <path>
    python script/stitch_multiway.py --segments seg0/exp_xxx seg1/exp_xxx seg2/exp_xxx
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_segment_cloud(exp_dir: Path) -> o3d.geometry.PointCloud:
    """Load the dense point cloud from a segment's experiment directory."""
    ply_path = exp_dir / "final_output" / "dense_pointcloud.ply"
    if not ply_path.exists():
        print(f"[ERROR] Missing {ply_path}")
        print(f"        Run back_projection.py on this segment first.")
        sys.exit(1)
    pcd = o3d.io.read_point_cloud(str(ply_path))
    print(f"  Loaded {len(pcd.points):,} pts from {exp_dir.name}")
    return pcd


def preprocess(pcd: o3d.geometry.PointCloud, voxel_size: float):
    """Downsample → estimate normals → compute FPFH."""
    down = pcd.voxel_down_sample(voxel_size)
    down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))
    return down, fpfh


def umeyama_alignment(src_pts: np.ndarray, tgt_pts: np.ndarray):
    """
    Umeyama alignment: find scale, rotation, translation that minimise
        || tgt - (s * R @ src + t) ||^2

    Input: src_pts, tgt_pts — (N, 3) matched point pairs.
    Returns: scale (float), T (4,4 with scale baked into rotation block).
    """
    assert src_pts.shape == tgt_pts.shape and src_pts.shape[1] == 3
    n = src_pts.shape[0]

    mu_src = src_pts.mean(axis=0)
    mu_tgt = tgt_pts.mean(axis=0)
    src_c = src_pts - mu_src
    tgt_c = tgt_pts - mu_tgt

    var_src = np.sum(src_c ** 2) / n

    H = (src_c.T @ tgt_c) / n
    U, D, Vt = np.linalg.svd(H)
    S = np.eye(3)
    if np.linalg.det(U) * np.linalg.det(Vt) < 0:
        S[2, 2] = -1

    R = Vt.T @ S @ U.T
    scale = np.trace(np.diag(D) @ S) / max(var_src, 1e-12)
    t = mu_tgt - scale * (R @ mu_src)

    T = np.eye(4)
    T[:3, :3] = scale * R
    T[:3, 3] = t
    return scale, T


def estimate_scale_from_correspondences(source, target, init_transform,
                                         voxel_size):
    """
    After coarse rigid alignment, find NN correspondences and run Umeyama
    to recover the scale factor between source and target.

    Returns scale (float). Falls back to 1.0 on failure.
    """
    src_pts = np.asarray(source.points)
    tgt_pts = np.asarray(target.points)
    if len(src_pts) < 30 or len(tgt_pts) < 30:
        return 1.0

    # Apply coarse transform to source
    src_h = np.hstack([src_pts, np.ones((len(src_pts), 1))])
    src_aligned = (init_transform @ src_h.T)[:3].T

    # NN correspondences
    tgt_tree = o3d.geometry.KDTreeFlann(target)
    dists = []
    pairs_src = []  # indices into src_pts (original space)
    pairs_tgt = []  # indices into tgt_pts
    for k, pt in enumerate(src_aligned):
        [_, idx, d2] = tgt_tree.search_knn_vector_3d(pt, 1)
        dists.append(d2[0] ** 0.5)
        pairs_src.append(k)
        pairs_tgt.append(idx[0])

    dists = np.array(dists)
    median_d = np.median(dists)
    inlier_mask = dists < max(median_d * 3.0, voxel_size * 5.0)

    src_inlier = src_pts[np.array(pairs_src)[inlier_mask]]
    tgt_inlier = tgt_pts[np.array(pairs_tgt)[inlier_mask]]

    if len(src_inlier) < 30:
        return 1.0

    scale, _ = umeyama_alignment(src_inlier, tgt_inlier)

    # Sanity: scale should be in [0.3, 3.0]
    if scale < 0.3 or scale > 3.0:
        print(f"      [WARN] Umeyama scale {scale:.3f} extreme, using 1.0")
        return 1.0

    return scale


def _load_all_poses(exp_dir: Path):
    """Load the full poses_metric.npy (or best fallback) for a segment.

    Returns (N, 4, 4) c2w array, or None if no poses file is present. Same
    file-priority as `_load_poses_for_indices` but returns every frame's pose
    instead of a subset.
    """
    mast3r_dir = exp_dir / "mast3r_output"
    for fname in ("poses_metric.npy", "poses_aligned.npy", "poses.npy"):
        candidate = mast3r_dir / fname
        if candidate.exists():
            return np.load(str(candidate))
    return None


def _load_slice_cloud(slices_dir: Path, frame_indices) -> o3d.geometry.PointCloud:
    """Concatenate per-frame slice plys for the given frame indices.

    Missing slice files are silently skipped — back_projection.py writes
    them only when --per_frame was set, so absence is expected for older
    runs.
    """
    cloud = o3d.geometry.PointCloud()
    for idx in sorted(int(i) for i in frame_indices):
        p = slices_dir / f"frame_{idx:06d}.ply"
        if p.exists():
            cloud += o3d.io.read_point_cloud(str(p))
    return cloud


def local_overlap_icp_refine(source_exp_dir: Path, target_exp_dir: Path,
                              source_poses: np.ndarray, target_poses: np.ndarray,
                              T_init: np.ndarray,
                              voxel_size: float,
                              neighbor_radius: float = 1.0,
                              max_rot_change_deg: float = 15.0,
                              max_trans_change_m: float = 1.0):
    """Refine T_init by ICP on the geometric-overlap region only.

    T_init maps the source segment's coordinate frame INTO the target
    segment's frame. After applying T_init to every source-camera position,
    any source frame whose transformed camera is within `neighbor_radius`
    metres of a target frame's camera is taken as observing the same
    physical region; the per-frame slice clouds for those neighbour frames
    are concatenated on each side and ICP refines T_init.

    Returns (T_refined, stats_dict) on success, or (None, reason_str) on
    any failure (missing slices, too few neighbours, ICP didn't converge,
    refinement moved transform implausibly).
    """
    src_slices = source_exp_dir / "final_output" / "slices"
    tgt_slices = target_exp_dir / "final_output" / "slices"
    if not src_slices.exists() or not tgt_slices.exists():
        return None, "no per-frame slices (run back_projection.py --per_frame)"

    # Camera centres in each segment's own world frame.
    c_src = source_poses[:, :3, 3]                          # (N_src, 3)
    c_tgt = target_poses[:, :3, 3]                          # (N_tgt, 3)
    # Apply T_init to bring source-frame camera centres into the target
    # frame, then look for tgt cameras within neighbor_radius.
    c_src_in_tgt = (T_init[:3, :3] @ c_src.T).T + T_init[:3, 3]

    near_src: set = set()
    near_tgt: set = set()
    for i in range(len(c_tgt)):
        d = np.linalg.norm(c_src_in_tgt - c_tgt[i], axis=1)
        nb = np.where(d < neighbor_radius)[0]
        if nb.size > 0:
            near_tgt.add(i)
            near_src.update(int(x) for x in nb)

    if len(near_src) < 3 or len(near_tgt) < 3:
        return None, (f"too few neighbour frames "
                      f"(src={len(near_src)}, tgt={len(near_tgt)}); "
                      f"is pose-init reasonable?")

    cloud_src = _load_slice_cloud(src_slices, near_src)
    cloud_tgt = _load_slice_cloud(tgt_slices, near_tgt)

    if len(cloud_src.points) < 1000 or len(cloud_tgt.points) < 1000:
        return None, (f"slice clouds too sparse "
                      f"(src={len(cloud_src.points)}, tgt={len(cloud_tgt.points)})")

    # Downsample + normals for point-to-plane ICP.
    cloud_src = cloud_src.voxel_down_sample(voxel_size)
    cloud_tgt = cloud_tgt.voxel_down_sample(voxel_size)
    cloud_tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(
        radius=voxel_size * 2.0, max_nn=30))

    result = o3d.pipelines.registration.registration_icp(
        cloud_src, cloud_tgt,
        max_correspondence_distance=voxel_size * 3.0,
        init=T_init,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
    )

    if result.fitness < 0.30:
        return None, f"local-ICP fitness too low ({result.fitness:.3f})"

    T_refined = np.asarray(result.transformation)

    # Sanity: refinement should be small. A large jump usually means ICP
    # snapped to the wrong wall in a repetitive corridor; reject it.
    delta_T   = np.linalg.inv(T_init) @ T_refined
    cos_theta = (np.trace(delta_T[:3, :3]) - 1.0) / 2.0
    delta_R_deg = float(np.degrees(np.arccos(np.clip(cos_theta, -1.0, 1.0))))
    delta_t_m   = float(np.linalg.norm(delta_T[:3, 3]))

    if delta_R_deg > max_rot_change_deg:
        return None, (f"rotation jump too large "
                      f"({delta_R_deg:.1f}° > {max_rot_change_deg}°); "
                      f"ICP may have snapped to wrong wall")
    if delta_t_m > max_trans_change_m:
        return None, (f"translation jump too large "
                      f"({delta_t_m:.2f}m > {max_trans_change_m}m)")

    stats = {
        "fitness":         float(result.fitness),
        "rmse":            float(result.inlier_rmse),
        "n_neighbour_src": len(near_src),
        "n_neighbour_tgt": len(near_tgt),
        "n_pts_src":       len(cloud_src.points),
        "n_pts_tgt":       len(cloud_tgt.points),
        "delta_R_deg":     delta_R_deg,
        "delta_t_m":       delta_t_m,
    }
    return T_refined, stats


def _load_poses_for_indices(exp_dir: Path, indices: list):
    """Load camera poses for given frame indices. Returns array or None.

    Prefers `poses_metric.npy` (metric, gravity-aligned via back_projection)
    so adjacent segments share scale. Falls back to `poses_aligned.npy` then
    `poses.npy` for backward compatibility.
    """
    mast3r_dir = exp_dir / "mast3r_output"
    poses_file = None
    for fname in ("poses_metric.npy", "poses_aligned.npy", "poses.npy"):
        candidate = mast3r_dir / fname
        if candidate.exists():
            poses_file = candidate
            break
    if poses_file is None:
        return None
    poses = np.load(str(poses_file))
    valid = [idx for idx in indices if idx < len(poses)]
    if not valid:
        return None
    return np.array([poses[idx] for idx in valid])


def compute_pose_based_init(seg_i_dir: Path, seg_j_dir: Path,
                            tail_indices: list, head_indices: list):
    """
    Compute Sim(3) → SE(3) initial alignment via Umeyama on paired camera centers.

    `tail_indices[k]` and `head_indices[k]` must refer to the same physical
    frame (caller's responsibility — pair them from the segment overlap zone).
    Runs Umeyama on the camera-center pairs to jointly recover (scale, R, t):
        seg_i-world ≈ scale * R @ seg_j-world + t

    Returns (T_rigid, scale): pre-scale source (seg_j) cloud by `scale`, then
    T_rigid maps it into seg_i-world. Returns None on failure.
    """
    poses_i = _load_poses_for_indices(seg_i_dir, tail_indices)
    poses_j = _load_poses_for_indices(seg_j_dir, head_indices)

    if poses_i is None or poses_j is None:
        return None

    n = min(len(poses_i), len(poses_j))
    if n < 3:
        return None

    # Pose-composition averaging: each overlap frame K gives one independent
    # estimate of T_j_to_i via T_K = poses_i[K] @ inv(poses_j[K]). This uses
    # the camera's ORIENTATION at each frame, not just its position, so it's
    # well-conditioned even when overlap frames are spatially clustered (e.g.
    # cuts at IMU-calm static moments → 5 cameras within a few cm of each
    # other, which would make Kabsch-on-centers degenerate).
    T_per = np.array([
        poses_i[k] @ np.linalg.inv(poses_j[k])
        for k in range(n)
    ])

    # SO(3) chordal mean for R: average then orthonormalize.
    R_sum = T_per[:, :3, :3].sum(axis=0)
    U, _, Vt = np.linalg.svd(R_sum)
    R_avg = U @ Vt
    if np.linalg.det(R_avg) < 0:
        Vt[-1, :] *= -1
        R_avg = U @ Vt

    # Both segments are gravity-aligned (poses_metric.npy was built from
    # poses_aligned.npy in back_projection). The relative rotation between
    # gravity-aligned worlds can ONLY be a yaw (rotation around Z). Any
    # non-yaw component in R_avg is per-segment gravity-estimation residual,
    # not a real physical rotation, and amplifies into large Z offsets when
    # composed across multiple segments. Project to pure yaw.
    #
    # HISTORICAL NOTE: yaw-only projection was disabled on 2026-04-29 to
    # debug per-segment gravity error and someone forgot to restore it.
    # Symptom of running without yaw projection: each adjacent edge silently
    # carries ~3-6° of non-yaw tilt; the chain compounds it into meters of
    # Z drift and the (0,1) merge shows an L-shape instead of T-shape
    # because seg_j is twisted off the gravity plane. The diagnostic
    # non_yaw_discarded was also bogus when projection was off (R_residual
    # collapsed to identity because R_yaw == R_avg).
    yaw = float(np.arctan2(R_avg[1, 0], R_avg[0, 0]))
    cy, sy = np.cos(yaw), np.sin(yaw)
    R_yaw = np.array([[cy, -sy, 0.0],
                      [sy,  cy, 0.0],
                      [0.0, 0.0, 1.0]])

    # Diagnostic: how much non-yaw rotation we discarded
    R_residual = R_yaw.T @ R_avg
    non_yaw_deg = float(np.rad2deg(np.arccos(np.clip(
        (np.trace(R_residual) - 1) / 2, -1.0, 1.0))))

    # Recompute translation using R_yaw, not the raw per-frame R_K. The raw
    # T_per[K] translation = t_i[K] - R_K @ t_j[K]. If R_K has non-yaw drift,
    # R_K @ t_j[K] mangles the Z component, so simply averaging T_per[:,:3,3]
    # bakes the gravity-misalignment back into t_avg. Solving for t under the
    # constraint R = R_yaw decouples rotation noise from translation.
    t_i = np.array([poses_i[k][:3, 3] for k in range(n)])
    t_j = np.array([poses_j[k][:3, 3] for k in range(n)])
    t_residuals = t_i - (R_yaw @ t_j.T).T   # (n, 3)
    t_avg = np.median(t_residuals, axis=0)

    T_rigid = np.eye(4)
    T_rigid[:3, :3] = R_yaw
    T_rigid[:3, 3]  = t_avg

    # Consistency diagnostics across the n per-frame estimates.
    t_spread = float(np.linalg.norm(t_residuals.std(axis=0)))
    R_traces = np.array([np.trace(T_per[k, :3, :3] @ R_avg.T) for k in range(n)])
    R_spread_deg = float(np.rad2deg(np.arccos(
        np.clip((R_traces.mean() - 1) / 2, -1.0, 1.0))))

    # Diagnostic Umeyama scale on centers (still informative).
    diag_scale = 1.0
    if n >= 3:
        src_centers = np.array([poses_j[k][:3, 3] for k in range(n)])
        tgt_centers = np.array([poses_i[k][:3, 3] for k in range(n)])
        diag_scale, _ = umeyama_alignment(src_centers, tgt_centers)

    return T_rigid, 1.0, diag_scale, t_spread, R_spread_deg, non_yaw_deg


def compute_pca(pcd: o3d.geometry.PointCloud):
    """
    PCA on a point cloud.
    Returns (centroid (3,), eigenvectors (3,3) columns sorted by descending eigenvalue).
    Column 0 = pipe axis (longest direction), columns 1,2 = cross-section axes.
    """
    pts = np.asarray(pcd.points)
    centroid = pts.mean(axis=0)
    cov = np.cov(pts, rowvar=False)
    eigvals, eigvecs = np.linalg.eigh(cov)
    # eigh: ascending order → reverse to descending
    idx = eigvals.argsort()[::-1]
    return centroid, eigvecs[:, idx], eigvals[idx]


def axis_align_candidates(source_down, target_down, voxel_size: float):
    """
    Generate yaw-only alignment candidates for gravity-aligned hallway clouds.

    Both clouds are produced from gravity-aligned poses (back_projection writes
    poses_metric.npy from poses_aligned.npy), so the relative rotation between
    any pair MUST be a rotation around Z (yaw). Rotating around the corridor's
    horizontal principal axis would put the ceiling on the floor — physically
    forbidden. We therefore drop the 8-candidate {axis-flip × axis-rotation}
    scheme used for arbitrary-orientation pipe scenes and only emit yaw + yaw+180°
    (corridor traversed in opposite direction is the only legitimate ambiguity).

    Returns list of (label, T_init) candidates.
    """
    src_pts = np.asarray(source_down.points)
    tgt_pts = np.asarray(target_down.points)

    src_c = src_pts.mean(axis=0)
    tgt_c = tgt_pts.mean(axis=0)

    # 2D PCA in the XY plane: dominant eigenvector = horizontal corridor direction
    src_xy = src_pts[:, :2] - src_c[:2]
    tgt_xy = tgt_pts[:, :2] - tgt_c[:2]
    _, src_eigvecs2 = np.linalg.eigh(np.cov(src_xy, rowvar=False))
    _, tgt_eigvecs2 = np.linalg.eigh(np.cov(tgt_xy, rowvar=False))
    src_dir2 = src_eigvecs2[:, -1]   # 2D unit vector of largest XY variance
    tgt_dir2 = tgt_eigvecs2[:, -1]

    print(f"PCA(XY): src_dir=[{src_dir2[0]:+.2f},{src_dir2[1]:+.2f}] "
          f"tgt_dir=[{tgt_dir2[0]:+.2f},{tgt_dir2[1]:+.2f}]")

    yaw_align = float(np.arctan2(tgt_dir2[1], tgt_dir2[0]) -
                      np.arctan2(src_dir2[1], src_dir2[0]))

    candidates = []
    for flip_idx, extra_180 in enumerate([0.0, np.pi]):
        yaw = yaw_align + extra_180
        cy, sy = np.cos(yaw), np.sin(yaw)
        R_total = np.array([[cy, -sy, 0.0],
                            [sy,  cy, 0.0],
                            [0.0, 0.0, 1.0]])
        t = tgt_c - R_total @ src_c
        T = np.eye(4)
        T[:3, :3] = R_total
        T[:3, 3]  = t
        flip_tag = "flip" if flip_idx else "same"
        candidates.append((f"yaw_{flip_tag}", T))

    return candidates


def _axis_align_candidates_legacy(source_down, target_down, voxel_size: float):
    """[Legacy] PCA + 8-candidate axis/flip/rotation. Kept for reference."""
    src_c, src_axes, src_ev = compute_pca(source_down)
    tgt_c, tgt_axes, tgt_ev = compute_pca(target_down)
    src_axis = src_axes[:, 0]
    tgt_axis = tgt_axes[:, 0]
    candidates = []
    for flip_idx, src_ax in enumerate([src_axis, -src_axis]):
        v = np.cross(src_ax, tgt_axis)
        c = np.dot(src_ax, tgt_axis)
        if np.linalg.norm(v) < 1e-6:
            R_align = np.eye(3) if c > 0 else -np.eye(3) + 2 * np.outer(tgt_axis, tgt_axis)
        else:
            vx = np.array([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]])
            R_align = np.eye(3) + vx + (vx @ vx) / (1.0 + c)
        for rot_k in range(4):
            angle = rot_k * np.pi / 2
            # Rotation around tgt_axis by angle
            cos_a, sin_a = np.cos(angle), np.sin(angle)
            K = np.array([[0, -tgt_axis[2], tgt_axis[1]],
                          [tgt_axis[2], 0, -tgt_axis[0]],
                          [-tgt_axis[1], tgt_axis[0], 0]])
            R_around = np.eye(3) + sin_a * K + (1 - cos_a) * (K @ K)

            R_total = R_around @ R_align
            t = tgt_c - R_total @ src_c

            T = np.eye(4)
            T[:3, :3] = R_total
            T[:3, 3] = t

            flip_tag = "flip" if flip_idx else "same"
            label = f"pca_{flip_tag}_{rot_k*90}deg"
            candidates.append((label, T))

    return candidates


def pairwise_registration(source_down, target_down,
                          source_fpfh, target_fpfh,
                          source_full, target_full,
                          voxel_size: float,
                          fitness_threshold: float,
                          pose_init: np.ndarray | None = None,
                          source_exp_dir: Path | None = None,
                          target_exp_dir: Path | None = None,
                          source_poses_full: np.ndarray | None = None,
                          target_poses_full: np.ndarray | None = None,
                          local_icp_neighbor_radius: float = 1.0,
                          enable_local_icp: bool = True):
    """
    Multi-strategy registration for pipe-like geometry.

    When pose_init is provided (adjacent segments with MASt3R poses):
      - Bypass PCA/FPFH competition entirely.
      - Run ICP directly from pose_init with a generous correspondence
        distance (pipe overlap is a small fraction of the full cloud,
        so fitness on the full cloud will be low regardless of correctness).
      - Trust the camera trajectory over geometric voting.

    When pose_init is absent (non-adjacent or no pose data):
      1. PCA axis alignment (8 candidates)
      2. FPFH + RANSAC
      → pick best by ICP fitness.

    Returns (transformation, information_matrix, scale, success).
    """
    dist_fine = voxel_size * 1.5

    source_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    target_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))

    # ── Pose-based fast path (adjacent segments with overlap) ────────────────
    # pose_init from pose-composition averaging is well-conditioned even when
    # overlap cameras cluster, because it uses orientation per frame. We refine
    # with ICP at a tight correspondence distance and accept it only if the
    # move is small (true refinement, not relocation). Geometric competition
    # is unsafe for hallway scenes — FPFH/PCA can match wrong walls between
    # similar-looking corridors and ICP fitness is blind to physical correctness.
    if pose_init is not None:
        T_rigid, pose_scale, diag_scale, t_spread, R_spread_deg, non_yaw_deg = pose_init
        print(f"\n      pose_based: composition-mean of overlap frames + yaw projection")
        print(f"      pose_based: t_spread={t_spread:.3f}m  "
              f"R_spread={R_spread_deg:.2f}°  non_yaw_discarded={non_yaw_deg:.2f}°  "
              f"Umeyama_diag={diag_scale:.3f}")

        # Plan F: refine pose-init by ICP on the geometric-overlap region
        # only. ICP on full hallway clouds is unreliable (snaps to wrong
        # walls), but on the small region where both segments observed the
        # same physical space — discovered automatically by camera-position
        # proximity after applying T_rigid — ICP gives a yaw-accurate
        # refinement. Falls back silently to pose-init if per-frame slices
        # don't exist or the refinement looks implausible.
        best_T   = T_rigid
        label    = "pose_based"
        if (enable_local_icp
            and source_exp_dir is not None and target_exp_dir is not None
            and source_poses_full is not None and target_poses_full is not None):
            refined, refine_info = local_overlap_icp_refine(
                source_exp_dir, target_exp_dir,
                source_poses_full, target_poses_full,
                T_rigid, voxel_size,
                neighbor_radius=local_icp_neighbor_radius,
            )
            if refined is not None:
                best_T = refined
                label  = "pose_based+local_icp"
                print(f"      local-ICP refined: "
                      f"fitness={refine_info['fitness']:.3f}  "
                      f"dR={refine_info['delta_R_deg']:.2f}°  "
                      f"dt={refine_info['delta_t_m']*100:.1f}cm  "
                      f"neighbours=src:{refine_info['n_neighbour_src']}/"
                      f"tgt:{refine_info['n_neighbour_tgt']}")
            else:
                print(f"      local-ICP skipped: {refine_info}")
        elif enable_local_icp:
            print(f"      local-ICP unavailable: caller did not pass exp_dirs/poses")

        info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            source_down, target_down, dist_fine, best_T)
        print(f"      Winner: [{label}]  scale=1.000")
        return best_T, info, 1.0, True

    # ── Slow path: geometric competition (no pose data, e.g. loop closures) ──
    print(f"\n      ", end="")

    all_candidates = []

    # Strategy 1: PCA axis alignment (pipe-aware)
    pca_candidates = axis_align_candidates(source_down, target_down, voxel_size)
    all_candidates.extend(pca_candidates)

    # Strategy 2: FPFH + RANSAC (general, may fail on symmetric geometry)
    dist_coarse = voxel_size * 2.0
    ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh,
        mutual_filter=True,
        max_correspondence_distance=dist_coarse,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_coarse),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100_000, 0.999),
    )
    print(f"      RANSAC fitness={ransac.fitness:.3f}")
    if ransac.fitness >= 0.05:
        # Project RANSAC's R to yaw-only and re-solve t from cloud centroids
        # before ICP refinement. RANSAC on FPFH features can return any 6-DOF
        # transform; without this projection it competes by reintroducing the
        # very flips/tilts we just stripped from the PCA candidates.
        R_r = ransac.transformation[:3, :3]
        yaw_r = float(np.arctan2(R_r[1, 0], R_r[0, 0]))
        cyR, syR = np.cos(yaw_r), np.sin(yaw_r)
        R_yaw_r = np.array([[cyR, -syR, 0.0],
                            [syR,  cyR, 0.0],
                            [0.0,  0.0, 1.0]])
        src_c_full = np.asarray(source_down.points).mean(axis=0)
        tgt_c_full = np.asarray(target_down.points).mean(axis=0)
        T_fpfh = np.eye(4)
        T_fpfh[:3, :3] = R_yaw_r
        T_fpfh[:3, 3]  = tgt_c_full - R_yaw_r @ src_c_full
        all_candidates.append(("fpfh", T_fpfh))

    best_fitness = -1
    best_T = None
    best_label = None
    best_rmse_init = float("inf")
    top3 = []

    for label, T_init in all_candidates:
        icp = o3d.pipelines.registration.registration_icp(
            source_down, target_down,
            max_correspondence_distance=voxel_size * 3.0,
            init=T_init,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=80),
        )
        top3.append((icp.fitness, label, icp.inlier_rmse))
        if icp.fitness > best_fitness:
            best_fitness = icp.fitness
            best_T = icp.transformation
            best_label = label
            best_rmse_init = icp.inlier_rmse

    # Print top 3 for diagnostics
    top3.sort(key=lambda x: -x[0])
    print(f"      Top candidates:")
    for fit, lab, rmse in top3[:5]:
        marker = " ←" if lab == best_label else ""
        print(f"        {lab:25s}  fitness={fit:.3f}  RMSE={rmse:.4f}{marker}")

    if best_fitness < fitness_threshold:
        print(f"      Best fitness {best_fitness:.3f} < threshold {fitness_threshold}")
        return None, None, 1.0, False

    # All clouds are metric (poses_metric.npy in back_projection); skip scale
    # estimation and force scale=1.0. Umeyama on noisy NN correspondences only
    # adds variance.
    scale = 1.0

    # Yaw-only projection: every cloud is already gravity-aligned, so the
    # relative rotation between any pair must be a yaw (rotation around Z).
    # ICP on full hallway clouds happily lands on a 6-DOF minimum that tilts
    # one cloud relative to the other by a few degrees — geometrically
    # plausible per ICP residual but physically forbidden by gravity. Strip
    # the non-yaw component and re-solve t from cloud centroids.
    R_icp = best_T[:3, :3]
    t_icp = best_T[:3, 3]
    yaw_loop = float(np.arctan2(R_icp[1, 0], R_icp[0, 0]))
    cyL, syL = np.cos(yaw_loop), np.sin(yaw_loop)
    R_yaw_loop = np.array([[cyL, -syL, 0.0],
                           [syL,  cyL, 0.0],
                           [0.0,  0.0, 1.0]])
    R_residual_loop = R_yaw_loop.T @ R_icp
    non_yaw_loop_deg = float(np.rad2deg(np.arccos(np.clip(
        (np.trace(R_residual_loop) - 1) / 2, -1.0, 1.0))))
    if non_yaw_loop_deg > 10.0:
        print(f"      [Reject] Winner [{best_label}] discarded due to excessive non-yaw rotation ({non_yaw_loop_deg:.2f}°)")
        return None, None, 1.0, False

    src_centroid = np.asarray(source_down.points).mean(axis=0)
    tgt_centroid = np.asarray(target_down.points).mean(axis=0)
    t_yaw_loop = (tgt_centroid - R_yaw_loop @ src_centroid)
    # Preserve ICP's xy-plane translation (well-constrained by overlap),
    # only swap in the yaw-aligned z to remove the gravity violation.
    t_final = t_icp.copy()
    t_final[2] = t_yaw_loop[2]

    best_T = np.eye(4)
    best_T[:3, :3] = R_yaw_loop
    best_T[:3, 3]  = t_final

    print(f"      Winner: [{best_label}] fitness={best_fitness:.3f} scale={scale:.3f}  "
          f"non_yaw_discarded={non_yaw_loop_deg:.2f}°")

    # ─── Loop-ICP polish ─────────────────────────────────────────────────
    # RANSAC+yaw projection gives a coarse T (RMSE typically 0.15-0.20m at
    # reg_voxel=0.15). Without polish, info matrix is weak compared to
    # adjacent edges (RMSE ~0.02m) and Open3D's line-process auto-prunes
    # the loop edges in global_optimization regardless of
    # edge_prune_threshold value. Polish at a tighter distance brings RMSE
    # closer to adjacent-edge scale so the loop edges survive optimization.
    #
    # NOTE on fitness comparability: RANSAC's fitness was computed at
    # dist=voxel_size*3.0=0.45m (line 635), polish runs at dist_fine=0.225m
    # (half that). Fitness values are NOT directly comparable across
    # different correspondence distances. We use RMSE for the accept
    # decision instead (RMSE in metres, absolute, comparable).
    polish_dist = dist_fine                       # 0.225m at reg_voxel=0.15
    info_dist   = dist_fine * 0.5                 # 0.11m for tighter info
    polished = False
    try:
        polish_result = o3d.pipelines.registration.registration_icp(
            source_down, target_down,
            max_correspondence_distance=polish_dist,
            init=best_T,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        )
        T_polish = polish_result.transformation
        # Re-project to yaw-only (gravity-aligned constraint).
        R_p = T_polish[:3, :3]
        yaw_p = float(np.arctan2(R_p[1, 0], R_p[0, 0]))
        cy_p, sy_p = np.cos(yaw_p), np.sin(yaw_p)
        R_yaw_p = np.array([[cy_p, -sy_p, 0.0],
                            [sy_p,  cy_p, 0.0],
                            [0.0,   0.0,  1.0]])
        R_res_p = R_yaw_p.T @ R_p
        non_yaw_p = float(np.rad2deg(np.arccos(np.clip(
            (np.trace(R_res_p) - 1) / 2, -1.0, 1.0))))
        dt_polish = float(np.linalg.norm(T_polish[:3, 3] - best_T[:3, 3]))

        rmse_init   = best_rmse_init                  # from RANSAC stage
        rmse_polish = polish_result.inlier_rmse

        # Accept polish if (all of):
        #   • RMSE improved (polish actually lowered residual)
        #   • Final RMSE absolute is in a reasonable band (≤ polish_dist)
        #   • Gravity constraint still holds (yaw-only projection valid)
        #   • Translation jump small (didn't drift to wrong local minimum)
        accept = (
            rmse_polish < rmse_init and
            rmse_polish < polish_dist and
            non_yaw_p < 5.0 and
            dt_polish < 1.0
        )
        if accept:
            best_T = np.eye(4)
            best_T[:3, :3] = R_yaw_p
            best_T[:3, 3]  = T_polish[:3, 3]
            best_fitness = polish_result.fitness
            print(f"      loop-ICP polished: rmse {rmse_init:.4f} → {rmse_polish:.4f}  "
                  f"fitness={polish_result.fitness:.3f}  "
                  f"non_yaw={non_yaw_p:.2f}°  dt={dt_polish*100:.1f}cm")
            polished = True
        else:
            reasons = []
            if rmse_polish >= rmse_init:    reasons.append(f"rmse_up({rmse_polish:.3f}≥{rmse_init:.3f})")
            if rmse_polish >= polish_dist:  reasons.append(f"rmse_big({rmse_polish:.3f}≥{polish_dist:.3f})")
            if non_yaw_p >= 5.0:            reasons.append(f"non_yaw({non_yaw_p:.1f}°)")
            if dt_polish >= 1.0:            reasons.append(f"dt({dt_polish*100:.0f}cm)")
            print(f"      loop-ICP polish rejected ({','.join(reasons)}): "
                  f"rmse {rmse_init:.4f} → {rmse_polish:.4f}  "
                  f"non_yaw={non_yaw_p:.2f}°  dt={dt_polish*100:.1f}cm")
    except Exception as e:
        print(f"      loop-ICP polish failed: {e}")

    # Use tighter info distance after polish to lift the info matrix
    # closer to adjacent-edge scale. Falls back to dist_fine if not polished.
    info_distance = info_dist if polished else dist_fine
    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source_down, target_down, info_distance, best_T)

    return best_T, info, scale, True


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Multiway registration for segment point clouds")
    parser.add_argument("--session_dir", type=str, default=None)
    parser.add_argument("--segments", nargs="+", default=None,
                        help="Manually specify experiment dirs in order")
    parser.add_argument("--voxel_size", type=float, default=0.01,
                        help="Voxel size for final output downsample (default: 0.01)")
    parser.add_argument("--reg_voxel", type=float, default=0.15,
                        help="Voxel size for registration (coarser=faster, default: 0.15)")
    parser.add_argument("--fitness_threshold", type=float, default=0.15,
                        help="Min ICP fitness to accept a pair (default: 0.15)")
    parser.add_argument("--overlap_frames", type=int, default=10,
                        help="Frames from each segment used for pose-based init (default: 10)")
    parser.add_argument("--head_warmup_skip", type=int, default=0,
                        help="Skip the first N overlap frames of the head segment "
                             "(MASt3R startup is unreliable). Tail is shifted by the "
                             "same amount so pairs still refer to the same physical "
                             "frames. Requires (overlap - N) >= 3. Default: 0.")
    parser.add_argument("--no_local_icp", action="store_true",
                        help="Disable plan-F local-overlap ICP refinement on "
                             "adjacent pairs. Default is to refine when "
                             "per-frame slices exist (back_projection.py was "
                             "run with --per_frame).")
    parser.add_argument("--local_icp_radius", type=float, default=1.0,
                        help="Neighbour radius (m) for local-ICP region "
                             "discovery: source frames whose camera position "
                             "(after pose-init) is within this distance of a "
                             "target camera are taken as observing the same "
                             "physical region. Default 1.0 m.")
    parser.add_argument("--known_loops", type=str, default="",
                        help="Comma-separated list of known loop-closure pairs "
                             "to attempt, e.g. '0-3' for a single trajectory "
                             "that returns to origin, or '0-3,0-2' for two. "
                             "When set, ONLY adjacent pairs (i,i+1) plus these "
                             "explicit pairs are tried — all other speculative "
                             "non-adjacent pairs are skipped entirely. Use this "
                             "when you know the trajectory topology a priori "
                             "(closed loop, branching, etc.) to avoid RANSAC "
                             "false positives in repetitive geometry. Default: "
                             "empty (try all C(N,2) pairs, current behavior).")
    parser.add_argument("--no_viewer", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    # Parse --known_loops into a set of (i,j) tuples (i < j).
    known_loops = set()
    if args.known_loops.strip():
        for pair_str in args.known_loops.split(","):
            pair_str = pair_str.strip()
            if not pair_str:
                continue
            try:
                a, b = pair_str.split("-")
                i, j = int(a), int(b)
                if i == j:
                    print(f"[WARN] --known_loops: ignoring self-pair {pair_str}")
                    continue
                known_loops.add((min(i, j), max(i, j)))
            except (ValueError, IndexError):
                print(f"[ERROR] --known_loops: cannot parse '{pair_str}' "
                      f"(expected format like '0-3')")
                sys.exit(1)

    # ── Resolve segment list ──
    exp_dirs = []
    session_overlap = None  # legacy: single int (max overlap across all cuts)
    session_overlap_per_seg = None  # plan E: per-segment head overlap (list)

    if args.session_dir:
        session_dir = Path(args.session_dir)
        manifest_path = session_dir / "segments.json"
        if not manifest_path.exists():
            print(f"[ERROR] segments.json not found in {session_dir}")
            sys.exit(1)

        with open(manifest_path) as f:
            manifest = json.load(f)
        session_overlap         = manifest.get("overlap_frames")
        session_overlap_per_seg = manifest.get("overlap_per_segment")

        skipped = []
        for seg in manifest["segments"]:
            exp_dir = Path(seg["exp_dir"])
            if not exp_dir.exists():
                exp_dir = session_dir / seg["segment_dir"]
                exp_candidates = list(exp_dir.glob("exp_*"))
                if exp_candidates:
                    exp_dir = exp_candidates[0]

            ply_path = exp_dir / "final_output" / "dense_pointcloud.ply"
            if not ply_path.exists():
                skipped.append(seg.get("segment_dir", str(exp_dir)))
                continue
            exp_dirs.append(exp_dir)

        if skipped:
            print(f"[INFO] Skipped {len(skipped)} segments without point clouds: "
                  + ", ".join(skipped))

        output_path = args.output or str(session_dir / "merged_multiway.ply")
        print(f"Session: {session_dir}")

    elif args.segments:
        exp_dirs = [Path(s) for s in args.segments]
        output_path = args.output or "merged_multiway.ply"

        # Try to auto-detect a session manifest from the segment paths so that
        # --segments behaves consistently with --session_dir for overlap-frame
        # selection. Without this, pose_based init pairs the WRONG frames
        # (e.g. seg_j's frames 0-9 — MASt3R warmup — instead of frames 10-19
        # which are the actual overlap zone under Plan E's block_overlap_extra).
        # The auto-detect walks up two levels from each exp_dir:
        #   <session_dir>/seg_<NNN>/<exp_dir>
        # and looks for segments.json.
        candidate_sessions = set()
        for exp_dir in exp_dirs:
            possible = exp_dir.parent.parent
            if (possible / "segments.json").exists():
                candidate_sessions.add(possible)
        if len(candidate_sessions) == 1:
            auto_session = candidate_sessions.pop()
            with open(auto_session / "segments.json") as f:
                manifest = json.load(f)
            full_overlap_per_seg = manifest.get("overlap_per_segment")
            full_session_overlap = manifest.get("overlap_frames")

            # Map each passed exp_dir to its index in the manifest, so
            # overlap_per_segment[j_in_manifest] refers to the correct entry
            # even when user passes a subset (e.g. only seg_0 and seg_1).
            manifest_indices = []
            manifest_exp_dirs = []
            for seg in manifest["segments"]:
                me = Path(seg["exp_dir"])
                if not me.exists():
                    me = auto_session / seg["segment_dir"]
                    cands = list(me.glob("exp_*"))
                    if cands:
                        me = cands[0]
                manifest_exp_dirs.append(me.resolve())
            for ed in exp_dirs:
                try:
                    idx = manifest_exp_dirs.index(ed.resolve())
                except ValueError:
                    idx = -1
                manifest_indices.append(idx)

            if -1 in manifest_indices:
                # At least one segment isn't in the manifest — fall back to
                # plain --segments behavior (legacy default overlap)
                print(f"[WARN] --segments: some paths not in manifest at "
                      f"{auto_session}/segments.json — using default overlap "
                      f"(={args.overlap_frames}). Pair frames may be wrong.")
            else:
                # Resolve session_overlap_per_seg in the order of passed segments.
                # We need entry [j] in our local list to map to the manifest
                # entry that describes the overlap of segment manifest_indices[j]
                # with manifest_indices[j-1].
                #
                # Plan E stores overlap_per_segment[k] = overlap between
                # manifest segment k and segment k-1.
                if full_overlap_per_seg is not None:
                    session_overlap_per_seg = [
                        int(full_overlap_per_seg[mi]) if mi < len(full_overlap_per_seg)
                        else (int(full_session_overlap) if full_session_overlap else args.overlap_frames)
                        for mi in manifest_indices
                    ]
                if full_session_overlap is not None:
                    session_overlap = int(full_session_overlap)
                print(f"[INFO] --segments: auto-detected manifest at "
                      f"{auto_session}/segments.json")
                print(f"       manifest indices for passed segments: {manifest_indices}")
                if session_overlap_per_seg is not None:
                    print(f"       overlap_per_segment (mapped): "
                          f"{session_overlap_per_seg}")
                elif session_overlap is not None:
                    print(f"       overlap_frames: {session_overlap}")
        elif len(candidate_sessions) > 1:
            print(f"[WARN] --segments: multiple candidate session manifests "
                  f"found ({len(candidate_sessions)}), skipping auto-detect. "
                  f"Use --session_dir for explicit selection.")

    else:
        print("[ERROR] Specify --session_dir or --segments")
        sys.exit(1)

    N = len(exp_dirs)
    if N < 2:
        print("[ERROR] Need at least 2 segments")
        sys.exit(1)

    print(f"Segments: {N}")
    reg_voxel = args.reg_voxel
    out_voxel = args.voxel_size

    # Pose-based init must use only the physically-shared overlap frames.
    # Manifest's overlap_frames is the source of truth; --overlap_frames acts
    # as an upper cap (use fewer for robustness; never more than physical).
    if session_overlap is not None:
        effective_overlap = min(args.overlap_frames, session_overlap)
        if args.overlap_frames > session_overlap:
            print(f"[INFO] Clamping pose-init overlap to manifest value: "
                  f"{effective_overlap} (was --overlap_frames={args.overlap_frames})")
    else:
        effective_overlap = args.overlap_frames

    # ── Step 1: Load & preprocess ──
    print(f"\n[1/4] Loading and preprocessing (reg_voxel={reg_voxel}, out_voxel={out_voxel})...")
    clouds_full = []
    clouds_down = []
    fpfhs = []
    for exp_dir in exp_dirs:
        pcd = load_segment_cloud(exp_dir)
        clouds_full.append(pcd)
        down, fpfh = preprocess(pcd, reg_voxel)
        clouds_down.append(down)
        fpfhs.append(fpfh)
        print(f"       {exp_dir.name}: {len(pcd.points):,} → {len(down.points):,} (reg downsample)")

    # ── Step 2: N×N pairwise registration ──
    print(f"\n[2/4] Pairwise registration ({N*(N-1)//2} pairs)...")
    pose_graph = o3d.pipelines.registration.PoseGraph()

    # IMPORTANT: nodes are pre-allocated as identity here, but their poses
    # are OVERWRITTEN in the adjacent-edge loop below using accumulated
    # odometry. Open3D's pose graph optimizer is non-convex for relative
    # rotations beyond ~45°; with identity init and a large yaw edge (e.g.
    # 96° at an L-corner) it converges to a mirror-image local minimum that
    # puts the segment on a tilted plane. Chaining
    # `node[j].pose = node[i].pose @ T_pairwise` keeps the init in the
    # correct basin so optimization actually refines (rather than discovers)
    # the answer. Pre-allocating all N nodes lets non-adjacent loop-closure
    # edges reference any node id during the main loop without ordering
    # constraints.
    for _ in range(N):
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))
    node_init_poses = [np.eye(4)] * N
    node_init_poses[0] = np.eye(4)   # reference

    # Track pairwise scale estimates to compute per-segment scale
    # pairwise_scales[(i,j)] = scale to apply to seg_j to match seg_i's size
    pairwise_scales = {}

    # Validate --known_loops indices against N
    invalid = [(i, j) for (i, j) in known_loops if i >= N or j >= N]
    if invalid:
        print(f"[ERROR] --known_loops references segments outside [0, {N-1}]: "
              f"{invalid}")
        sys.exit(1)

    # Pair-topology summary (helps verify --known_loops parsed correctly)
    if known_loops:
        n_speculative_skipped = sum(
            1
            for i in range(N)
            for j in range(i + 1, N)
            if (j != i + 1) and ((i, j) not in known_loops)
        )
        print(f"  Topology: chain + known loops {sorted(known_loops)}  "
              f"(skipping {n_speculative_skipped} speculative pair(s))")

    # Add edges: consecutive pairs are "odometry" edges, others are "loop closure"
    for i in range(N):
        for j in range(i + 1, N):
            is_adjacent = (j == i + 1)
            is_known_loop = (i, j) in known_loops
            # If --known_loops was provided, skip any non-adjacent pair that
            # the user did not explicitly mark as a real loop. This bypasses
            # RANSAC entirely on pairs known to be physically unrelated
            # (e.g. (1,3) in a 4-segment closed-loop trajectory where seg_1
            # is outbound midway and seg_3 is the return endpoint — they
            # share no physical overlap, RANSAC can only find false matches).
            if known_loops and not is_adjacent and not is_known_loop:
                print(f"  seg_{i} ↔ seg_{j} (skipped, not in --known_loops)")
                continue

            if is_adjacent:
                tag = "adjacent"
            elif is_known_loop:
                tag = "known-loop"
            else:
                tag = "loop"
            print(f"  seg_{i} ↔ seg_{j} ({tag})...", end=" ")

            # Pose-based init for adjacent pairs only.
            # Read actual frame indices from directory names — handles skipped
            # or non-contiguous frames (e.g. manually sliced segments).
            pose_init = None
            if is_adjacent:
                def projected_frame_indices(exp_dir: Path) -> list[int]:
                    """
                    Return frame indices that were actually projected into the
                    point cloud.  Reads final_output/projected_frames.json written
                    by back_projection.py (respects --skip_frames).
                    Falls back to all frame directories if the manifest is absent
                    (older runs without the manifest).
                    """
                    manifest = exp_dir / "final_output" / "projected_frames.json"
                    if manifest.exists():
                        with open(manifest) as f:
                            return json.load(f)
                    # Fallback: list frame directories (ignores skipped frames)
                    frames_dir = exp_dir / "frames"
                    if not frames_dir.exists():
                        return []
                    dirs = sorted(
                        d for d in frames_dir.iterdir()
                        if d.is_dir() and d.name.startswith("frame_"))
                    return [int(d.name.split("_")[1]) for d in dirs]

                idx_i = projected_frame_indices(exp_dirs[i])
                idx_j = projected_frame_indices(exp_dirs[j])

                if idx_i and idx_j:
                    # Per-pair overlap: plan E's block_overlap_extra makes
                    # adjacent overlaps vary, so read from the per-segment
                    # list when available. Fall back to the legacy int.
                    if session_overlap_per_seg is not None and j < len(session_overlap_per_seg):
                        pair_overlap = int(session_overlap_per_seg[j])
                    elif session_overlap is not None:
                        pair_overlap = int(session_overlap)
                    else:
                        pair_overlap = args.overlap_frames

                    # Cap by user request and by what each segment actually has.
                    pair_overlap = min(pair_overlap, len(idx_i), len(idx_j))
                    n_overlap    = min(args.overlap_frames, pair_overlap)

                    # Warmup: skip the FIRST `warmup` overlap frames on the
                    # source (head) side because MASt3R startup poses are
                    # unreliable. The corresponding TAIL frames must also be
                    # skipped so tail[k] / head[k] still index the same source
                    # frame.
                    warmup = max(0, args.head_warmup_skip)
                    paired = n_overlap - warmup
                    if paired < 3:
                        print(f"\n    [WARN] head_warmup_skip={warmup} leaves "
                              f"only {paired} paired frames (<3); ignoring warmup.")
                        warmup = 0
                        paired = n_overlap

                    # IMPORTANT — with plan E's flanking overlap, the LAST
                    # `paired` frames of seg_i correspond to the LAST `paired`
                    # frames of seg_j's overlap window, NOT the first. seg_i's
                    # tail[k] and seg_j's head[k] must refer to the same
                    # source frame for pose composition to be valid.
                    #
                    #   overlap zone in source: [src_a, src_b]   (pair_overlap frames)
                    #   In seg_i (tail):  idx_i[-pair_overlap:]  spans [src_a, src_b]
                    #   In seg_j (head):  idx_j[:pair_overlap]   spans [src_a, src_b]
                    #
                    # We pick the LAST `paired` from each (skipping `warmup`
                    # at the head start), so the pairing covers source frames
                    # [src_a + warmup, src_b]:
                    tail_indices = idx_i[-paired:]
                    head_start   = pair_overlap - paired
                    head_indices = idx_j[head_start : head_start + paired]
                    pose_init = compute_pose_based_init(
                        exp_dirs[i], exp_dirs[j], tail_indices, head_indices)
                    if pose_init is not None:
                        print(f"\n    pose init: seg_{i} frames {tail_indices[0]}-"
                              f"{tail_indices[-1]} ↔ seg_{j} frames "
                              f"{head_indices[0]}-{head_indices[-1]}"
                              f"  (pair_overlap={pair_overlap}, warmup={warmup})",
                              end="")

            # Load full per-segment poses for local-ICP region discovery
            # (adjacent pairs only — non-adjacent pairs use FPFH/PCA paths
            # and don't benefit from this).
            source_poses_full = (_load_all_poses(exp_dirs[j])
                                 if is_adjacent else None)
            target_poses_full = (_load_all_poses(exp_dirs[i])
                                 if is_adjacent else None)

            T, info, scale, ok = pairwise_registration(
                clouds_down[j], clouds_down[i],  # source=j, target=i
                fpfhs[j], fpfhs[i],
                clouds_full[j], clouds_full[i],
                reg_voxel, args.fitness_threshold,
                pose_init=pose_init,
                source_exp_dir=exp_dirs[j] if is_adjacent else None,
                target_exp_dir=exp_dirs[i] if is_adjacent else None,
                source_poses_full=source_poses_full,
                target_poses_full=target_poses_full,
                local_icp_neighbor_radius=args.local_icp_radius,
                enable_local_icp=(not args.no_local_icp))

            if ok:
                pairwise_scales[(i, j)] = scale
                uncertain = not is_adjacent
                # IMPORTANT — convention fix. pairwise_registration was called
                # with source=clouds_down[j], target=clouds_down[i], so the
                # returned T maps seg_j → seg_i. Open3D's PoseGraphEdge stores
                # T as "source frame → target frame", so we must put j as
                # source and i as target. Calling it with (i, j, T) (as the
                # code did historically) inverts the relation and Open3D ends
                # up setting node[j].pose = inv(T), which produces a merged
                # cloud where adjacent segments don't align (the symptom that
                # surfaced as a 20° tilt + 8m offset after the R_imu_to_cam
                # fix exposed it).
                pose_graph.edges.append(
                    o3d.pipelines.registration.PoseGraphEdge(
                        j, i, T, info, uncertain=uncertain))
                print(f" ✓")

                # Chain odometry for the NEXT adjacent edge so node[j] starts
                # in the right basin. Open3D's optimization isn't reliable
                # past ~45° relative yaw from identity init — for an L-corner
                # at 96° it converges to a 180°-flip-plus-tilt mirror state.
                # Pre-loading node[j].pose = node[i].pose @ T fixes this.
                # Loop-closure (non-adjacent) edges don't update the init
                # chain — they only contribute as constraints in optimization.
                if is_adjacent:
                    node_init_poses[j] = node_init_poses[i] @ T
                    pose_graph.nodes[j].pose = node_init_poses[j]
            else:
                print(f" ✗ (below threshold)")
                if is_adjacent:
                    # Adjacent edge failed → can't chain odometry further.
                    # Fall back to the last known init so the next adjacent
                    # pair (if any) can pick up the chain.
                    node_init_poses[j] = node_init_poses[i].copy()
                    pose_graph.nodes[j].pose = node_init_poses[j]

    # Check connectivity
    n_edges = len(pose_graph.edges)
    print(f"\n  Pose graph: {N} nodes, {n_edges} edges")
    if n_edges < N - 1:
        print(f"[WARN] Only {n_edges} edges for {N} segments — graph may be disconnected.")
        print(f"       Some segments may not be aligned. Consider lowering --fitness_threshold")

    # Identify loop closures
    loop_edges = [e for e in pose_graph.edges if e.uncertain]
    if loop_edges:
        print(f"  Loop closures detected: {len(loop_edges)}")
        for e in loop_edges:
            print(f"    seg_{e.source_node_id} ↔ seg_{e.target_node_id}")
    else:
        print(f"  No loop closures detected (only sequential edges)")

    # ── Step 3: Global optimization ──
    print(f"\n[3/4] Global pose graph optimization...")

    # Pre-optimization edges snapshot (for diagnosing edge_prune behaviour)
    n_before = len(pose_graph.edges)
    n_loop_before = sum(1 for e in pose_graph.edges if e.uncertain)
    print(f"  Before optimize: {n_before} edges ({n_loop_before} loop)")

    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=reg_voxel * 1.5,
        edge_prune_threshold=1e6,          # was 0.25 — disable line-process pruning
        preference_loop_closure=5.0,       # was default 1.0 — boost loop edge weight
        reference_node=0)

    o3d.pipelines.registration.global_optimization(
        pose_graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option)

    # Post-optimization edges snapshot
    n_after = len(pose_graph.edges)
    n_loop_after = sum(1 for e in pose_graph.edges if e.uncertain)
    print(f"  After optimize:  {n_after} edges ({n_loop_after} loop)")

    print("  Optimized poses:")
    for i, node in enumerate(pose_graph.nodes):
        t = node.pose[:3, 3]
        print(f"    seg_{i}: translation = [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}]")
    # ── Compute per-segment scale relative to seg_0 ──
    # Use shortest-path scale from pairwise estimates.
    # For each segment j, find the chain of edges back to seg_0 and multiply scales.
    seg_scales = [1.0] * N  # seg_0 = 1.0

    # Simple BFS to find scale path from 0 to each node
    from collections import deque
    visited = {0}
    queue = deque([0])
    while queue:
        node = queue.popleft()
        for (a, b), s in pairwise_scales.items():
            # edge (a,b) means: scale s maps seg_b into seg_a's size
            if a == node and b not in visited:
                seg_scales[b] = seg_scales[a] * s
                visited.add(b)
                queue.append(b)
            elif b == node and a not in visited:
                seg_scales[a] = seg_scales[b] / s
                visited.add(a)
                queue.append(a)

    print(f"\n  Per-segment scales (relative to seg_0):")
    for i in range(N):
        print(f"    seg_{i}: {seg_scales[i]:.4f}")

    # ── Step 4: Merge ──
    print(f"\n[4/4] Merging...")
    merged = o3d.geometry.PointCloud()
    for i, pcd in enumerate(clouds_full):
        tmp = o3d.geometry.PointCloud(pcd)
        # Apply scale first, then pose transform
        if abs(seg_scales[i] - 1.0) > 0.01:
            tmp.scale(seg_scales[i], center=tmp.get_center())
        tmp.transform(pose_graph.nodes[i].pose)
        merged += tmp
        print(f"  seg_{i}: scale={seg_scales[i]:.3f}  +{len(pcd.points):,} points")

    print(f"  Total before downsample: {len(merged.points):,}")

    if out_voxel > 0:
        merged = merged.voxel_down_sample(out_voxel)
        print(f"  Total after downsample (voxel={out_voxel}):  {len(merged.points):,}")

    # ── Save ──
    o3d.io.write_point_cloud(output_path, merged)
    print(f"\n✅  Saved → {output_path}")

    # Save optimized poses
    poses_out = np.array([node.pose for node in pose_graph.nodes])
    poses_path = Path(output_path).parent / "multiway_poses.npy"
    np.save(str(poses_path), poses_out)
    print(f"Poses → {poses_path}")

    # Save edge info for debugging
    edges_info = []
    for e in pose_graph.edges:
        edges_info.append({
            "source": e.source_node_id,
            "target": e.target_node_id,
            "uncertain": e.uncertain,
        })
    edges_path = Path(output_path).parent / "multiway_edges.json"
    with open(edges_path, "w") as f:
        json.dump(edges_info, f, indent=2)
    print(f"Edges → {edges_path}")

    if not args.no_viewer:
        print("Opening viewer... (close window to exit)")
        o3d.visualization.draw_geometries([merged],
                                          window_name="Multiway Merged")


if __name__ == "__main__":
    main()
