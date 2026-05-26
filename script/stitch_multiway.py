#!/usr/bin/env python3
"""
stitch_multiway.py
------------------
Stitch multiple segment point clouds using Open3D multiway registration.

Unlike stitch_pointclouds_video.py (sequential chain, video-source alternative), this script:
  - Does NOT assume forward-only motion or tail↔head overlap
  - Tries ALL pairs (N×N), so it handles turnarounds, loops, revisits
  - Builds a pose graph with loop closure constraints
  - Uses global optimization to distribute drift evenly

This makes it suitable for scenarios where the camera reverses direction and re-observes previously seen pipe sections.

Algorithm:
  1. Load & downsample all segment point clouds
  2. For every pair (i, j), attempt FPFH + RANSAC coarse registration
  3. Pairs with fitness > threshold → refine with ICP → add edge to pose graph
  4. Global pose graph optimization (Levenberg-Marquardt)
  5. Transform all segments into unified frame, merge, save

Usage:
    python script/stitch_multiway.py --session_dir <path> # which stitch all existed cloudpoint in the sessdion directory
    python script/stitch_multiway.py --segments seg0/exp_xxx seg1/exp_xxx seg2/exp_xxx # which only stitch the given segments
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
    # keep 30 points to compute the normals (Radius of the search sphere used to estimate the local surface normal.)
    down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    # keep 100 points to compute the fpfh (Radius of the search sphere used to compute the feature descriptor.)
    # fast point feature rely on neighbor normal's relative angles
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100))
    return down, fpfh

def umeyama_alignment(src_pts: np.ndarray, tgt_pts: np.ndarray):
    """
    Umeyama alignment: find scale, rotation, translation that minimise || tgt - (s * R @ src + t) ||^2
    Input: src_pts, tgt_pts — (N, 3) matched point pairs.
    Returns: scale (float), T (4,4 with scale baked into rotation block).

    Umeyama algorithm is not that important when using stereo depth, because the depth is already in meter unit. 
    At the beginning of project we use Umeyama for reconstruction scale estimation from single RGB camera.
    In stereo depth scenario, Umeyama only used for double scale check.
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

def projected_frame_indices(exp_dir: Path) -> list[int]:
    """Return the list of frame indices that were back-projected for this segment.

    Reads projected_frames.json if available (written by back_projection.py).
    Falls back to scanning the frames/ directory when the JSON is absent.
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

def _remap_manifest_arrays(manifest: dict, manifest_indices: list, fallback_overlap: int):
    """Remap per-segment manifest arrays to local exp_dirs index space.

    manifest_indices[local_j] = k means local segment j corresponds to
    manifest segment k. Handles skipped segments and missing fields.

    Returns:
        session_overlap      (int | None)  — global default overlap frames
        overlap_per_seg      (list[int] | None)
        uturn_cut_per_seg    (list[bool] | None)
    """
    full_session_overlap   = manifest.get("overlap_frames")
    full_overlap_per_seg   = manifest.get("overlap_per_segment")
    full_uturn_cut_per_seg = manifest.get("uturn_cut_per_segment")

    session_overlap = int(full_session_overlap) if full_session_overlap is not None else None

    overlap_per_seg = None
    if full_overlap_per_seg is not None:
        overlap_per_seg = [
            int(full_overlap_per_seg[mi]) if mi < len(full_overlap_per_seg)
            else (int(full_session_overlap) if full_session_overlap is not None else fallback_overlap)
            for mi in manifest_indices
        ]

    uturn_cut_per_seg = None
    if full_uturn_cut_per_seg is not None:
        uturn_cut_per_seg = [
            bool(full_uturn_cut_per_seg[mi]) if mi < len(full_uturn_cut_per_seg)
            else False
            for mi in manifest_indices
        ]

    return session_overlap, overlap_per_seg, uturn_cut_per_seg


def _load_all_poses(exp_dir: Path):
    """Load the full poses_metric.npy (or best fallback) for a segment.
    Returns (N, 4, 4) c2w array, or None if no poses file is present.
    """
    mast3r_dir = exp_dir / "mast3r_output"
    for fname in ("poses_metric.npy", "poses_aligned.npy", "poses.npy"):
        candidate = mast3r_dir / fname
        if candidate.exists():
            return np.load(str(candidate))
    return None

def _load_slice_cloud(slices_dir: Path, frame_indices) -> o3d.geometry.PointCloud:
    cloud = o3d.geometry.PointCloud()
    for idx in sorted(int(i) for i in frame_indices):
        p = slices_dir / f"frame_{idx:06d}.ply"
        if p.exists():
            cloud += o3d.io.read_point_cloud(str(p))
    return cloud

def _load_poses_for_indices(exp_dir: Path, indices: list):
    # Load camera poses for given frame indices. Returns array or None. Prefers metric > aligned > poses.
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

def yaw_rotation_from(R: np.ndarray) -> np.ndarray:
    """from any rotation matrix extract yaw angle, return pure yaw 3x3 rotation matrix (around Z axis)."""
    yaw = float(np.arctan2(R[1, 0], R[0, 0]))
    cy, sy = np.cos(yaw), np.sin(yaw)
    return np.array([[cy, -sy, 0.0],
                     [sy,  cy, 0.0],
                     [0.0, 0.0, 1.0]])


def project_to_yaw_T(R: np.ndarray, src_c: np.ndarray, tgt_c: np.ndarray) -> np.ndarray:
    """from any rotation matrix extract yaw angle, return pure yaw 3x3 rotation matrix (around Z axis) with center align, return 4x4 T."""
    R_yaw = yaw_rotation_from(R)
    T = np.eye(4)
    T[:3, :3] = R_yaw
    T[:3, 3]  = tgt_c - R_yaw @ src_c
    return T


# —————— Pose_init trace, there are overlap frames over segments
def compute_pose_based_init(seg_i_dir: Path, seg_j_dir: Path, tail_indices: list, head_indices: list):
    """
    Get final rigid transformation by seprately calculate rotation and translation.
    T captical T for Tramsformation; small t for translation, R for rotation.

    pose = | R  t |  =  | r00 r01 r02 | tx |
           | 0  1 |     | r10 r11 r12 | ty |
                        | r20 r21 r22 | tz |
                        |  0   0   0  |  1 |
    R(3,3) pose[:3,:3], t(3,) pose[:3,3]   

    """
    poses_i = _load_poses_for_indices(seg_i_dir, tail_indices)
    poses_j = _load_poses_for_indices(seg_j_dir, head_indices)

    if poses_i is None or poses_j is None:
        return None

    n = min(len(poses_i), len(poses_j))
    if n < 3:
        return None
    # 4*4 C2W @ inv(4*4 C2W) = (4*4) relative transformation between each pair of frame
    T_per = np.array([
        poses_i[k] @ np.linalg.inv(poses_j[k])
        for k in range(n)
    ])


    # R_sum accumulates rotation on all 3-xyz dimension extract from T_per 4*4 matrix (only rotation part)
    R_sum = T_per[:, :3, :3].sum(axis=0)
    # do singular value decomposition, ignore seita(because we have 3*3 matrix here, no need for transformation from N*M to NN or MM), get U and Vt as 3*3 matrix
    U, _, Vt = np.linalg.svd(R_sum)
    # ensure R_avg is a valid pure rotation matrix without reflection
    R_avg = U @ Vt
    if np.linalg.det(R_avg) < 0:
        Vt[-1, :] *= -1
        R_avg = U @ Vt

    # Both segments are gravity-aligned, which means Z-axis is upward. yaw = rotation around Z, pitch = rotation around Y, roll = rotation around X   
    # The relative rotation between gravity-aligned worlds can ONLY be a yaw (rotation around Z), we assume in common capturing camera with stay in still Z-axis.
    # Any non-yaw component in R_avg is per-segment gravity-estimation residual, Project to pure yaw.
    R_yaw = yaw_rotation_from(R_avg)

    # Diagnostic: how much non-yaw rotation we discarded idlely it should near 0, if the residual angle is too large, it means the gravity alignment is wrong
    # use identity matrix to simplified, .T means inverse
    R_residual = R_yaw.T @ R_avg
    non_yaw_deg = float(np.rad2deg(np.arccos(np.clip((np.trace(R_residual) - 1) / 2, -1.0, 1.0))))

    t_i = np.array([poses_i[k][:3, 3] for k in range(n)]) #(n,3)
    t_j = np.array([poses_j[k][:3, 3] for k in range(n)]) #(n,3), t_j.T is (3,n)
    t_residuals = t_i - (R_yaw @ t_j.T).T # A = R_yaw * t_j.T (3,3)@ (3,n) is (3,n),valid; A.T is (n,3) matched with t_i
    t_avg = np.median(t_residuals, axis=0) # use median instead of mean avoiding noise in single frames


    T_rigid = np.eye(4) # init identity 4*4 matrix
    T_rigid[:3, :3] = R_yaw
    T_rigid[:3, 3]  = t_avg

    # Consistency diagnostics across the n per-frame estimates.
    t_spread = float(np.linalg.norm(t_residuals.std(axis=0))) #overlap frame pose consistence, translation noise
    R_traces = np.array([np.trace(T_per[k, :3, :3] @ R_avg.T) for k in range(n)])  
    R_spread_deg = float(np.rad2deg(np.arccos(np.clip((R_traces.mean() - 1) / 2, -1.0, 1.0)))) # rotation noise

    # Diagnostic Umeyama scale on centers (still informative), optional.
    diag_scale = 1.0 # stereo depth set as 1.0
    if n >= 3:
        src_centers = np.array([poses_j[k][:3, 3] for k in range(n)])
        tgt_centers = np.array([poses_i[k][:3, 3] for k in range(n)])
        diag_scale, _ = umeyama_alignment(src_centers, tgt_centers)

    return T_rigid, diag_scale, t_spread, R_spread_deg, non_yaw_deg

def local_overlap_icp_refine(source_exp_dir: Path, target_exp_dir: Path, source_poses: np.ndarray, target_poses: np.ndarray,T_init: np.ndarray, 
                            voxel_size: float, neighbor_radius: float = 1.0, max_rot_change_deg: float = 15.0, max_trans_change_m: float = 1.0):
    """
    Refine T_init by ICP on the geometric-overlap region only. 
    """
    src_slices = source_exp_dir / "final_output" / "slices"
    tgt_slices = target_exp_dir / "final_output" / "slices"
    if not src_slices.exists() or not tgt_slices.exists():
        return None, "no per-frame slices (run back_projection.py --per_frame)"

    # Camera centres in each segment's own world frame.
    # In stereo depth, we use pose_aligned.py to constrain metric scale with same z-axis
    c_src = source_poses[:, :3, 3]
    c_tgt = target_poses[:, :3, 3]
    # Apply T_init to bring source-frame camera centres into the target frame, then look for tgt cameras within neighbor_radius.
    c_src_in_tgt = (T_init[:3, :3] @ c_src.T).T + T_init[:3, 3]

    near_src: set = set()
    near_tgt: set = set()
    for i in range(len(c_tgt)):
        # for every frame in target, evaluate distance with source frames, only accecpt when distance is less than neighbor_radius(1m).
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

    # Downsample + normals for point-to-plane ICP, Point-to-point ICP has been tested failed at HVAC env.
    # only run for overlap frames
    cloud_src = cloud_src.voxel_down_sample(voxel_size)
    cloud_tgt = cloud_tgt.voxel_down_sample(voxel_size)
    cloud_tgt.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.0, max_nn=30))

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

    # Sanity: refinement should be small. A large jump usually means ICP snapped to the wrong wall in a repetitive corridor; reject it.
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

# ————— U-turn scanario, no overlap frames in between ——————
def pca_based_yaw_candidates(source_down, target_down, voxel_size: float):
    # Generate yaw-only alignment candidates for gravity-aligned. Only keep yaw + yaw+180°, drop rotations like align cellings to floor.
    # Input: Downsampled pointclouds.
    # Principle Component Analysis(PCA) is used to find the dominant direction of the pointcloud in 2D (XY plane).
    
    src_pts = np.asarray(source_down.points)
    tgt_pts = np.asarray(target_down.points)

    src_center = src_pts.mean(axis=0)
    tgt_center = tgt_pts.mean(axis=0)

    # 2D PCA in the XY plane: dominant eigenvector = horizontal corridor direction
    # covariance matrix,determine how points scarttered in XY Plane
    src_xy = src_pts[:, :2] - src_center[:2] #shape (N,2)
    tgt_xy = tgt_pts[:, :2] - tgt_center[:2]
    # eigh output: eigenvalues and eigenvectors in ascending order
    # x-axis: hallway or duct length, larger variance; y-axis: width, smaller variance
    # so here gives out in acending order is width -> length (usually shoot at hallway the length will have a large variance)
    _, src_eigvecs2 = np.linalg.eigh(np.cov(src_xy, rowvar=False)) 
    _, tgt_eigvecs2 = np.linalg.eigh(np.cov(tgt_xy, rowvar=False))
    src_dir2 = src_eigvecs2[:, -1]   # principle vector of largest XY variance(extension direction)
    tgt_dir2 = tgt_eigvecs2[:, -1]
    # example result: PCA(XY): src_dir=[+0.23,+0.97] tgt_dir=[+0.49,+0.87]
    # means extension of two pointclouds has different angle, need to calculate yaw 
    # src_dir = [+0.23, +0.97]  → arctan2(0.97, 0.23) ≈ 76°  (angle with x-axis)
    # tgt_dir = [+0.49, +0.87]  → arctan2(0.87, 0.49) ≈ 60°  

    yaw_align = float(np.arctan2(tgt_dir2[1], tgt_dir2[0]) - np.arctan2(src_dir2[1], src_dir2[0]))

    print(f"PCA(XY): src_dir=[{src_dir2[0]:+.2f},{src_dir2[1]:+.2f}] "
          f"tgt_dir=[{tgt_dir2[0]:+.2f},{tgt_dir2[1]:+.2f}]"
          f"yaw needed : {np.rad2deg(yaw_align):.2f}°")

    candidates = []
    for flip_idx, extra_180 in enumerate([0.0, np.pi]):
        yaw = yaw_align + extra_180
        # give 2 paris of candidate: 
        # yaw same:flip_idx =0, extra_180 = 0, target dir the same as source dir; yaw flip flip_idx =1, extra_180=180 (uturn)
        cy, sy = np.cos(yaw), np.sin(yaw)
        R_total = np.array([[cy, -sy, 0.0],
                            [sy,  cy, 0.0],
                            [0.0, 0.0, 1.0]])
        T = project_to_yaw_T(R_total, src_center, tgt_center)
        flip_tag = "flip" if flip_idx else "same"
        candidates.append((f"yaw_{flip_tag}", T))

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
                          enable_local_icp: bool = True,
                          force_yaw_flip: bool = False):
    """
    Multi-strategy registration for pipe-like geometry.

    When pose_init is provided (adjacent segments with MASt3R poses):
      - Bypass PCA/FPFH competition entirely.
      - Run ICP directly from pose_init with a generous correspondence distance (pipe overlap is a small fraction of the full cloud,
        so fitness on the full cloud will be low regardless of correctness).
      - Trust the camera trajectory over geometric voting.

    When pose_init is absent (non-adjacent or no pose data):
      1. PCA axis alignment (8 candidates)
      2. FPFH + RANSAC
      → pick best by ICP fitness.

    Returns (transformation, information_matrix, success).
    """
    # 1.5 is recommended distance for ICP from Open3D documentation
    dist_fine = voxel_size * 1.5
    uturn_180_init_T: np.ndarray | None = None

    source_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
    target_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))

    # ── Pose-based fast path (adjacent segments with overlap) ────────────────
    if pose_init is not None:
        T_rigid, diag_scale, t_spread, R_spread_deg, non_yaw_deg = pose_init
        print(f"\n      pose_based: composition-mean of overlap frames + yaw projection")
        print(f"      pose_based: t_spread={t_spread:.3f}m  "
              f"R_spread={R_spread_deg:.2f}°  non_yaw_discarded={non_yaw_deg:.2f}°  "
              f"Umeyama_diag={diag_scale:.3f}")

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

        # output: 6*6 information matrix, is a inverse of covariance matrix, gives the confidance of edge.
        info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(source_down, target_down, dist_fine, best_T)
        print(f"      Winner: [{label}]")
        return best_T, info, True

    # ── Slow path: geometric competition (no pose data, e.g. loop closures) ──
    print(f"\n      ", end="")

    all_candidates = []

    # Strategy 1: PCA axis alignment (pipe-aware)
    pca_candidates = pca_based_yaw_candidates(source_down, target_down, voxel_size)
    all_candidates.extend(pca_candidates)

    # Strategy 2: FPFH + RANSAC (general, may fail on symmetric geometry)
    # by open3d default the distance threshold is 1.5 times voxel size.
    dist_coarse = voxel_size * 2.0
    ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        source_down, target_down, source_fpfh, target_fpfh,
        # mutual filter: whether we use mutual nearest neighbor pairs, must be mutual nearest point.
        mutual_filter=True,
        max_correspondence_distance=dist_coarse,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            # distance between point pairs should be less than 0.9 ~ 1/0.9, 10% difference 
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(dist_coarse),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100_000, 0.999),
    )
    print(f"      RANSAC fitness={ransac.fitness:.3f}")
    if ransac.fitness >= 0.05:
        R_r = ransac.transformation[:3, :3]
        src_c_full = np.asarray(source_down.points).mean(axis=0)
        tgt_c_full = np.asarray(target_down.points).mean(axis=0)
        T_fpfh = project_to_yaw_T(R_r, src_c_full, tgt_c_full)
        all_candidates.append(("fpfh", T_fpfh))

    # ── U-turn override: force ENDPOINT-anchored 180° init ────────────────
    if force_yaw_flip:
        # Endpoint anchoring: line up seg_j's first frame at the same physical position as seg_i's last frame, rotated 180° about gravity.
        R_180_3 = np.array([[-1.0,  0.0, 0.0],
                            [ 0.0, -1.0, 0.0],
                            [ 0.0,  0.0, 1.0]])
        M_a = np.array(target_poses_full[-1])   # seg_i's last frame pose
        M_b = np.array(source_poses_full[0])    # seg_j's first frame pose
        cam_b_in_seg_i = np.eye(4)
        cam_b_in_seg_i[:3, :3] = R_180_3 @ M_a[:3, :3]
        cam_b_in_seg_i[:3, 3]  = M_a[:3, 3]     # similar physical position as M_a
        uturn_180_init_T = cam_b_in_seg_i @ np.linalg.inv(M_b)
        print(f"      [uturn-cut] using ENDPOINT-anchored 180° init  "
              f"(target last frame + R_z(180°) ⇔ source first frame)")
        dropped = [label for (label, _) in all_candidates]
        all_candidates = [("uturn_180_endpoint", uturn_180_init_T)]
        print(f"      [uturn-cut] dropped candidates: {dropped}")

    best_fitness = -1
    best_T = None
    best_label = None
    # Root Mean Square Error (inlier_rmse) is the square root of the mean of the squared distances between corresponding points. The smaller the better. Unit is meter.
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
        # registration failed
        return None, None, False

    R_icp = best_T[:3, :3]
    t_icp = best_T[:3, 3]
    R_yaw_loop = yaw_rotation_from(R_icp)
    R_residual_loop = R_yaw_loop.T @ R_icp
    non_yaw_loop_deg = float(np.rad2deg(np.arccos(np.clip(
        (np.trace(R_residual_loop) - 1) / 2, -1.0, 1.0))))
    if non_yaw_loop_deg > 10.0:
        print(f"      [Reject] Winner [{best_label}] discarded due to excessive non-yaw rotation ({non_yaw_loop_deg:.2f}°)")
        return None, None, False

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

    print(f"      Winner: [{best_label}] fitness={best_fitness:.3f}  "
          f"non_yaw_discarded={non_yaw_loop_deg:.2f}°")

    # ─── Loop-ICP polish ─────────────────────────────────────────────────
    # RANSAC+yaw projection gives a coarse T (RMSE typically 0.15-0.20m at reg_voxel=0.15). Without polish, info matrix is weak compared to adjacent edges (RMSE ~0.02m) and Open3D's line-process auto-prunes
    # the loop edges in global_optimization regardless of edge_prune_threshold value. Polish at a tighter distance brings RMSE closer to adjacent-edge scale so the loop edges survive optimization.

    polish_dist = dist_fine                       # 0.225m at reg_voxel=0.15 *1.5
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
        R_yaw_p = yaw_rotation_from(R_p)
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

    # Use tighter info distance after polish to lift the info matrix closer to adjacent-edge scale. Falls back to dist_fine if not polished.
    info_distance = info_dist if polished else dist_fine

    # ── Final sanity check for uturn-cut edges ─────────────────────────────
    # ICP+polish can silently rotate the cloud by any yaw (HVAC corridor walls are too symmetric for descriptor-driven refinement to lock onto the correct correspondence). 
    # For uturn-cut, we KNOW the relative yaw between the two segments' MASt3R worlds is ~180°. If best_T's final yaw is too far from 180°, the refinement wandered into a wrong basin — fall back to the exact-180° init T (less precise translation but at least the rotation is right).
    if uturn_180_init_T is not None:
        R_final  = best_T[:3, :3]
        yaw_final = float(np.arctan2(R_final[1, 0], R_final[0, 0]))
        # Smallest signed delta from ±180°
        delta_from_180 = ((yaw_final - np.pi + np.pi) % (2 * np.pi)) - np.pi
        delta_deg = float(np.rad2deg(abs(delta_from_180)))
        if delta_deg > 30.0:
            print(f"      [uturn-cut] final yaw {np.rad2deg(yaw_final):+.1f}° "
                  f"deviates {delta_deg:.1f}° from 180° — ICP+polish drifted "
                  f"to wrong basin. Reverting to exact-180° init T.")
            best_T = uturn_180_init_T.copy()
            info_distance = dist_fine
        else:
            print(f"      [uturn-cut] final yaw {np.rad2deg(yaw_final):+.1f}° "
                  f"({delta_deg:.1f}° from 180°) ✓")

    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source_down, target_down, info_distance, best_T)
    # edge: (4*4 best transfomation matrix, 6*6 information matrix), and pose graph ture. 
    return best_T, info, True


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Multiway registration for segment point clouds")
    parser.add_argument("--session_dir", type=str, default=None)
    parser.add_argument("--segments", nargs="+", default=None, help="Manually specify experiment dirs in order")
    parser.add_argument("--voxel_size", type=float, default=0.01, help="Voxel size for final output downsample (default: 0.01m)")
    parser.add_argument("--reg_voxel", type=float, default=0.15, help="Voxel size for registration (coarser=faster, default: 0.15m)")
    parser.add_argument("--fitness_threshold", type=float, default=0.15, help="Min ICP fitness to accept a pair (default: 0.15)")
    parser.add_argument("--overlap_frames", type=int, default=10, help="Frames from each segment used for pose-based init (default: 10)")
    parser.add_argument("--no_local_icp", action="store_true", help="Use if you have per-frame pointcloud but don't want to use it or it perform worse than local ICP")
    parser.add_argument("--local_icp_radius", type=float, default=1.0, help="Neighbour radius (m) for local-ICP regio, how close could be defined as seen same part.")
    parser.add_argument("--known_loops", type=str, default="", help="Comma-separated list of known loop-closure pairs, e.g. 0-2, 1-3 ")
    parser.add_argument("--no_viewer", action="store_true", help="Disable the interactive viewer")
    parser.add_argument("--output", type=str, default=None, help="Output directory for the final point cloud, especially for test separate segments.")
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
    session_overlap = None
    session_overlap_per_seg = None
    session_uturn_cut_per_seg = None
    manifest_indices = None   # filled in by either branch when a manifest is available

    if args.session_dir:
        session_dir = Path(args.session_dir)
        manifest_path = session_dir / "segments.json"
        if not manifest_path.exists():
            print(f"[ERROR] segments.json not found in {session_dir}")
            sys.exit(1)

        with open(manifest_path) as f:
            manifest = json.load(f)

        skipped = []
        manifest_indices = []
        for k, seg in enumerate(manifest["segments"]):
            exp_dir = Path(seg["exp_dir"])
            if not exp_dir.exists():
                exp_dir = session_dir / seg["segment_dir"]
                exp_candidates = list(exp_dir.glob("exp_*"))
                if exp_candidates:
                    exp_dir = exp_candidates[0]
            if not (exp_dir / "final_output" / "dense_pointcloud.ply").exists():
                skipped.append(seg.get("segment_dir", str(exp_dir)))
                continue
            exp_dirs.append(exp_dir)
            manifest_indices.append(k)

        if skipped:
            print(f"[INFO] Skipped {len(skipped)} segments without point clouds: "
                  + ", ".join(skipped))

        session_overlap, session_overlap_per_seg, session_uturn_cut_per_seg = (
            _remap_manifest_arrays(manifest, manifest_indices, args.overlap_frames)
        )
        if skipped and (session_uturn_cut_per_seg is not None or session_overlap_per_seg is not None):
            print(f"[INFO] Remapped per-segment arrays for local indexing  "
                  f"(manifest_indices={manifest_indices})")
            if session_overlap_per_seg is not None:
                print(f"       overlap_per_segment (local): {session_overlap_per_seg}")
            if session_uturn_cut_per_seg is not None:
                print(f"       uturn_cut_per_segment (local): {session_uturn_cut_per_seg}")

        output_path = args.output or str(session_dir / "merged_multiway.ply")
        print(f"Session: {session_dir}")

    elif args.segments:
        exp_dirs = [Path(s) for s in args.segments]
        output_path = None

        candidate_sessions = set()
        for exp_dir in exp_dirs:
            possible = exp_dir.parent.parent
            if (possible / "segments.json").exists():
                candidate_sessions.add(possible)

        if len(candidate_sessions) == 1:
            auto_session = candidate_sessions.pop()
            with open(auto_session / "segments.json") as f:
                manifest = json.load(f)

            # Build manifest_exp_dirs to match user-provided paths against manifest entries
            manifest_exp_dirs = []
            for seg in manifest["segments"]:
                me = Path(seg["exp_dir"])
                if not me.exists():
                    me = auto_session / seg["segment_dir"]
                    cands = list(me.glob("exp_*"))
                    if cands:
                        me = cands[0]
                manifest_exp_dirs.append(me.resolve())

            manifest_indices = []
            for exp_dir in exp_dirs:
                try:
                    idx = manifest_exp_dirs.index(exp_dir.resolve())
                except ValueError:
                    idx = -1
                manifest_indices.append(idx)

            if -1 in manifest_indices:
                print(f"[WARN] --segments: some paths not in manifest at "
                      f"{auto_session}/segments.json — using default overlap "
                      f"(={args.overlap_frames}). Pair frames may be wrong.")
            else:
                session_overlap, session_overlap_per_seg, session_uturn_cut_per_seg = (
                    _remap_manifest_arrays(manifest, manifest_indices, args.overlap_frames)
                )
                output_path = args.output or str(auto_session / "merged_multiway.ply")
                print(f"[INFO] --segments: auto-detected manifest at "
                      f"{auto_session}/segments.json")
                print(f"       manifest indices for passed segments: {manifest_indices}")
                if session_overlap_per_seg is not None:
                    print(f"       overlap_per_segment (mapped): {session_overlap_per_seg}")
                elif session_overlap is not None:
                    print(f"       overlap_frames: {session_overlap}")

        elif len(candidate_sessions) > 1:
            print(f"[WARN] --segments: multiple candidate session manifests "
                  f"found ({len(candidate_sessions)}), skipping auto-detect. "
                  f"Use --session_dir for explicit selection.")

        if output_path is None:
            output_path = args.output or "merged_multiway.ply"

    else:
        print("[ERROR] Specify --session_dir or --segments")
        sys.exit(1)

    N = len(exp_dirs)
    if N < 2:
        print("[ERROR] Need at least 2 segments")
        sys.exit(1)

    # Display label: local index plus manifest index (when known) so the user
    # can correlate console output with the segment dirs they passed in.
    def seg_label(local_idx: int) -> str:
        if manifest_indices is not None and 0 <= local_idx < len(manifest_indices):
            return f"seg_{local_idx}(m{manifest_indices[local_idx]})"
        return f"seg_{local_idx}"

    print(f"Segments: {N}")
    if manifest_indices is not None:
        print(f"  local→manifest mapping: "
              + ", ".join(f"{i}→{manifest_indices[i]}" for i in range(N)))
    reg_voxel = args.reg_voxel
    out_voxel = args.voxel_size

    # Pose-based init must use only the physically-shared overlap frames.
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
    for _ in range(N):
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))
    node_init_poses = [np.eye(4)] * N
    node_init_poses[0] = np.eye(4)   # reference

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
            for j in range(i + 1, N) # neigbhor 
            if (j != i + 1) and ((i, j) not in known_loops)
        )
        print(f"  Topology: chain + known loops {sorted(known_loops)}  "
              f"(skipping {n_speculative_skipped} speculative pair(s))")

    # Add edges: consecutive pairs are "odometry" edges, others are "loop closure"
    for i in range(N):
        for j in range(i + 1, N):
            is_adjacent = (j == i + 1)
            is_known_loop = (i, j) in known_loops
            is_uturn_cut = (
                is_adjacent
                and session_uturn_cut_per_seg is not None
                and j < len(session_uturn_cut_per_seg)
                and bool(session_uturn_cut_per_seg[j])
            )

            if known_loops and not is_adjacent and not is_known_loop:
                print(f"  {seg_label(i)} ↔ {seg_label(j)} (skipped, not in --known_loops)")
                continue
            if is_uturn_cut:
                tag = "adjacent uturn-cut (FPFH)"
            elif is_adjacent:
                tag = "adjacent"
            elif is_known_loop:
                tag = "known-loop"
            else:
                tag = "loop"
            print(f"  {seg_label(i)} ↔ {seg_label(j)} ({tag})...", end=" ")

            # scene 1: real adjacent without U-turn
            pose_init = None
            if is_adjacent and not is_uturn_cut:
                idx_i = projected_frame_indices(exp_dirs[i])
                idx_j = projected_frame_indices(exp_dirs[j])

                if idx_i and idx_j:
                    if session_overlap_per_seg is not None and j < len(session_overlap_per_seg):
                        pair_overlap = int(session_overlap_per_seg[j])
                    elif session_overlap is not None:
                        pair_overlap = int(session_overlap)
                    else:
                        pair_overlap = args.overlap_frames

                    # Cap by user request and by what each segment actually has.
                    pair_overlap = min(pair_overlap, len(idx_i), len(idx_j))
                    n_overlap    = min(args.overlap_frames, pair_overlap)

                    # IMPORTANT — with plan E's flanking overlap, the LAST `n_overlap` frames of seg_i correspond to the LAST `n_overlap` frames of seg_j's overlap window
                    tail_indices = idx_i[-n_overlap:]
                    head_start   = pair_overlap - n_overlap
                    head_indices = idx_j[head_start : head_start + n_overlap]
                    pose_init = compute_pose_based_init(
                        exp_dirs[i], exp_dirs[j], tail_indices, head_indices)
                    if pose_init is not None:
                        print(f"\n    pose init: {seg_label(i)} frames {tail_indices[0]}-"
                              f"{tail_indices[-1]} ↔ {seg_label(j)} frames "
                              f"{head_indices[0]}-{head_indices[-1]}"
                              f"  (pair_overlap={pair_overlap})",
                              end="")

            # Load full per-segment poses. Two consumers:
            #   1. local-ICP region discovery (only for has_visual_overlap)
            #   2. uturn-cut endpoint-anchored 180° init (uses seg_i's last pose + seg_j's first pose to anchor the U-turn pivot)
            has_visual_overlap = is_adjacent and not is_uturn_cut
            need_exp_dirs      = is_adjacent   # both adjacent paths use them
            source_poses_full = (_load_all_poses(exp_dirs[j])
                                 if is_adjacent else None)
            target_poses_full = (_load_all_poses(exp_dirs[i])
                                 if is_adjacent else None)

            T, info, ok = pairwise_registration(
                clouds_down[j], clouds_down[i],  # source=j, target=i
                fpfhs[j], fpfhs[i],
                clouds_full[j], clouds_full[i],
                reg_voxel, args.fitness_threshold,
                pose_init=pose_init,
                source_exp_dir=exp_dirs[j] if need_exp_dirs else None,
                target_exp_dir=exp_dirs[i] if need_exp_dirs else None,
                source_poses_full=source_poses_full,
                target_poses_full=target_poses_full,
                local_icp_neighbor_radius=args.local_icp_radius,
                enable_local_icp=(not args.no_local_icp),
                force_yaw_flip=is_uturn_cut)

            if ok:
                # Policy:
                #   adjacent (including uturn-cut)        → False (always trust)
                #   --known_loops declared by the user   → False (user asserted this is a real loop; do not let line process override that assertion)
                #   speculative non-adjacent (other)      → True  (let line process auto-reject if needed)
                uncertain = (not is_adjacent) and (not is_known_loop)
                # note here the parameter should be "source, targer, info, uncertain"
                pose_graph.edges.append(o3d.pipelines.registration.PoseGraphEdge(j, i, T, info, uncertain=uncertain))
                print(f" ✓")

                if is_adjacent:
                    node_init_poses[j] = node_init_poses[i] @ T
                    pose_graph.nodes[j].pose = node_init_poses[j]
            else:
                print(f" ✗ (below threshold)")
                if is_adjacent:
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
            print(f"    {seg_label(e.source_node_id)} ↔ {seg_label(e.target_node_id)}")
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
        edge_prune_threshold=0.25,         
        preference_loop_closure=1.0,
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
        print(f"    {seg_label(i)}: translation = [{t[0]:.3f}, {t[1]:.3f}, {t[2]:.3f}]")
    # ── Step 4: Merge ──
    print(f"\n[4/4] Merging...")
    merged = o3d.geometry.PointCloud()
    for i, pcd in enumerate(clouds_full):
        tmp = o3d.geometry.PointCloud(pcd)
        tmp.transform(pose_graph.nodes[i].pose)
        merged += tmp
        print(f"  {seg_label(i)}: +{len(pcd.points):,} points")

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
        o3d.visualization.draw_geometries([merged], window_name="Multiway Merged")


if __name__ == "__main__":
    main()
