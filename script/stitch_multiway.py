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


def _load_poses_for_indices(exp_dir: Path, indices: list):
    """Load MASt3R poses for given frame indices. Returns array or None."""
    poses_file = exp_dir / "mast3r_output" / "poses.npy"
    if not poses_file.exists():
        return None
    poses = np.load(str(poses_file))
    valid = [idx for idx in indices if idx < len(poses)]
    if not valid:
        return None
    return np.array([poses[idx] for idx in valid])


def compute_pose_based_init(seg_i_dir: Path, seg_j_dir: Path,
                            tail_indices: list, head_indices: list,
                            scale: float = 1.0) -> np.ndarray | None:
    """
    Compute rigid initial alignment from MASt3R camera poses.

    Uses the centroid pose of seg_i's tail frames and seg_j's head frames
    (both observing the physical overlap region) to estimate:
        T_init = pose_i_mean @ inv(pose_j_mean)

    This maps seg_j's coordinate system into seg_i's without relying on
    geometric feature matching — critical for degenerate pipe geometry.
    `scale` rescales seg_j translations to compensate for inter-segment
    scale differences.
    """
    poses_i = _load_poses_for_indices(seg_i_dir, tail_indices)
    poses_j = _load_poses_for_indices(seg_j_dir, head_indices)

    if poses_i is None or poses_j is None:
        return None

    poses_j_scaled = poses_j.copy()
    poses_j_scaled[:, :3, 3] *= scale

    t_i_mean = poses_i[:, :3, 3].mean(axis=0)
    t_j_mean = poses_j_scaled[:, :3, 3].mean(axis=0)
    R_i = poses_i[len(poses_i) // 2, :3, :3]
    R_j = poses_j_scaled[len(poses_j_scaled) // 2, :3, :3]

    pose_i = np.eye(4)
    pose_i[:3, :3] = R_i
    pose_i[:3, 3] = t_i_mean

    pose_j = np.eye(4)
    pose_j[:3, :3] = R_j
    pose_j[:3, 3] = t_j_mean

    return pose_i @ np.linalg.inv(pose_j)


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
    Generate initial alignment candidates for pipe-like point clouds using PCA.

    For a square/rectangular duct, PCA gives:
      - PC0: pipe axis (longest direction)
      - PC1, PC2: cross-section axes (wall directions)

    We try aligning source PC0 to target PC0 in both orientations (same/flipped),
    and for each, try 4 rotations around the pipe axis (0°/90°/180°/270°) to
    handle the 4-fold symmetry of rectangular ducts.

    Returns list of (label, T_init) candidates.
    """
    src_c, src_axes, src_ev = compute_pca(source_down)
    tgt_c, tgt_axes, tgt_ev = compute_pca(target_down)

    src_axis = src_axes[:, 0]  # pipe direction
    tgt_axis = tgt_axes[:, 0]

    print(f"PCA: src_axis=[{src_axis[0]:+.2f},{src_axis[1]:+.2f},{src_axis[2]:+.2f}] "
          f"tgt_axis=[{tgt_axis[0]:+.2f},{tgt_axis[1]:+.2f},{tgt_axis[2]:+.2f}]")

    candidates = []

    for flip_idx, src_ax in enumerate([src_axis, -src_axis]):
        # Rotation to align src_ax → tgt_axis
        v = np.cross(src_ax, tgt_axis)
        c = np.dot(src_ax, tgt_axis)

        if np.linalg.norm(v) < 1e-6:
            R_align = np.eye(3) if c > 0 else -np.eye(3) + 2 * np.outer(tgt_axis, tgt_axis)
        else:
            vx = np.array([[0, -v[2], v[1]],
                           [v[2], 0, -v[0]],
                           [-v[1], v[0], 0]])
            R_align = np.eye(3) + vx + (vx @ vx) / (1.0 + c)

        # For rectangular ducts: try 4 rotations (0°/90°/180°/270°) around pipe axis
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
                          pose_init: np.ndarray | None = None):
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

    # ── Fast path: use pose_init directly, NO ICP on full clouds ─────────────
    # ICP on full clouds maximises global correspondence count. For a 90° turn
    # joining a straight, ICP will "pull" the turn cloud into the straight cloud
    # to inflate fitness — destroying the correct junction geometry.
    # The pose_based T_init is physically grounded; ICP would only corrupt it.
    # We skip ICP entirely and use T_init as the final transform.
    if pose_init is not None:
        print(f"\n      pose_based init: using directly (no full-cloud ICP)")
        best_T = pose_init
        scale = 1.0   # pose-based init is rigid; scale estimated separately below

        # Estimate scale from correspondences near the junction only
        scale = estimate_scale_from_correspondences(
            source_down, target_down, best_T, voxel_size)
        print(f"      pose_based: scale={scale:.3f}")

        # Build information matrix from the junction region
        # (use tight dist_fine so only true junction correspondences count)
        source_for_info = o3d.geometry.PointCloud(source_down)
        if abs(scale - 1.0) > 0.01:
            source_for_info.scale(scale, center=source_for_info.get_center())
        info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            source_for_info, target_down, dist_fine, best_T)
        print(f"      Winner: [pose_based]  scale={scale:.3f}")
        return best_T, info, scale, True

    # ── Slow path: geometric competition (no pose data) ───────────────────────
    print(f"\n      ", end="")

    # ── Collect candidates ──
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
        all_candidates.append(("fpfh", ransac.transformation))

    best_fitness = -1
    best_T = None
    best_label = None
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

    # Print top 3 for diagnostics
    top3.sort(key=lambda x: -x[0])
    print(f"      Top candidates:")
    for fit, lab, rmse in top3[:5]:
        marker = " ←" if lab == best_label else ""
        print(f"        {lab:25s}  fitness={fit:.3f}  RMSE={rmse:.4f}{marker}")

    if best_fitness < fitness_threshold:
        print(f"      Best fitness {best_fitness:.3f} < threshold {fitness_threshold}")
        return None, None, 1.0, False

    # ── Estimate scale via Umeyama ──
    scale = estimate_scale_from_correspondences(
        source_down, target_down, best_T, voxel_size)
    print(f"      Winner: [{best_label}] fitness={best_fitness:.3f} scale={scale:.3f}")

    # Re-run ICP with scaled source for final transform
    source_scaled = o3d.geometry.PointCloud(source_down)
    if abs(scale - 1.0) > 0.01:
        source_scaled.scale(scale, center=source_scaled.get_center())
        source_scaled.estimate_normals(
            o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30))
        icp_final = o3d.pipelines.registration.registration_icp(
            source_scaled, target_down,
            max_correspondence_distance=dist_fine,
            init=best_T,
            estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
            criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=50),
        )
        best_T = icp_final.transformation
        best_fitness = icp_final.fitness

    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source_scaled if abs(scale - 1.0) > 0.01 else source_down,
        target_down, dist_fine, best_T)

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
    parser.add_argument("--no_viewer", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    # ── Resolve segment list ──
    exp_dirs = []

    if args.session_dir:
        session_dir = Path(args.session_dir)
        manifest_path = session_dir / "segments.json"
        if not manifest_path.exists():
            print(f"[ERROR] segments.json not found in {session_dir}")
            sys.exit(1)

        with open(manifest_path) as f:
            manifest = json.load(f)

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

    # Add nodes (one per segment, initial pose = identity)
    for i in range(N):
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))

    # Track pairwise scale estimates to compute per-segment scale
    # pairwise_scales[(i,j)] = scale to apply to seg_j to match seg_i's size
    pairwise_scales = {}

    # Add edges: consecutive pairs are "odometry" edges, others are "loop closure"
    for i in range(N):
        for j in range(i + 1, N):
            is_adjacent = (j == i + 1)
            tag = "adjacent" if is_adjacent else "loop"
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
                    tail_indices = idx_i[-args.overlap_frames:]
                    head_indices = idx_j[:args.overlap_frames]
                    pose_init = compute_pose_based_init(
                        exp_dirs[i], exp_dirs[j], tail_indices, head_indices)
                    if pose_init is not None:
                        print(f"\n    pose init: seg_{i} frames {tail_indices[0]}-"
                              f"{tail_indices[-1]} ↔ seg_{j} frames "
                              f"{head_indices[0]}-{head_indices[-1]}", end="")

            T, info, scale, ok = pairwise_registration(
                clouds_down[j], clouds_down[i],  # source=j, target=i
                fpfhs[j], fpfhs[i],
                clouds_full[j], clouds_full[i],
                reg_voxel, args.fitness_threshold,
                pose_init=pose_init)

            if ok:
                pairwise_scales[(i, j)] = scale
                uncertain = not is_adjacent
                pose_graph.edges.append(
                    o3d.pipelines.registration.PoseGraphEdge(
                        i, j, T, info, uncertain=uncertain))
                print(f" ✓")
            else:
                print(f" ✗ (below threshold)")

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
    option = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=reg_voxel * 1.5,
        edge_prune_threshold=0.25,
        reference_node=0)

    o3d.pipelines.registration.global_optimization(
        pose_graph,
        o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
        o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
        option)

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
