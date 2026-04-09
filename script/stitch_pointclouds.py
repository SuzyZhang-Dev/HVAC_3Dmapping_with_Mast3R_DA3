#!/usr/bin/env python3
"""
stitch_pointclouds.py
---------------------
Stitch multiple segment point clouds into a single merged point cloud.

Reads the segments.json manifest produced by capture_adaptive.py, loads each
segment's dense_pointcloud.ply (produced by back_projection.py), and aligns
them sequentially using ICP registration on the overlapping frames.

Algorithm:
  1. Load all segment point clouds.
  2. For each consecutive pair (seg_i, seg_i+1):
     a. Extract the overlap region: the last `overlap_frames` from seg_i
        and the first `overlap_frames` from seg_i+1 share the same physical
        scene. Their individual back-projected point clouds serve as source
        and target for ICP.
     b. Run coarse alignment (FPFH feature matching) then fine ICP.
     c. Accumulate the transformation chain.
  3. Transform each segment's full point cloud into the coordinate frame
     of segment 0, then merge.
  4. Optional: voxel downsample to reduce redundancy in overlap zones.

Usage:
    python script/stitch_pointclouds.py --session_dir <path_to_session>
    python script/stitch_pointclouds.py --segments seg0/exp_xxx seg1/exp_xxx seg2/exp_xxx

Options:
    --session_dir     Path to session_<ts> directory containing segments.json
    --segments        Manually specify experiment directories in order
    --overlap_frames  Override overlap frame count (default: from segments.json or 5)
    --voxel_size      Voxel downsample size in metres, 0=off (default: 0.005)
    --no_viewer       Skip Open3D visualization
    --output          Output path for merged PLY (default: <session_dir>/merged_pointcloud.ply)
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import open3d as o3d


def load_segment_cloud(exp_dir: Path) -> o3d.geometry.PointCloud:
    """Load the dense point cloud from a segment's experiment directory."""
    ply_path = exp_dir / "final_output" / "dense_pointcloud.ply"
    if not ply_path.exists():
        print(f"[ERROR] Missing {ply_path}")
        print(f"        Run back_projection.py on this segment first.")
        sys.exit(1)
    pcd = o3d.io.read_point_cloud(str(ply_path))
    print(f"  Loaded {len(pcd.points):,} points from {exp_dir.name}")
    return pcd


def load_overlap_cloud(exp_dir: Path, frame_indices: list,
                       poses_path: Path) -> o3d.geometry.PointCloud:
    """
    Build a point cloud from specific frame indices of a segment.
    Used to extract overlap regions for ICP alignment.

    Falls back to cropping the full cloud by frame contribution if
    per-frame clouds aren't available.
    """
    # Try loading per-frame depth + pose for precise overlap extraction
    mast3r_dir = exp_dir / "mast3r_output"
    poses_file = mast3r_dir / "poses.npy"
    focals_file = mast3r_dir / "focals.npy"
    pp_file = mast3r_dir / "principal_points.npy"

    if not all(f.exists() for f in [poses_file, focals_file, pp_file]):
        # Can't extract per-frame — return full cloud as fallback
        return load_segment_cloud(exp_dir)

    poses = np.load(str(poses_file))
    focals = np.load(str(focals_file)).flatten()
    pp = np.load(str(pp_file))

    all_points = []
    all_colors = []

    for idx in frame_indices:
        frame_dir = exp_dir / "frames" / f"frame_{idx:06d}"
        depth_files = list(frame_dir.glob("depth_*.npy"))
        if not depth_files:
            continue

        depth = np.load(str(depth_files[0])).astype(np.float32)
        if "stereo" in depth_files[0].name:
            depth = depth / 1000.0

        H, W = depth.shape
        if idx >= len(poses):
            continue

        pose = poses[idx]
        fx = fy = float(focals[idx])
        cx, cy = float(pp[idx, 0]), float(pp[idx, 1])

        valid = (depth > 0) & np.isfinite(depth)
        uu, vv = np.meshgrid(np.arange(W), np.arange(H))

        X = (uu[valid] - cx) / fx * depth[valid]
        Y = (vv[valid] - cy) / fy * depth[valid]
        Z = depth[valid]

        pts_cam = np.stack([X, Y, Z, np.ones(X.shape[0])], axis=0)
        pts_world = (pose @ pts_cam)[:3, :].T
        all_points.append(pts_world)

        # Try color
        for img_name in ["mono_left.jpg", "rgb.jpg"]:
            img_path = frame_dir / img_name
            if img_path.exists():
                import cv2
                img = cv2.imread(str(img_path))
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                if img.shape[:2] != (H, W):
                    img = cv2.resize(img, (W, H))
                all_colors.append(img[valid].astype(np.float64) / 255.0)
                break

    if not all_points:
        return load_segment_cloud(exp_dir)

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.concatenate(all_points))
    if all_colors and len(all_colors) == len(all_points):
        pcd.colors = o3d.utility.Vector3dVector(np.concatenate(all_colors))
    return pcd


def preprocess_cloud(pcd: o3d.geometry.PointCloud, voxel_size: float):
    """Downsample and compute normals + FPFH features for registration."""
    pcd_down = pcd.voxel_down_sample(voxel_size)
    pcd_down.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )
    fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        pcd_down,
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 5, max_nn=100),
    )
    return pcd_down, fpfh


def register_pair(source: o3d.geometry.PointCloud,
                  target: o3d.geometry.PointCloud,
                  voxel_size: float) -> np.ndarray:
    """
    Register source to target using FPFH coarse + ICP fine alignment.
    Returns 4x4 transformation matrix.
    """
    # Coarse: FPFH feature matching (RANSAC)
    src_down, src_fpfh = preprocess_cloud(source, voxel_size)
    tgt_down, tgt_fpfh = preprocess_cloud(target, voxel_size)

    print(f"    RANSAC registration (voxel={voxel_size:.4f})...")
    ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        src_down, tgt_down, src_fpfh, tgt_fpfh,
        mutual_filter=True,
        max_correspondence_distance=voxel_size * 2.0,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(False),
        ransac_n=3,
        checkers=[
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnEdgeLength(0.9),
            o3d.pipelines.registration.CorrespondenceCheckerBasedOnDistance(voxel_size * 2.0),
        ],
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999),
    )

    print(f"    RANSAC fitness={ransac.fitness:.4f}  RMSE={ransac.inlier_rmse:.6f}")

    # Fine: point-to-plane ICP
    source.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )
    target.estimate_normals(
        o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2, max_nn=30)
    )

    print(f"    ICP refinement...")
    icp = o3d.pipelines.registration.registration_icp(
        source, target,
        max_correspondence_distance=voxel_size * 1.0,
        init=ransac.transformation,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
    )

    print(f"    ICP   fitness={icp.fitness:.4f}  RMSE={icp.inlier_rmse:.6f}")
    return icp.transformation


def main():
    parser = argparse.ArgumentParser(
        description="Stitch segment point clouds into a single merged cloud"
    )
    parser.add_argument("--session_dir", type=str, default=None,
                        help="Path to session directory with segments.json")
    parser.add_argument("--segments", nargs="+", default=None,
                        help="Manually specify experiment dirs in order")
    parser.add_argument("--overlap_frames", type=int, default=None,
                        help="Override overlap frame count (default: from manifest)")
    parser.add_argument("--voxel_size", type=float, default=0.005,
                        help="Voxel downsample size in metres, 0=off (default: 0.005)")
    parser.add_argument("--no_viewer", action="store_true")
    parser.add_argument("--output", type=str, default=None)
    args = parser.parse_args()

    # ── Resolve segment list ──
    exp_dirs = []
    overlap = args.overlap_frames or 5

    if args.session_dir:
        session_dir = Path(args.session_dir)
        manifest_path = session_dir / "segments.json"
        if not manifest_path.exists():
            print(f"[ERROR] segments.json not found in {session_dir}")
            sys.exit(1)

        with open(manifest_path) as f:
            manifest = json.load(f)

        overlap = args.overlap_frames or manifest.get("overlap_frames", 5)

        for seg in manifest["segments"]:
            exp_dir = Path(seg["exp_dir"])
            if not exp_dir.exists():
                # Try relative to session_dir
                exp_dir = session_dir / seg["segment_dir"]
                # Find exp_ subdirectory
                exp_candidates = list(exp_dir.glob("exp_*"))
                if exp_candidates:
                    exp_dir = exp_candidates[0]
            exp_dirs.append(exp_dir)

        output_path = args.output or str(session_dir / "merged_pointcloud.ply")
        print(f"Session: {session_dir}")
        print(f"Segments: {len(exp_dirs)}  |  Overlap: {overlap} frames")

    elif args.segments:
        exp_dirs = [Path(s) for s in args.segments]
        output_path = args.output or "merged_pointcloud.ply"
        print(f"Manual mode: {len(exp_dirs)} segments  |  Overlap: {overlap} frames")

    else:
        print("[ERROR] Specify --session_dir or --segments")
        sys.exit(1)

    if len(exp_dirs) < 2:
        print("[ERROR] Need at least 2 segments to stitch")
        sys.exit(1)

    # ── Load all segment point clouds ──
    print("\nLoading segment point clouds...")
    clouds = []
    for exp_dir in exp_dirs:
        pcd = load_segment_cloud(exp_dir)
        clouds.append(pcd)

    # ── Sequential pairwise registration ──
    # transformations[i] = cumulative transform to bring segment i into seg_0's frame
    transforms = [np.eye(4)]  # seg_0 stays in place

    reg_voxel = args.voxel_size if args.voxel_size > 0 else 0.005

    for i in range(len(clouds) - 1):
        print(f"\n--- Registering segment {i+1} → segment {i} ---")

        seg_i_dir = exp_dirs[i]
        seg_j_dir = exp_dirs[i + 1]

        # Get frame counts for overlap extraction
        seg_i_frames_dir = seg_i_dir / "frames"
        seg_i_count = sum(1 for d in seg_i_frames_dir.iterdir()
                         if d.is_dir() and d.name.startswith("frame_"))

        # Overlap frames: last N from seg_i, first N from seg_i+1
        tail_indices = list(range(max(0, seg_i_count - overlap), seg_i_count))
        head_indices = list(range(0, overlap))

        print(f"  Overlap: seg_{i} frames {tail_indices[0]}-{tail_indices[-1]}"
              f" ↔ seg_{i+1} frames {head_indices[0]}-{head_indices[-1]}")

        # Extract overlap point clouds
        target_overlap = load_overlap_cloud(
            seg_i_dir, tail_indices, seg_i_dir / "mast3r_output")
        source_overlap = load_overlap_cloud(
            seg_j_dir, head_indices, seg_j_dir / "mast3r_output")

        print(f"  Overlap clouds: target={len(target_overlap.points):,}"
              f"  source={len(source_overlap.points):,}")

        # Transform target overlap into seg_0 frame
        target_in_global = o3d.geometry.PointCloud(target_overlap)
        target_in_global.transform(transforms[i])

        # Register source → target (both in global frame after transform)
        T_local = register_pair(source_overlap, target_in_global, reg_voxel)

        # Cumulative: seg_{i+1} → seg_0 = T_local (which already maps to global)
        transforms.append(T_local)

    # ── Merge all clouds ──
    print(f"\nMerging {len(clouds)} segments...")
    merged = o3d.geometry.PointCloud()

    for i, (pcd, T) in enumerate(zip(clouds, transforms)):
        transformed = o3d.geometry.PointCloud(pcd)
        transformed.transform(T)
        merged += transformed
        print(f"  seg_{i}: +{len(pcd.points):,} points")

    print(f"  Total before downsample: {len(merged.points):,}")

    # Voxel downsample to clean up overlap redundancy
    if args.voxel_size > 0:
        merged = merged.voxel_down_sample(args.voxel_size)
        print(f"  Total after downsample (voxel={args.voxel_size}): {len(merged.points):,}")

    # ── Save ──
    o3d.io.write_point_cloud(output_path, merged)
    print(f"\nSaved → {output_path}")

    # Save transforms for reference
    transforms_path = Path(output_path).parent / "segment_transforms.npy"
    np.save(str(transforms_path), np.array(transforms))
    print(f"Transforms → {transforms_path}")

    if not args.no_viewer:
        print("Opening viewer... (close window to exit)")
        o3d.visualization.draw_geometries([merged], window_name="Merged Point Cloud")


if __name__ == "__main__":
    main()
