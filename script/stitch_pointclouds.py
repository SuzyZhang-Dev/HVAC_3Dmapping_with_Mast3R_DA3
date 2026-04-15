#!/usr/bin/env python3
"""
stitch_pointclouds.py
---------------------
Stitch multiple segment point clouds into a single merged point cloud.

Supports two source modes:
  - OAK-D capture (capture_adaptive.py): overlap is defined by copied frames,
    so the last N / first N frames of adjacent segments are the overlap region.
  - Video segmentation (segment_video.py): overlap is defined by time ranges,
    so frame_map.json timestamps are used to identify which frames fall in
    the overlapping time window.

Algorithm:
  1. Load all segment point clouds.
  2. For each consecutive pair (seg_i, seg_i+1):
     a. Extract the overlap region (mode-dependent, see above).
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


def find_overlap_frames_by_time(exp_dir: Path, time_start: float,
                                time_end: float) -> list[int]:
    """
    Find frame indices whose video timestamp falls within [time_start, time_end].

    frame_map.json is a dict keyed by bundle name (e.g. "frame_000003") with
    fields: orig_idx, time_s (seconds in the *trimmed* clip), blur, round, method.

    To map clip-local time back to original video time we read segment_range
    from config.txt (e.g. "0:30-1:15") and add the segment start offset.
    """
    frame_map_path = exp_dir / "frames" / "frame_map.json"
    if not frame_map_path.exists():
        return []

    with open(frame_map_path) as f:
        frame_map = json.load(f)  # dict: {"frame_000000": {...}, ...}

    # Read segment start time from config to convert clip-local time to
    # original video time: original_time = clip_time + segment_start
    config_path = exp_dir / "config.txt"
    seg_start = 0.0
    if config_path.exists():
        with open(config_path) as f:
            for line in f:
                if "segment_range" in line:
                    val = line.partition(":")[2].strip()
                    range_start = val.split("-")[0].strip()
                    parts = range_start.split(":")
                    if len(parts) == 2:
                        seg_start = int(parts[0]) * 60 + int(parts[1])
                    break

    indices = []
    for bundle_name, entry in sorted(frame_map.items()):
        clip_time = entry.get("time_s", 0.0)
        if clip_time is None:
            continue
        original_time = clip_time + seg_start
        if time_start <= original_time <= time_end:
            # Extract frame index from bundle name "frame_000003" -> 3
            idx = int(bundle_name.split("_")[1])
            indices.append(idx)

    return indices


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


def _load_poses_for_indices(exp_dir: Path, indices: list):
    """Load poses for given frame indices. Returns array or None."""
    poses_file = exp_dir / "mast3r_output" / "poses.npy"
    if not poses_file.exists():
        return None
    poses = np.load(str(poses_file))
    valid = [idx for idx in indices if idx < len(poses)]
    if not valid:
        return None
    return np.array([poses[idx] for idx in valid])


def compute_scale_from_clouds(target_cloud: o3d.geometry.PointCloud,
                              source_cloud: o3d.geometry.PointCloud) -> float:
    """
    Estimate the scale ratio between two overlap point clouds using their
    bounding box diagonals.

    Both clouds represent the same physical region, so their real-world
    extent should be equal. The ratio of bounding box diagonals gives
    the scale factor to apply to source to match target's size.

    Returns 1.0 if estimation fails.
    """
    if len(target_cloud.points) < 10 or len(source_cloud.points) < 10:
        return 1.0

    tgt_bb = target_cloud.get_axis_aligned_bounding_box()
    src_bb = source_cloud.get_axis_aligned_bounding_box()

    tgt_diag = np.linalg.norm(tgt_bb.get_max_bound() - tgt_bb.get_min_bound())
    src_diag = np.linalg.norm(src_bb.get_max_bound() - src_bb.get_min_bound())

    if src_diag < 1e-6 or tgt_diag < 1e-6:
        return 1.0

    scale = tgt_diag / src_diag
    return scale


def compute_pose_based_init(seg_i_dir: Path, seg_j_dir: Path,
                            tail_indices: list, head_indices: list,
                            scale: float = 1.0,
                            ) -> np.ndarray | None:
    """
    Compute initial alignment from MASt3R poses of the overlap frames.

    Each segment has its own arbitrary coordinate system. For the overlap
    region, seg_i's tail frames and seg_j's head frames observe the same
    physical scene but are expressed in different coordinate systems.

    We pick the centroid pose from each side and compute:
        T_init = pose_i_mean @ inv(pose_j_mean)

    The scale parameter rescales seg_j's translations before computing the
    transform, so both segments are in the same spatial scale.

    This maps seg_j's coordinate system into seg_i's, giving ICP a good
    starting point without relying on geometric feature matching.
    """
    poses_i = _load_poses_for_indices(seg_i_dir, tail_indices)
    poses_j = _load_poses_for_indices(seg_j_dir, head_indices)

    if poses_i is None or poses_j is None:
        return None

    # Apply scale to seg_j translations
    poses_j_scaled = poses_j.copy()
    poses_j_scaled[:, :3, 3] *= scale

    # Average translation and use the middle frame's rotation as representative
    t_i_mean = poses_i[:, :3, 3].mean(axis=0)
    t_j_mean = poses_j_scaled[:, :3, 3].mean(axis=0)
    R_i = poses_i[len(poses_i) // 2, :3, :3]
    R_j = poses_j_scaled[len(poses_j_scaled) // 2, :3, :3]

    # Build representative poses
    pose_i = np.eye(4)
    pose_i[:3, :3] = R_i
    pose_i[:3, 3] = t_i_mean

    pose_j = np.eye(4)
    pose_j[:3, :3] = R_j
    pose_j[:3, 3] = t_j_mean

    # T_init transforms points from seg_j's (scaled) space into seg_i's space
    T_init = pose_i @ np.linalg.inv(pose_j)

    return T_init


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
                  voxel_size: float,
                  init_transform: np.ndarray | None = None) -> np.ndarray:
    """
    Register source to target.
    - If init_transform is provided (pose-based), skip RANSAC and go straight
      to ICP refinement.
    - Otherwise fall back to FPFH + RANSAC coarse alignment, then ICP.
    Returns 4x4 transformation matrix.
    """
    if init_transform is None:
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
        init_transform = ransac.transformation
    else:
        print(f"    Using pose-based initial alignment (skipping RANSAC)")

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
        max_correspondence_distance=voxel_size * 3.0,
        init=init_transform,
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

    # is_video_session: True when manifest comes from segment_video.py
    # (has time-based overlap), False for OAK-D capture (frame-count overlap)
    is_video_session = False
    manifest = None

    if args.session_dir:
        session_dir = Path(args.session_dir)
        manifest_path = session_dir / "segments.json"
        if not manifest_path.exists():
            print(f"[ERROR] segments.json not found in {session_dir}")
            sys.exit(1)

        with open(manifest_path) as f:
            manifest = json.load(f)

        overlap = args.overlap_frames or manifest.get("overlap_frames", 5)

        # Detect video-segmented session: segment_video.py writes
        # overlap_with_prev_sec and start_sec/end_sec per segment
        if manifest["segments"] and "start_sec" in manifest["segments"][0]:
            is_video_session = True

        all_seg_meta = []  # keep manifest metadata aligned with exp_dirs
        skipped = []
        for seg in manifest["segments"]:
            exp_dir = Path(seg["exp_dir"])
            if not exp_dir.exists():
                # Try relative to session_dir
                exp_dir = session_dir / seg["segment_dir"]
                # Find exp_ subdirectory
                exp_candidates = list(exp_dir.glob("exp_*"))
                if exp_candidates:
                    exp_dir = exp_candidates[0]

            # Skip segments without a dense point cloud
            ply_path = exp_dir / "final_output" / "dense_pointcloud.ply"
            if not ply_path.exists():
                skipped.append(seg.get("segment_dir", str(exp_dir)))
                continue

            exp_dirs.append(exp_dir)
            all_seg_meta.append(seg)

        # Update manifest segments to only include ready ones
        if manifest:
            manifest["segments"] = all_seg_meta

        if skipped:
            print(f"[INFO] Skipped {len(skipped)} segments without point clouds: "
                  + ", ".join(skipped))

        output_path = args.output or str(session_dir / "merged_pointcloud.ply")
        mode_str = "video-segment" if is_video_session else "oakd-capture"
        print(f"Session: {session_dir}  ({mode_str})")
        print(f"Segments: {len(exp_dirs)} ready  |  {len(skipped)} skipped"
              f"  |  Overlap: {overlap} frames")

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
    seg_scales = [1.0]       # seg_0 has scale 1.0

    reg_voxel = args.voxel_size if args.voxel_size > 0 else 0.005

    for i in range(len(clouds) - 1):
        print(f"\n--- Registering segment {i+1} → segment {i} ---")

        seg_i_dir = exp_dirs[i]
        seg_j_dir = exp_dirs[i + 1]

        if is_video_session and manifest:
            # Video segmentation: overlap defined by time ranges
            # seg_i covers [start_i, end_i], seg_j covers [start_j, end_j]
            # overlap window = [start_j, end_i]
            seg_i_meta = manifest["segments"][i]
            seg_j_meta = manifest["segments"][i + 1]
            overlap_start = seg_j_meta["start_sec"]
            overlap_end = seg_i_meta["end_sec"]

            tail_indices = find_overlap_frames_by_time(
                seg_i_dir, overlap_start, overlap_end)
            head_indices = find_overlap_frames_by_time(
                seg_j_dir, overlap_start, overlap_end)

            overlap_dur = overlap_end - overlap_start
            print(f"  Overlap window: {overlap_start:.0f}s - {overlap_end:.0f}s"
                  f" ({overlap_dur:.0f}s)")
            print(f"  Matched frames: seg_{i}={len(tail_indices)}"
                  f"  seg_{i+1}={len(head_indices)}")

            if not tail_indices or not head_indices:
                print(f"  [WARN] No overlap frames found via timestamp matching,"
                      f" falling back to last/first {overlap} frames")
                # Fall back to frame-count method
                seg_i_count = sum(
                    1 for d in (seg_i_dir / "frames").iterdir()
                    if d.is_dir() and d.name.startswith("frame_"))
                tail_indices = list(range(max(0, seg_i_count - overlap), seg_i_count))
                head_indices = list(range(0, overlap))
        else:
            # OAK-D capture: overlap defined by frame count (copied frames)
            seg_i_frames_dir = seg_i_dir / "frames"
            seg_i_count = sum(1 for d in seg_i_frames_dir.iterdir()
                             if d.is_dir() and d.name.startswith("frame_"))

            tail_indices = list(range(max(0, seg_i_count - overlap), seg_i_count))
            head_indices = list(range(0, overlap))

        print(f"  Overlap: seg_{i} frames {tail_indices[0]}-{tail_indices[-1]}"
              f" ↔ seg_{i+1} frames {head_indices[0]}-{head_indices[-1]}")

        # Extract overlap point clouds
        target_overlap = load_overlap_cloud(
            seg_i_dir, tail_indices, seg_i_dir / "mast3r_output")
        source_overlap = load_overlap_cloud(
            seg_j_dir, head_indices, seg_j_dir / "mast3r_output")

        # Pre-downsample overlap clouds to keep RANSAC tractable
        if reg_voxel > 0:
            target_overlap = target_overlap.voxel_down_sample(reg_voxel)
            source_overlap = source_overlap.voxel_down_sample(reg_voxel)

        print(f"  Overlap clouds: target={len(target_overlap.points):,}"
              f"  source={len(source_overlap.points):,}")

        # Compute scale factor from overlap cloud bounding boxes
        scale = compute_scale_from_clouds(target_overlap, source_overlap)
        print(f"  Scale factor: {scale:.4f}  "
              f"(seg_{i+1} will be {'enlarged' if scale > 1 else 'shrunk'} "
              f"by {abs(scale - 1) * 100:.1f}%)")

        # Scale source overlap cloud to match target's scale
        if abs(scale - 1.0) > 0.01:
            source_overlap.scale(scale, center=source_overlap.get_center())

        # Compute pose-based initial alignment from MASt3R poses
        T_init = compute_pose_based_init(
            seg_i_dir, seg_j_dir, tail_indices, head_indices, scale=scale)
        if T_init is not None:
            # Chain with the cumulative transform so both are in seg_0's frame
            T_init = transforms[i] @ T_init
            print(f"  Pose-based init: computed successfully")
        else:
            print(f"  Pose-based init: not available, will use RANSAC")

        # Transform target overlap into seg_0 frame
        target_in_global = o3d.geometry.PointCloud(target_overlap)
        target_in_global.transform(transforms[i])

        # Register source → target
        T_local = register_pair(source_overlap, target_in_global, reg_voxel,
                                init_transform=T_init)

        # Cumulative: seg_{i+1} → seg_0 = T_local (which already maps to global)
        transforms.append(T_local)
        seg_scales.append(scale)

    # ── Merge all clouds ──
    # Compute cumulative scale for each segment (seg_0 = 1.0)
    cum_scales = [1.0]
    for idx in range(1, len(clouds)):
        cum_scales.append(cum_scales[idx - 1] * seg_scales[idx])

    print(f"\nMerging {len(clouds)} segments...")
    merged = o3d.geometry.PointCloud()

    for i, (pcd, T) in enumerate(zip(clouds, transforms)):
        transformed = o3d.geometry.PointCloud(pcd)
        # Apply cumulative scale before transform
        s = cum_scales[i]
        if abs(s - 1.0) > 0.01:
            transformed.scale(s, center=transformed.get_center())
            print(f"  seg_{i}: scale={s:.4f}")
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
