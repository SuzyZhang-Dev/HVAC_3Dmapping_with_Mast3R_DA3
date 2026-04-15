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


def pairwise_registration(source_down, target_down,
                          source_fpfh, target_fpfh,
                          voxel_size: float,
                          fitness_threshold: float):
    """
    Try RANSAC coarse + ICP fine registration for one pair.
    Returns (transformation, information_matrix, success).
    """
    dist_coarse = voxel_size * 2.0
    dist_fine   = voxel_size * 1.0

    # Coarse: FPFH + RANSAC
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

    if ransac.fitness < fitness_threshold:
        return None, None, False

    # Fine: point-to-plane ICP
    icp = o3d.pipelines.registration.registration_icp(
        source_down, target_down,
        max_correspondence_distance=dist_fine,
        init=ransac.transformation,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPlane(),
        criteria=o3d.pipelines.registration.ICPConvergenceCriteria(max_iteration=100),
    )

    if icp.fitness < fitness_threshold:
        return None, None, False

    # Information matrix for pose graph edge weighting
    info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
        source_down, target_down, dist_fine, icp.transformation)

    return icp.transformation, info, True


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Multiway registration for segment point clouds")
    parser.add_argument("--session_dir", type=str, default=None)
    parser.add_argument("--segments", nargs="+", default=None,
                        help="Manually specify experiment dirs in order")
    parser.add_argument("--voxel_size", type=float, default=0.005,
                        help="Voxel size for registration & final downsample (default: 0.005)")
    parser.add_argument("--fitness_threshold", type=float, default=0.15,
                        help="Min ICP fitness to accept a pair (default: 0.15)")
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
    voxel = args.voxel_size

    # ── Step 1: Load & preprocess ──
    print("\n[1/4] Loading and preprocessing...")
    clouds_full = []
    clouds_down = []
    fpfhs = []
    for exp_dir in exp_dirs:
        pcd = load_segment_cloud(exp_dir)
        clouds_full.append(pcd)
        down, fpfh = preprocess(pcd, voxel)
        clouds_down.append(down)
        fpfhs.append(fpfh)
        print(f"       {exp_dir.name}: {len(pcd.points):,} → {len(down.points):,} (downsampled)")

    # ── Step 2: N×N pairwise registration ──
    print(f"\n[2/4] Pairwise registration ({N*(N-1)//2} pairs)...")
    pose_graph = o3d.pipelines.registration.PoseGraph()

    # Add nodes (one per segment, initial pose = identity)
    for i in range(N):
        pose_graph.nodes.append(o3d.pipelines.registration.PoseGraphNode(np.eye(4)))

    # Add edges: consecutive pairs are "odometry" edges, others are "loop closure"
    for i in range(N):
        for j in range(i + 1, N):
            is_adjacent = (j == i + 1)
            tag = "adjacent" if is_adjacent else "loop"
            print(f"  seg_{i} ↔ seg_{j} ({tag})...", end=" ")

            T, info, ok = pairwise_registration(
                clouds_down[j], clouds_down[i],  # source=j, target=i
                fpfhs[j], fpfhs[i],
                voxel, args.fitness_threshold)

            if ok:
                # Confidence: higher for adjacent pairs (we trust them more)
                uncertain = not is_adjacent
                pose_graph.edges.append(
                    o3d.pipelines.registration.PoseGraphEdge(
                        i, j, T, info, uncertain=uncertain))
                print(f"✓ (fitness ok)")
            else:
                print(f"✗ (below threshold, skipped)")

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
        max_correspondence_distance=voxel * 1.5,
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

    # ── Step 4: Merge ──
    print(f"\n[4/4] Merging...")
    merged = o3d.geometry.PointCloud()
    for i, pcd in enumerate(clouds_full):
        tmp = o3d.geometry.PointCloud(pcd)
        tmp.transform(pose_graph.nodes[i].pose)
        merged += tmp
        print(f"  seg_{i}: +{len(pcd.points):,} points")

    print(f"  Total before downsample: {len(merged.points):,}")

    if voxel > 0:
        merged = merged.voxel_down_sample(voxel)
        print(f"  Total after downsample:  {len(merged.points):,}")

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
