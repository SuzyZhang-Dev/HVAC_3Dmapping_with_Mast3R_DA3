#!/usr/bin/env python3
"""
back_projection.py
------------------
Back-project depth maps into a dense point cloud using MASt3R camera poses.
Reads depth source from config.txt (da3 / stereo / fused).

Usage:
    python script/back_projection.py --exp_dir data/experiments/exp_001
"""

import argparse
import os
import sys
import numpy as np
import open3d as o3d
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, get_frame_depth,
                        cfg_str, print_config)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir",   required=True)
    parser.add_argument("--no_viewer", action="store_true")
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "backproj")
    print_config(cfg)

    depth_source = cfg_str(cfg, "depth_source")
    MAST3R_DIR   = str(paths["mast3r_dir"])
    OUTPUT_PLY   = str(paths["dense_ply"])
    os.makedirs(str(paths["final_dir"]), exist_ok=True)

    # ── Load MASt3R outputs ──────────────────────────────────────────────────
    for f in ["poses.npy", "focals.npy", "principal_points.npy"]:
        if not (Path(MAST3R_DIR) / f).exists():
            print(f"[ERROR] Missing {f} — run extract_poses_mast3r.py first.")
            sys.exit(1)

    poses  = np.load(os.path.join(MAST3R_DIR, "poses.npy"))
    focals = np.load(os.path.join(MAST3R_DIR, "focals.npy")).flatten()
    pp     = np.load(os.path.join(MAST3R_DIR, "principal_points.npy"))
    N      = poses.shape[0]
    print(f"Loaded {N} camera poses")

    # ── Collect depth maps from FrameBundles ─────────────────────────────────
    frame_dirs = list_frame_dirs(args.exp_dir)
    if not frame_dirs:
        print(f"[ERROR] No frame bundles found — run extract_frames first.")
        sys.exit(1)

    depth_files = []
    for d in frame_dirs:
        depth_filename = {
            "da3"    : "depth_da3.npy",
            "stereo" : "depth_stereo.npy",
            "fused"  : "depth_fused.npy",
        }.get(depth_source, "depth_da3.npy")

        depth_path = d / depth_filename
        if not depth_path.exists():
            print(f"[ERROR] Missing {depth_filename} in {d}")
            print(f"        depth_source='{depth_source}' — run the appropriate depth step first.")
            sys.exit(1)
        depth_files.append(depth_path)

    print(f"Found {len(depth_files)} depth maps  (source: {depth_source})")

    if len(depth_files) != N:
        print(f"[WARN] {N} poses vs {len(depth_files)} depth maps — using min({N}, {len(depth_files)})")
        n          = min(N, len(depth_files))
        poses      = poses[:n]
        focals     = focals[:n]
        pp         = pp[:n]
        depth_files = depth_files[:n]

    # ── Back-projection ──────────────────────────────────────────────────────
    all_points = []

    for i, depth_path in enumerate(depth_files):
        depth = np.load(str(depth_path))   # (H, W)
        H, W  = depth.shape
        fx = fy = float(focals[i])
        cx, cy  = float(pp[i, 0]), float(pp[i, 1])
        pose    = poses[i]

        uu, vv = np.meshgrid(np.arange(W), np.arange(H))
        valid  = (depth > 0) & np.isfinite(depth)

        X_cam = (uu[valid] - cx) / fx * depth[valid]
        Y_cam = (vv[valid] - cy) / fy * depth[valid]
        Z_cam = depth[valid]

        ones      = np.ones(X_cam.shape[0])
        pts_cam   = np.stack([X_cam, Y_cam, Z_cam, ones], axis=0)
        pts_world = (pose @ pts_cam)[:3, :].T

        all_points.append(pts_world)
        print(f"  {depth_path.parent.name}: {pts_world.shape[0]:,} points")

    # ── Save ─────────────────────────────────────────────────────────────────
    all_points = np.concatenate(all_points, axis=0)
    print(f"\nTotal: {all_points.shape[0]:,} points")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)
    o3d.io.write_point_cloud(OUTPUT_PLY, pcd)
    print(f"✅  Saved → {OUTPUT_PLY}")

    if not args.no_viewer:
        print("Opening Open3D viewer... (close window to continue)")
        o3d.visualization.draw_geometries([pcd], window_name="Dense Point Cloud")

    print(f"\nNext step:")
    print(f"  python script/evaluate_quality.py --exp_dir {args.exp_dir}")


if __name__ == "__main__":
    main()