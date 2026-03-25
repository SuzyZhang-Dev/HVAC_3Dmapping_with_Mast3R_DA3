#!/usr/bin/env python3
"""
back_projection.py
------------------
Back-project depth maps into a dense point cloud using MASt3R camera poses.

Intrinsics strategy — follows depth_source (intrinsics must match depth producer):
  depth_source=da3     → MASt3R intrinsics scaled to depth resolution  (Scene A/C)
  depth_source=stereo  → OAK-D calibrated intrinsics                   (Scene B)
  depth_source=fused   → OAK-D calibrated intrinsics                   (Scene D, future)

Usage:
    python script/back_projection.py --exp_dir data/experiments/exp_001
"""

import argparse
import json
import os
import sys
import numpy as np
import open3d as o3d
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, cfg_str, print_config)


def load_oakd_intrinsics(exp_dir):
    """Load OAK-D calibration. Returns dict with fx/fy/cx/cy/width/height or None."""
    for calib_path in [
        Path(exp_dir) / "stereo_intrinsics.json",          # experiment level
        Path(exp_dir).parent / "stereo_intrinsics.json",   # project level
    ]:
        if calib_path.exists():
            with open(calib_path) as f:
                return json.load(f)
    return None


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

    # ── Load MASt3R poses ────────────────────────────────────────────────────
    for f in ["poses.npy", "focals.npy", "principal_points.npy"]:
        if not (Path(MAST3R_DIR) / f).exists():
            print(f"[ERROR] Missing {f} — run extract_poses_mast3r.py first.")
            sys.exit(1)

    poses  = np.load(os.path.join(MAST3R_DIR, "poses.npy"))       # [N, 4, 4] c2w
    focals = np.load(os.path.join(MAST3R_DIR, "focals.npy")).flatten()
    pp     = np.load(os.path.join(MAST3R_DIR, "principal_points.npy"))
    N      = poses.shape[0]
    print(f"Loaded {N} camera poses from MASt3R")

    # ── MASt3R internal resolution (for intrinsics scaling) ─────────────────
    shape_path = Path(MAST3R_DIR) / "mast3r_img_shape.npy"
    if shape_path.exists():
        mast3r_shape = np.load(str(shape_path))
        mast3r_H, mast3r_W = int(mast3r_shape[0]), int(mast3r_shape[1])
        print(f"MASt3R internal resolution: {mast3r_W}x{mast3r_H}")
    else:
        mast3r_H = mast3r_W = None
        print(f"[WARN] mast3r_img_shape.npy not found — no intrinsics scaling")

    # ── Decide intrinsics source (follows depth_source) ─────────────────────
    use_oakd_intrinsics = depth_source in ("stereo", "fused")
    oakd_calib = None

    if use_oakd_intrinsics:
        oakd_calib = load_oakd_intrinsics(args.exp_dir)
        if oakd_calib is None:
            print(f"[ERROR] depth_source='{depth_source}' requires stereo_intrinsics.json")
            print(f"        The OAK-D capture script should save this file.")
            sys.exit(1)
        print(f"Intrinsics: OAK-D calibration  (fx={oakd_calib['fx']:.1f} "
              f"fy={oakd_calib['fy']:.1f} cx={oakd_calib['cx']:.1f} "
              f"cy={oakd_calib['cy']:.1f})")
    else:
        print(f"Intrinsics: MASt3R estimated (will scale to depth resolution)")

    # ── Collect depth maps ───────────────────────────────────────────────────
    frame_dirs = list_frame_dirs(args.exp_dir)
    if not frame_dirs:
        print(f"[ERROR] No frame bundles found — run extract_frames first.")
        sys.exit(1)

    depth_filename = {
        "da3"    : "depth_da3.npy",
        "stereo" : "depth_stereo.npy",
        "fused"  : "depth_fused.npy",
    }.get(depth_source, "depth_da3.npy")

    depth_files = []
    conf_files  = []
    for d in frame_dirs:
        depth_path = d / depth_filename
        if not depth_path.exists():
            print(f"[ERROR] Missing {depth_filename} in {d}")
            print(f"        depth_source='{depth_source}' — run the appropriate depth step first.")
            sys.exit(1)
        depth_files.append(depth_path)

        # Optional: confidence map for filtering
        conf_path = d / "conf_da3.npy"
        conf_files.append(conf_path if conf_path.exists() else None)

    print(f"Found {len(depth_files)} depth maps  (source: {depth_source})")

    if len(depth_files) != N:
        print(f"[WARN] {N} poses vs {len(depth_files)} depth maps — using min")
        n           = min(N, len(depth_files))
        poses       = poses[:n]
        focals      = focals[:n]
        pp          = pp[:n]
        depth_files = depth_files[:n]
        conf_files  = conf_files[:n]

    # ── Back-projection ──────────────────────────────────────────────────────
    all_points = []
    all_colors = []

    input_source = cfg_str(cfg, "input_source")
    image_name   = "rgb.jpg" if input_source == "video" else "mono_left.jpg"

    for i, depth_path in enumerate(depth_files):
        depth = np.load(str(depth_path)).astype(np.float32)   # (H, W)
        if depth_source == "stereo":
            depth = depth / 1000.0     # mm → m
        H, W = depth.shape
        pose = poses[i]   # [4, 4] c2w

        # Intrinsics: determined by depth_source
        if use_oakd_intrinsics:
            # stereo/fused: use OAK-D calibrated intrinsics
            scale_x = W / oakd_calib["width"]
            scale_y = H / oakd_calib["height"]
            fx = oakd_calib["fx"] * scale_x
            fy = oakd_calib["fy"] * scale_y
            cx = oakd_calib["cx"] * scale_x
            cy = oakd_calib["cy"] * scale_y
        elif mast3r_H is not None and (H != mast3r_H or W != mast3r_W):
            # da3: scale MASt3R intrinsics to depth map resolution
            scale_x = W / mast3r_W
            scale_y = H / mast3r_H
            fx = float(focals[i]) * scale_x
            fy = float(focals[i]) * scale_y
            cx = float(pp[i, 0]) * scale_x
            cy = float(pp[i, 1]) * scale_y
        else:
            # da3 + resolution matches MASt3R (no scaling needed)
            fx = fy = float(focals[i])
            cx, cy  = float(pp[i, 0]), float(pp[i, 1])

        # Optional confidence filtering
        conf_threshold = 0.3
        if conf_files[i] is not None:
            conf = np.load(str(conf_files[i])).astype(np.float32)
            if conf.shape != (H, W):
                import cv2
                conf = cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
            valid = (depth > 0) & np.isfinite(depth) & (conf > conf_threshold)
        else:
            valid = (depth > 0) & np.isfinite(depth)

        uu, vv = np.meshgrid(np.arange(W), np.arange(H))

        X_cam = (uu[valid] - cx) / fx * depth[valid]
        Y_cam = (vv[valid] - cy) / fy * depth[valid]
        Z_cam = depth[valid]

        ones      = np.ones(X_cam.shape[0])
        pts_cam   = np.stack([X_cam, Y_cam, Z_cam, ones], axis=0)
        pts_world = (pose @ pts_cam)[:3, :].T

        all_points.append(pts_world)

        # Try to load colour
        img_path = depth_path.parent / image_name
        if img_path.exists():
            import cv2
            rgb = cv2.imread(str(img_path))
            rgb = cv2.cvtColor(rgb, cv2.COLOR_BGR2RGB)
            if rgb.shape[:2] != (H, W):
                rgb = cv2.resize(rgb, (W, H))
            colors = rgb[valid].astype(np.float64) / 255.0
            all_colors.append(colors)

        print(f"  {depth_path.parent.name}: {pts_world.shape[0]:,} points"
              f"  (fx={fx:.1f} fy={fy:.1f})")

    # ── Save ─────────────────────────────────────────────────────────────────
    all_points = np.concatenate(all_points, axis=0)
    print(f"\nTotal: {all_points.shape[0]:,} points")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)

    if all_colors and len(all_colors) == len(depth_files):
        all_colors = np.concatenate(all_colors, axis=0)
        pcd.colors = o3d.utility.Vector3dVector(all_colors)
        print("  (with RGB colour)")

    o3d.io.write_point_cloud(OUTPUT_PLY, pcd)
    print(f"✅  Saved → {OUTPUT_PLY}")

    if not args.no_viewer:
        print("Opening Open3D viewer... (close window to continue)")
        o3d.visualization.draw_geometries([pcd], window_name="Dense Point Cloud")

    print(f"\nNext step:")
    print(f"  python script/evaluate_quality.py --exp_dir {args.exp_dir}")


if __name__ == "__main__":
    main()