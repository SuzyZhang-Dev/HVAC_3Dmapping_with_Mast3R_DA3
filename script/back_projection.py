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
from scipy.ndimage import median_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, cfg_str, print_config)
from geometry_utils import project_sparse_to_depth, scale_shift_align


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
    parser.add_argument("--per_frame", action="store_true",
                        help="Save per-frame point cloud slices to final_output/slices/")
    parser.add_argument("--skip_frames", type=str, default=None,
                        help="Comma-separated frame indices to skip (e.g. --skip_frames 30,31,32,37)")
    args = parser.parse_args()

    skip_set = set()
    if args.skip_frames:
        skip_set = {int(x.strip()) for x in args.skip_frames.split(",")}
        print(f"Skipping frames: {sorted(skip_set)}")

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
    }.get(depth_source, "depth_da3.npy") # fallback option to da3 depth if typo.

    conf_filename = {
        "da3": "conf_da3.npy",
        "stereo": None,
        "fused": "conf_fused.npy",
    }.get(depth_source)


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
        if conf_filename is not None:
            conf_path = d / conf_filename
            conf_files.append(conf_path if conf_path.exists() else None)
        else:
            conf_files.append(None);

    print(f"Found {len(depth_files)} depth maps  (source: {depth_source})")

    if len(depth_files) != N:
        print(f"[WARN] {N} poses vs {len(depth_files)} depth maps — using min")
        n           = min(N, len(depth_files))
        poses       = poses[:n]
        focals      = focals[:n]
        pp          = pp[:n]
        depth_files = depth_files[:n]
        conf_files  = conf_files[:n]

    # ── Scale alignment for stereo/fused depth ──────────────────────────────
    #  MASt3R poses have their own scale; stereo depth is in real-world metres.
    #  We fit z_mast3r = s * depth_stereo + t using sparse point correspondences,
    #  then apply depth_aligned = s * depth + t before back-projection.
    #  DA3 depth is relative and already consistent with MASt3R — no alignment.
    stereo_scale = None
    stereo_shift = None

    if depth_source in ("stereo", "fused"):
        sparse_ply = paths["mast3r_dir"] / "sparse_pointcloud.ply"
        if not sparse_ply.exists():
            print(f"[ERROR] depth_source='{depth_source}' requires sparse_pointcloud.ply "
                  f"for scale alignment.")
            print(f"        Re-run extract_poses_mast3r.py to generate it.")
            sys.exit(1)

        # Load sparse point cloud (reuse same parsing as evaluate_quality)
        import struct, re
        with open(str(sparse_ply), 'rb') as f:
            raw = f.read()
        # .ply files has header at the beginning, contains point counts
        # might be ascii format, then parse x,y,z
        header_end = raw.find(b'end_header\n') + len(b'end_header\n')
        header     = raw[:header_end].decode('ascii', errors='ignore')
        num_verts  = int(re.search(r'element vertex (\d+)', header).group(1))
        if 'format ascii' in header:
            lines_ply  = raw[header_end:].decode('ascii').strip().split('\n')
            sparse_pts = np.array([[float(x) for x in l.split()[:3]]
                                   for l in lines_ply[:num_verts]])
        # get sparse_pts, which is a (N,3) array
        else:
            props   = re.findall(r'property (\S+) (\S+)', header)
            fmt_map = {'float':'f','uchar':'B','double':'d','int':'i','uint':'I','short':'h'}
            fmt     = '<' + ''.join(fmt_map.get(p[0], 'f') for p in props)
            sz      = struct.calcsize(fmt)
            pts_raw = [struct.unpack_from(fmt, raw, header_end + j * sz)
                       for j in range(num_verts)]
            sparse_pts = np.array(pts_raw)[:, :3].astype(float)
        print(f"Loaded {len(sparse_pts):,} sparse points for scale alignment")

        # Accumulate correspondences across all frames for a robust global fit
        # all_d_stereo = []
        # all_z_mast3r = []
        # for i, depth_path in enumerate(depth_files):
        #     depth_raw = np.load(str(depth_path)).astype(np.float32)
        #     if depth_source == "stereo":
        #         depth_raw = depth_raw / 1000.0   # mm → m
        #     H_d, W_d = depth_raw.shape

            # # MASt3R intrinsics -> scale to depth map resolution to avoid trapezoid shape dense ply
            # if mast3r_H is not None and (H_d != mast3r_H or W_d != mast3r_W):
            #     sx = W_d / mast3r_W
            #     sy = H_d / mast3r_H
            #     fx_m = float(focals[i]) * sx
            #     cx_m = float(pp[i, 0]) * sx
            #     cy_m = float(pp[i, 1]) * sy
            # else:
            #     fx_m = float(focals[i])
            #     cx_m, cy_m = float(pp[i, 0]), float(pp[i, 1])
            #
            # uv, z_sparse = project_sparse_to_depth(
            #     sparse_pts, poses[i], fx_m, cx_m, cy_m, H_d, W_d)
            # if len(z_sparse) == 0:
            #     continue
            #
            # ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W_d - 1)
            # vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H_d - 1)
            # d_vals = depth_raw[vi, ui].astype(float)
            # #valid = (d_vals > 0) & np.isfinite(d_vals) & (z_sparse > 0)
            # valid = (d_vals > 0.2) & (d_vals < 10.0) & np.isfinite(d_vals) & (z_sparse > 0)
            #
            # all_d_stereo.append(d_vals[valid])
            # all_z_mast3r.append(z_sparse[valid])

        all_d_stereo = []
        all_z_mast3r = []
        for i, depth_path in enumerate(depth_files):
            depth_raw = np.load(str(depth_path)).astype(np.float32)
            if depth_source == "stereo":
                depth_raw = depth_raw / 1000.0  # mm → m
            H_d, W_d = depth_raw.shape

            # Use OAK-D intrinsics (matches the depth producer)
            scale_x = W_d / oakd_calib["width"]
            scale_y = H_d / oakd_calib["height"]
            fx_m = oakd_calib["fx"] * scale_x
            fy_m = oakd_calib["fy"] * scale_y
            cx_m = oakd_calib["cx"] * scale_x
            cy_m = oakd_calib["cy"] * scale_y

            uv, z_sparse = project_sparse_to_depth(
                sparse_pts, poses[i], fx_m, cx_m, cy_m, H_d, W_d, fy=fy_m)
            if len(z_sparse) == 0:
                continue

            ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W_d - 1)
            vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H_d - 1)
            d_vals = depth_raw[vi, ui].astype(float)
            valid = (d_vals > 0.2) & (d_vals < 10.0) & np.isfinite(d_vals) & (z_sparse > 0)

            all_d_stereo.append(d_vals[valid])
            all_z_mast3r.append(z_sparse[valid])

        all_d_stereo = np.concatenate(all_d_stereo)
        all_z_mast3r = np.concatenate(all_z_mast3r)

        if len(all_d_stereo) < 10:
            print(f"[ERROR] Only {len(all_d_stereo)} sparse correspondences — "
                  f"not enough for reliable scale alignment.")
            sys.exit(1)

        # Robust fit: z_mast3r = s * d_stereo + t
        A = np.stack([all_d_stereo, np.ones_like(all_d_stereo)], axis=1)
        stereo_scale, stereo_shift = np.linalg.lstsq(A, all_z_mast3r, rcond=None)[0]
        r = np.corrcoef(all_d_stereo, all_z_mast3r)[0, 1]
        print(f"Scale alignment: s={stereo_scale:.4f}  t={stereo_shift:.4f}  "
              f"(r={r:.3f}, {len(all_d_stereo)} correspondences)")
        if r < 0.5:
            print(f"[WARN] Low correlation (r={r:.3f}) — stereo depth and MASt3R "
                  f"scale may be poorly aligned. Result quality may be low.")

    # ── Back-projection ──────────────────────────────────────────────────────
    all_points = []
    all_colors = []

    input_source = cfg_str(cfg, "input_source")
    image_name   = "rgb.jpg" if input_source == "video" else "mono_left.jpg"

    for i, depth_path in enumerate(depth_files):
        if i in skip_set:
            print(f"  {depth_path.parent.name}: SKIPPED")
            continue
        depth = np.load(str(depth_path)).astype(np.float32)   # (H, W)
        raw_valid = depth > 0
        if depth_source == "stereo":
            depth = depth / 1000.0     # mm → m
        if stereo_scale is not None:
            depth = stereo_scale * depth + stereo_shift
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

        # Confidence filtering (only when a matched conf file exists)
        conf_threshold = 0.3
        valid = raw_valid & (depth > 0) & np.isfinite(depth)
        if conf_files[i] is not None:
            conf = np.load(str(conf_files[i])).astype(np.float32)
            if conf.shape != (H, W):
                import cv2
                conf = cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
            valid = valid & (conf > conf_threshold)

        # Depth outlier filtering: reject pixels whose depth deviates too much
        # from the local median. This removes protruding objects (debris, rocks)
        # that distort the point cloud while preserving the pipe wall surface.
        depth_outlier_ratio = 0.3   # reject if |depth - median| / median > 30%
        median_kernel = 11          # neighbourhood size in pixels
        depth_for_median = np.where(valid, depth, np.nan)
        # median_filter doesn't handle nan, so replace invalid with 0 and
        # compute median only over the valid mask
        depth_filled = np.where(valid, depth, 0.0)
        local_median = median_filter(depth_filled, size=median_kernel, mode='reflect')
        # Only apply where local_median is meaningful (> 0)
        median_valid = local_median > 0
        deviation = np.abs(depth - local_median) / np.clip(local_median, 1e-6, None)
        depth_outlier_mask = median_valid & (deviation > depth_outlier_ratio)
        n_outliers = np.sum(depth_outlier_mask & valid)
        if n_outliers > 0:
            valid = valid & ~depth_outlier_mask
            print(f"    depth outlier filter: removed {n_outliers:,} pixels "
                  f"({100*n_outliers/np.sum(raw_valid):.1f}%)")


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

        # Per-frame slice output for debugging
        if args.per_frame:
            slice_dir = paths["final_dir"] / "slices"
            slice_dir.mkdir(exist_ok=True)
            pcd_slice = o3d.geometry.PointCloud()
            pcd_slice.points = o3d.utility.Vector3dVector(pts_world)
            if img_path.exists():
                pcd_slice.colors = o3d.utility.Vector3dVector(colors)
            slice_path = slice_dir / f"frame_{i:06d}.ply"
            o3d.io.write_point_cloud(str(slice_path), pcd_slice)
            print(f"    → slice saved: {slice_path.name}")

    # ── Save projected frame manifest ────────────────────────────────────────
    # Record which frame indices were actually projected (i.e. not skipped).
    # Used by stitch_multiway.py / stitch_pointclouds.py for pose-based init
    # so they query the correct poses even when --skip_frames was used.
    projected_indices = [
        i for i, _ in enumerate(depth_files) if i not in skip_set
    ]
    manifest_path = paths["final_dir"] / "projected_frames.json"
    with open(manifest_path, "w") as f:
        json.dump(projected_indices, f)
    print(f"Projected frame manifest → {manifest_path}  ({len(projected_indices)} frames)")

    # ── Save ─────────────────────────────────────────────────────────────────
    all_points = np.concatenate(all_points, axis=0)
    print(f"\nTotal: {all_points.shape[0]:,} points")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points)

    if all_colors:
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