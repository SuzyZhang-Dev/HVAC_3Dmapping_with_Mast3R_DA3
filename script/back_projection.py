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
import re
import struct
import sys
import cv2
import numpy as np
import open3d as o3d
from pathlib import Path
from scipy.ndimage import median_filter, uniform_filter, generic_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, cfg_str, print_config)
from geometry_utils import project_sparse_to_depth


# ─── Point-cloud generation knobs ────────────────────────────────────────────
# Tunable parameters that control how many points survive per-frame filtering
# and final post-processing. Lower thresholds / smaller voxels → denser cloud.
# All values were previously hard-coded inside the projection loop.

# Per-pixel depth validity range (metres).
DEPTH_MIN              = 0.5     # was: depth > 0.5
DEPTH_MAX              = 10.0    # was: depth < 10.0

# 3×3 neighbourhood validity filter: keep pixel only if ≥50% of its
# kernel-sized window is valid. Lower ratio = more points but more speckle.
VALID_NEIGH_KERNEL     = 3       # uniform_filter size
VALID_NEIGH_RATIO      = 0.5     # was: valid_ratio > 0.5

# Reject near-black rectification border pixels (gray > threshold).
BRIGHT_THRESHOLD       = 10      # was: gray > 10
BRIGHT_ERODE_KERNEL    = 3       # 3×3 erosion to kill 1-px halo

# DA3 / fused confidence gate. Lower → more pts, more noise.
CONF_THRESHOLD         = 0.3     # was: conf > 0.3

# Local median depth-outlier filter (per-frame).
MEDIAN_FILTER_SIZE     = 7       # was: median_filter(size=7)
MEDIAN_DEVIATION_RATIO = 0.3     # was: deviation > 0.3 (relative)

# Final cloud post-processing.
VOXEL_SIZE             = 0.02    # was: voxel_down_sample(voxel_size=0.02) — 2 cm
SOR_NB_NEIGHBORS       = 20      # was: nb_neighbors=20
SOR_STD_RATIO          = 3.0     # was: std_ratio=3.0
# ─────────────────────────────────────────────────────────────────────────────


def load_oakd_intrinsics(exp_dir):
    """Load OAK-D calibration. Returns dict with fx/fy/cx/cy/width/height or None."""
    for calib_path in [
        Path(exp_dir) / "stereo_intrinsics.json",
        Path(exp_dir).parent / "stereo_intrinsics.json",
    ]:
        if calib_path.exists():
            with open(calib_path) as f:
                return json.load(f)
    return None


def load_sparse_ply(ply_path):
    """Parse a PLY file and return (N,3) array of vertex positions."""
    with open(str(ply_path), "rb") as f:
        raw = f.read()
    header_end = raw.find(b"end_header\n") + len(b"end_header\n")
    header     = raw[:header_end].decode("ascii", errors="ignore")
    num_verts  = int(re.search(r"element vertex (\d+)", header).group(1))
    if "format ascii" in header:
        lines = raw[header_end:].decode("ascii").strip().split("\n")
        return np.array([[float(x) for x in l.split()[:3]]
                         for l in lines[:num_verts]])
    fmt_map = {"float": "f", "uchar": "B", "double": "d",
               "int": "i", "uint": "I", "short": "h"}
    props = re.findall(r"property (\S+) (\S+)", header)
    fmt   = "<" + "".join(fmt_map.get(p[0], "f") for p in props)
    sz    = struct.calcsize(fmt)
    pts   = [struct.unpack_from(fmt, raw, header_end + j * sz)
             for j in range(num_verts)]
    return np.array(pts)[:, :3].astype(float)


def fill_stereo_holes(depth_mm_f32, max_valid_mm, kernel=7):
    """Fill invalid stereo depth pixels using local spatial median.

    OAK-D marks invalid pixels as 0 or values > max stereo range.
    We zero out all invalid pixels and use medianBlur to fill them from
    valid neighbours; the original valid pixels are never modified.

    Returns (filled_depth_f32, n_filled).
    """
    
    valid    = (depth_mm_f32 > 0) & (depth_mm_f32 <= max_valid_mm)
    src_u16  = np.where(valid, depth_mm_f32, 0).clip(0, 65535).astype(np.uint16)
    filled   = cv2.medianBlur(src_u16, kernel).astype(np.float32)
    # Only replace pixels that were invalid AND got a non-zero fill value
    result   = np.where(valid, depth_mm_f32, filled)
    n_filled = int((~valid & (filled > 0)).sum())
    return result, n_filled


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir",   required=True)
    parser.add_argument("--no_viewer", action="store_true")
    parser.add_argument("--per_frame", action="store_true",
                        help="Save per-frame point clouds to "
                             "final_output/slices/frame_NNNNNN.ply. Required "
                             "for stitch_multiway.py's local-overlap ICP "
                             "refinement (plan F) on adjacent segment pairs. "
                             "Adds ~50-300 MB per segment depending on cloud "
                             "density; without it stitch falls back to "
                             "pose-init only.")
    parser.add_argument("--flatten_z", action="store_true",
                        help="Plan P: subtract a linear trend from the camera "
                             "Z trajectory before back-projection. Assumes "
                             "the operator walked at roughly constant height "
                             "(single-floor inspection) so the linear slope "
                             "is MASt3R reconstruction drift. Use ONLY for "
                             "single-floor captures — destroys legitimate "
                             "vertical motion (stairs, ducking, ladders).")
    parser.add_argument("--flatten_z_target", type=float, default=0.0,
                        help="Target camera Z (m) after Plan P flattening "
                             "(default 0). Each segment's Z trajectory is "
                             "centred on this value, giving consistent "
                             "camera height across all segments and a "
                             "near-zero inter-segment Z offset at stitch.")
    parser.add_argument("--skip_frames", type=str, default=None,
                        help="Comma-separated frame indices to skip (e.g. 0,24,25)")
    parser.add_argument("--max_depth", type=float, default=6.0,
                        help="Maximum stereo depth in metres (default: 6.0)")
    parser.add_argument("--use_aligned", action="store_true",
                        help="Use gravity-aligned poses/sparse cloud "
                             "(poses_aligned.npy + sparse_pointcloud_aligned.ply). "
                             "Run align_gravity.py first.")
    parser.add_argument("--tsdf", action="store_true",
                        help="Additionally fuse frames with a ScalableTSDFVolume "
                             "and write dense_mesh.ply + dense_pointcloud_tsdf.ply. "
                             "Averages out ~voxel/trunc-scale pose drift that "
                             "creates ghost shells in naive concat output.")
    parser.add_argument("--tsdf_voxel", type=float, default=0.03,
                        help="TSDF voxel edge length in metres (default: 0.03)")
    parser.add_argument("--tsdf_trunc", type=float, default=0.15,
                        help="TSDF truncation distance in metres. Should be "
                             "≥ pose drift magnitude to merge ghost layers "
                             "(default: 0.15)")
    args = parser.parse_args()

    skip_set = set()
    if args.skip_frames:
        skip_set = {int(x.strip()) for x in args.skip_frames.split(",")}
        print(f"Skipping frames: {sorted(skip_set)}")
    max_stereo_depth = args.max_depth

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "backproj")
    print_config(cfg)

    depth_source = cfg_str(cfg, "depth_source")
    OUTPUT_PLY   = str(paths["dense_ply"])
    os.makedirs(str(paths["final_dir"]), exist_ok=True)

    # ── Load MASt3R poses ────────────────────────────────────────────────────
    mast3r_dir = paths["mast3r_dir"]
    for f in ["poses.npy", "focals.npy", "principal_points.npy"]:
        if not (mast3r_dir / f).exists():
            print(f"[ERROR] Missing {f} — run extract_poses_mast3r.py first.")
            sys.exit(1)

    poses_file = "poses_aligned.npy" if args.use_aligned else "poses.npy"
    if args.use_aligned and not (mast3r_dir / poses_file).exists():
        print(f"[ERROR] --use_aligned but {poses_file} missing. "
              f"Run align_gravity.py first.")
        sys.exit(1)
    poses  = np.load(mast3r_dir / poses_file)                      # [N,4,4] c2w
    if args.use_aligned:
        print(f"Using gravity-aligned poses ({poses_file})")
    focals = np.load(mast3r_dir / "focals.npy").flatten()
    pp     = np.load(mast3r_dir / "principal_points.npy")
    N      = poses.shape[0]
    print(f"Loaded {N} camera poses from MASt3R")

    shape_path = mast3r_dir / "mast3r_img_shape.npy"
    if shape_path.exists():
        sh = np.load(str(shape_path))
        mast3r_H, mast3r_W = int(sh[0]), int(sh[1])
        print(f"MASt3R internal resolution: {mast3r_W}x{mast3r_H}")
    else:
        mast3r_H = mast3r_W = None
        print("[WARN] mast3r_img_shape.npy not found — no intrinsics scaling")

    # ── Intrinsics source ────────────────────────────────────────────────────
    use_oakd = depth_source in ("stereo", "fused")
    oakd_calib = None
    if use_oakd:
        oakd_calib = load_oakd_intrinsics(args.exp_dir)
        if oakd_calib is None:
            print(f"[ERROR] depth_source='{depth_source}' requires stereo_intrinsics.json")
            sys.exit(1)
        print(f"Intrinsics: OAK-D  (fx={oakd_calib['fx']:.1f} fy={oakd_calib['fy']:.1f} "
              f"cx={oakd_calib['cx']:.1f} cy={oakd_calib['cy']:.1f})")
    else:
        print("Intrinsics: MASt3R estimated (scaled to depth resolution)")

    # ── Collect depth maps ───────────────────────────────────────────────────
    frame_dirs = list_frame_dirs(args.exp_dir)
    if not frame_dirs:
        print("[ERROR] No frame bundles found — run extract_frames first.")
        sys.exit(1)

    depth_filename = {"da3": "depth_da3.npy", "stereo": "depth_stereo.npy",
                      "fused": "depth_fused.npy"}.get(depth_source, "depth_da3.npy")
    conf_filename  = {"da3": "conf_da3.npy", "stereo": None,
                      "fused": "conf_fused.npy"}.get(depth_source)

    depth_files, conf_files = [], []
    for d in frame_dirs:
        dp = d / depth_filename
        if not dp.exists():
            print(f"[ERROR] Missing {depth_filename} in {d}")
            sys.exit(1)
        depth_files.append(dp)
        cp = (d / conf_filename) if conf_filename else None
        conf_files.append(cp if (cp and cp.exists()) else None)

    print(f"Found {len(depth_files)} depth maps  (source: {depth_source})")

    n = min(N, len(depth_files))
    if n < N or n < len(depth_files):
        print(f"[WARN] {N} poses vs {len(depth_files)} depth maps — using min ({n})")
    poses, focals, pp = poses[:n], focals[:n], pp[:n]
    depth_files, conf_files = depth_files[:n], conf_files[:n]

    # ── Scale alignment (stereo/fused only) ─────────────────────────────────
    stereo_scale = stereo_shift = None

    if depth_source in ("stereo", "fused"):
        sparse_name = ("sparse_pointcloud_aligned.ply"
                       if args.use_aligned else "sparse_pointcloud.ply")
        sparse_ply = mast3r_dir / sparse_name
        if not sparse_ply.exists():
            print(f"[ERROR] {sparse_name} missing — "
                  f"run {'align_gravity.py' if args.use_aligned else 'extract_poses_mast3r.py'}")
            sys.exit(1)

        sparse_pts = load_sparse_ply(sparse_ply)
        print(f"Loaded {len(sparse_pts):,} sparse points for scale alignment")

        all_d, all_z = [], []
        for i, depth_path in enumerate(depth_files):
            depth_raw = np.load(str(depth_path)).astype(np.float32)
            if depth_source == "stereo":
                depth_raw = depth_raw / 1000.0
            H_d, W_d = depth_raw.shape

            # Project using MASt3R intrinsics (sparse_pts live in MASt3R frame)
            if mast3r_H is not None and (H_d != mast3r_H or W_d != mast3r_W):
                sx, sy = W_d / mast3r_W, H_d / mast3r_H
                fx_m = float(focals[i]) * sx
                fy_m = float(focals[i]) * sy
                cx_m = float(pp[i, 0]) * sx
                cy_m = float(pp[i, 1]) * sy
            else:
                fx_m = fy_m = float(focals[i])
                cx_m, cy_m = float(pp[i, 0]), float(pp[i, 1])

            uv, z_sparse = project_sparse_to_depth(
                sparse_pts, poses[i], fx_m, cx_m, cy_m, H_d, W_d, fy=fy_m)
            if len(z_sparse) == 0:
                continue

            ui = np.clip(np.round(uv[:, 0]).astype(int), 0, W_d - 1)
            vi = np.clip(np.round(uv[:, 1]).astype(int), 0, H_d - 1)

            # Keep only nearest sparse point per pixel
            pixel_idx   = vi * W_d + ui
            order       = np.argsort(z_sparse)
            _, first    = np.unique(pixel_idx[order], return_index=True)
            ui, vi      = ui[order][first], vi[order][first]
            z_sparse    = z_sparse[order][first]

            d_vals = depth_raw[vi, ui].astype(float)
            ok = (d_vals > 0.2) & (d_vals < max_stereo_depth) & np.isfinite(d_vals) & (z_sparse > 0)
            all_d.append(d_vals[ok])
            all_z.append(z_sparse[ok])

        all_d = np.concatenate(all_d)
        all_z = np.concatenate(all_z)
        if len(all_d) < 10:
            print(f"[ERROR] Only {len(all_d)} correspondences — not enough for scale alignment.")
            sys.exit(1)

        ratios   = all_z / np.clip(all_d, 1e-6, None)
        ok_ratio = (ratios > 0.3) & (ratios < 3.0)
        stereo_scale = float(np.median(ratios[ok_ratio])) if ok_ratio.sum() >= 10 else (
            np.dot(all_d, all_z) / np.dot(all_d, all_d))
        stereo_shift = 0.0
        r = np.corrcoef(all_d, all_z)[0, 1]
        print(f"Scale alignment: s={stereo_scale:.4f}  t={stereo_shift:.4f}  "
              f"(r={r:.3f}, {len(all_d):,} correspondences)")
        print(f"  stereo depth:  mean={all_d.mean():.3f}m  std={all_d.std():.3f}m")
        print(f"  MASt3R depth:  mean={all_z.mean():.3f}   std={all_z.std():.3f}")
        if r < 0.5:
            print(f"[WARN] Low correlation r={r:.3f} — result quality may be low")

        # Convert MASt3R poses → metric: divide translations by stereo_scale.
        # Output dense cloud is then in metres, and adjacent segments share a
        # common metric scale, so stitch_multiway only needs rigid alignment.
        poses_metric = poses.copy()
        poses_metric[:, :3, 3] /= stereo_scale

        # Plan P: optional linear Z-detrending. MASt3R reconstructs corridor
        # forward-motion with substantial vertical drift (e.g. several metres
        # over 30s), even though the operator walked horizontally. On
        # single-floor captures the operator's hand-held camera height is
        # effectively constant, so any linear slope in the Z trajectory is
        # reconstruction error. Subtract it here and recentre to a global
        # target, which makes adjacent segments agree on Z at the overlap
        # (eliminating the inter-segment Z stack-up after stitch).
        flatten_diag = None
        if args.flatten_z and len(poses_metric) >= 5:
            Z = poses_metric[:, 2, 3].copy()
            t = np.arange(len(Z))
            a_z, b_z = np.polyfit(t, Z, 1)
            Z_trend = a_z * t + b_z
            Z_corrected = Z - Z_trend + args.flatten_z_target
            poses_metric[:, 2, 3] = Z_corrected
            flatten_diag = {
                "applied":              True,
                "slope_m_per_frame":    float(a_z),
                "intercept_m":          float(b_z),
                "original_z_range_m":   float(Z.max() - Z.min()),
                "corrected_z_std_m":    float(Z_corrected.std()),
                "target_z_m":           float(args.flatten_z_target),
            }
            print(f"  [flatten_z] removed linear drift "
                  f"({a_z:+.4f} m/frame, total {Z.max()-Z.min():.2f} m); "
                  f"new Z std = {Z_corrected.std():.3f} m around "
                  f"{args.flatten_z_target:+.2f} m")
        elif args.flatten_z:
            print(f"  [flatten_z] skipped: only {len(poses_metric)} frames "
                  f"(need ≥5 for a stable linear fit)")

        np.save(str(mast3r_dir / "poses_metric.npy"), poses_metric)
        metric_info = {
            "mast3r_to_metric": float(1.0 / stereo_scale),
            "stereo_scale":     float(stereo_scale),
            "use_aligned":      bool(args.use_aligned),
            "n_correspondences": int(len(all_d)),
            "flatten_z":         flatten_diag,
        }
        (mast3r_dir / "metric_scale.json").write_text(
            json.dumps(metric_info, indent=2))
        print(f"Saved poses_metric.npy  (mast3r→metric factor={1/stereo_scale:.4f})")
        poses = poses_metric   # downstream back-projection uses metric poses

    # ── Back-projection ──────────────────────────────────────────────────────
    all_points, all_colors = [], []
    input_source = cfg_str(cfg, "input_source")
    image_name   = "rgb.jpg" if input_source == "video" else "mono_left.jpg"
    first_proj   = True   # for one-time diagnostics on the first projected frame

    # TSDF volume: integrates per-frame depth+RGB into a voxel SDF. Multi-frame
    # weighted averaging dilutes pose drift smaller than sdf_trunc, collapsing
    # ghost shells into a single surface.
    tsdf_vol = None
    if args.tsdf:
        tsdf_vol = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=args.tsdf_voxel,
            sdf_trunc=args.tsdf_trunc,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        print(f"TSDF: voxel={args.tsdf_voxel}m  trunc={args.tsdf_trunc}m")

    for i, depth_path in enumerate(depth_files):
        if i in skip_set:
            print(f"  frame_{i:06d}: SKIPPED")
            continue

        depth = np.load(str(depth_path)).astype(np.float32)

        # Stereo: fill invalid pixels (depth==0 or beyond stereo range) with
        # spatial median so row-based stereo artifacts don't create stripe artefacts.
        if depth_source in ("stereo", "fused"):
            #depth, n_filled = fill_stereo_holes(depth, max_stereo_depth * 1000)
            #test 01: set n_filled = 0 to disable hole filling
            n_filled = 0
        
            if first_proj and n_filled > 0:
                H0, W0 = depth.shape
                print(f"  [hole-fill] frame_{i:06d}: filled {n_filled:,} px "
                      f"({100*n_filled/(H0*W0):.1f}% of image)")

        raw_valid = depth > 0
        if depth_source == "stereo":
            depth     = depth / 1000.0
            raw_valid = raw_valid & (depth < max_stereo_depth)
        # Note: depth stays in metric units; poses were rescaled above instead.

        H, W  = depth.shape
        pose  = poses[i]

        # Intrinsics
        if use_oakd:
            sx = W / oakd_calib["width"]
            sy = H / oakd_calib["height"]
            fx = oakd_calib["fx"] * sx
            fy = oakd_calib["fy"] * sy
            cx = oakd_calib["cx"] * sx
            cy = oakd_calib["cy"] * sy
        elif mast3r_H is not None and (H != mast3r_H or W != mast3r_W):
            sx = W / mast3r_W
            sy = H / mast3r_H
            fx = float(focals[i]) * sx
            fy = float(focals[i]) * sy
            cx = float(pp[i, 0]) * sx
            cy = float(pp[i, 1]) * sy
        else:
            fx = fy = float(focals[i])
            cx, cy  = float(pp[i, 0]), float(pp[i, 1])

        #valid = raw_valid & (depth > 0) & np.isfinite(depth)
        # test 02: add neighborhood valid filtering
        valid = (depth > DEPTH_MIN) & (depth < DEPTH_MAX) & np.isfinite(depth)
        valid_ratio = uniform_filter(valid.astype(np.float32), size=VALID_NEIGH_KERNEL)
        valid = valid & (valid_ratio > VALID_NEIGH_RATIO)

        # Mask out near-black pixels (stereo rectification borders). These
        # have RGB≈0 so they produce visible black streaks in the cloud when
        # DA3 fills depth there.
        
        img_path = depth_path.parent / image_name
        rgb_bgr = cv2.imread(str(img_path)) if img_path.exists() else None
        if rgb_bgr is not None:
            if rgb_bgr.shape[:2] != (H, W):
                rgb_bgr = cv2.resize(rgb_bgr, (W, H))
            gray = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2GRAY)
            bright_mask = gray > BRIGHT_THRESHOLD
            # Erode once to kill 1-px halo around the black border
            bright_mask = cv2.erode(bright_mask.astype(np.uint8),
                                    np.ones((BRIGHT_ERODE_KERNEL, BRIGHT_ERODE_KERNEL),
                                            np.uint8), iterations=1).astype(bool)
            valid = valid & bright_mask

        # Confidence filter (DA3 / fused only)
        if conf_files[i] is not None:
            conf = np.load(str(conf_files[i])).astype(np.float32)
            if conf.shape != (H, W):
                conf = cv2.resize(conf, (W, H), interpolation=cv2.INTER_LINEAR)
            valid = valid & (conf > CONF_THRESHOLD)

        # Depth outlier filter: fast C-level median_filter. Replace invalid
        # pixels with the global valid median so zeros don't drag local
        # median down (avoids edge erosion around holes).
        sentinel = float(np.median(depth[valid])) if valid.any() else 0.0
        depth_for_med = np.where(valid, depth, sentinel).astype(np.float32)
        local_med = median_filter(depth_for_med, size=MEDIAN_FILTER_SIZE, mode="reflect")

        deviation = np.abs(depth - local_med) / np.clip(local_med, 1e-6, None)
        outlier   = (local_med > 0) & (deviation > MEDIAN_DEVIATION_RATIO)
        n_out = int(np.sum(outlier & valid))
        if n_out > 0:
            valid = valid & ~outlier

        uu, vv  = np.meshgrid(np.arange(W), np.arange(H))
        X_cam   = (uu[valid] - cx) / fx * depth[valid]
        Y_cam   = (vv[valid] - cy) / fy * depth[valid]
        Z_cam   = depth[valid]
        pts_cam = np.stack([X_cam, Y_cam, Z_cam, np.ones(X_cam.shape[0])], axis=0)
        pts_w   = (pose @ pts_cam)[:3].T
        all_points.append(pts_w)

        if rgb_bgr is not None:
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            all_colors.append(rgb[valid].astype(np.float64) / 255.0)

        # TSDF integration (separate pass — concat output above is untouched).
        if tsdf_vol is not None and rgb_bgr is not None:
            # Zero out invalid pixels so TSDF doesn't carve into unobserved
            # space. Cast to float32 metres; depth_scale=1.0 keeps units.
            depth_for_tsdf = np.where(valid, depth, 0.0).astype(np.float32)
            # Open3D expects 3-channel uint8 RGB (not BGR).
            rgb_u8 = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB).astype(np.uint8)
            rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
                o3d.geometry.Image(rgb_u8),
                o3d.geometry.Image(depth_for_tsdf),
                depth_scale=1.0,
                depth_trunc=args.max_depth,
                convert_rgb_to_intensity=False,
            )
            intrinsic = o3d.camera.PinholeCameraIntrinsic(W, H, fx, fy, cx, cy)
            # Open3D extrinsic is world→camera; our pose is camera→world.
            tsdf_vol.integrate(rgbd, intrinsic, np.linalg.inv(pose))

        print(f"  frame_{i:06d}: {pts_w.shape[0]:,} pts  "
              f"({100*pts_w.shape[0]/(H*W):.1f}% of image)")

        if args.per_frame:
            slice_dir = paths["final_dir"] / "slices"
            slice_dir.mkdir(exist_ok=True)
            pcd_s = o3d.geometry.PointCloud()
            pcd_s.points = o3d.utility.Vector3dVector(pts_w)
            if img_path.exists():
                pcd_s.colors = o3d.utility.Vector3dVector(all_colors[-1])
            o3d.io.write_point_cloud(str(slice_dir / f"frame_{i:06d}.ply"), pcd_s)

        first_proj = False

    # ── Save manifest ────────────────────────────────────────────────────────
    projected = [i for i in range(len(depth_files)) if i not in skip_set]
    manifest  = paths["final_dir"] / "projected_frames.json"
    with open(manifest, "w") as f:
        json.dump(projected, f)
    print(f"Projected frame manifest → {manifest}  ({len(projected)} frames)")

    # ── Save PLY ─────────────────────────────────────────────────────────────
    all_points = np.concatenate(all_points, axis=0)
    print(f"\nTotal: {all_points.shape[0]:,} points")

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(all_points) 
    pcd.colors = o3d.utility.Vector3dVector(np.concatenate(all_colors, axis=0))
    print("  (with RGB colour)")

    # Post-filters disabled by default: both SOR and radius filter on 9M+
    # points take many minutes. Re-enable explicitly for small clouds, or
    # downsample first.
    pcd = pcd.voxel_down_sample(voxel_size=VOXEL_SIZE)

    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=SOR_NB_NEIGHBORS,
                                            std_ratio=SOR_STD_RATIO)
    # pcd, _ = pcd.remove_radius_outlier(nb_points=5, radius=0.10)

    # Fast numpy PLY writer (open3d's write_point_cloud is slow for 9M+ pts)
    pts_np    = np.asarray(pcd.points, dtype=np.float32)
    colors_np = (np.asarray(pcd.colors) * 255).clip(0, 255).astype(np.uint8)
    n_out     = pts_np.shape[0]
    header = (
        f"ply\nformat binary_little_endian 1.0\nelement vertex {n_out}\n"
        "property float x\nproperty float y\nproperty float z\n"
        "property uchar red\nproperty uchar green\nproperty uchar blue\n"
        "end_header\n").encode()
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
                   ("r", "u1"), ("g", "u1"), ("b", "u1")])
    arr = np.empty(n_out, dtype=dt)
    arr["x"], arr["y"], arr["z"] = pts_np.T
    arr["r"], arr["g"], arr["b"] = colors_np.T
    with open(OUTPUT_PLY, "wb") as f:
        f.write(header)
        f.write(arr.tobytes())
    print(f"✅  Saved → {OUTPUT_PLY}  ({n_out:,} pts)")

    # ── TSDF extraction (mesh + point cloud) ─────────────────────────────────
    mesh_out = None
    if tsdf_vol is not None:
        mesh = tsdf_vol.extract_triangle_mesh()
        mesh.compute_vertex_normals()
        mesh_path = paths["final_dir"] / "dense_mesh.ply"
        o3d.io.write_triangle_mesh(str(mesh_path), mesh)
        print(f"✅  Saved → {mesh_path}  "
              f"({len(mesh.vertices):,} verts, {len(mesh.triangles):,} tris)")

        tsdf_pcd = tsdf_vol.extract_point_cloud()
        pcd_tsdf_path = paths["final_dir"] / "dense_pointcloud_tsdf.ply"
        o3d.io.write_point_cloud(str(pcd_tsdf_path), tsdf_pcd)
        print(f"✅  Saved → {pcd_tsdf_path}  ({len(tsdf_pcd.points):,} pts)")
        mesh_out = mesh

    if not args.no_viewer:
        print("Opening Open3D viewer... (close window to continue)")
        geoms = [pcd] if mesh_out is None else [mesh_out]
        o3d.visualization.draw_geometries(geoms, window_name="Dense Reconstruction")

    print(f"\nNext step:\n  python script/evaluate_quality.py --exp_dir {args.exp_dir}")


if __name__ == "__main__":
    main()
