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
    python script/back_projection.py --exp_dir <exp_dir>
"""

import argparse
import json
import os
import sys
import cv2
import numpy as np
import open3d as o3d
from pathlib import Path
from scipy.ndimage import median_filter, uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, cfg_str, print_config)
from geometry_utils import project_sparse_to_depth


# ─── Point-cloud generation knobs ────────────────────────────────────────────
# Lower thresholds / smaller voxels → denser cloud.

# Per-pixel depth validity range (metres).
DEPTH_MIN              = 0.3    
DEPTH_MAX              = 10.0    

# 3×3 neighbourhood validity filter: keep pixel only if ≥50% of its
# kernel-sized window is valid. Lower ratio = more points but more speckle.
VALID_NEIGH_KERNEL     = 3       # uniform_filter size
VALID_NEIGH_RATIO      = 0.5     

# Reject near-black rectification border pixels (gray > threshold).
BRIGHT_THRESHOLD       = 10     
BRIGHT_ERODE_KERNEL    = 3       # 3×3 erosion to kill 1-px halo

# DA3 / fused confidence gate. Lower → more pts, more noise.
CONF_THRESHOLD         = 0.3     

# Local median depth-outlier filter (per-frame).
MEDIAN_FILTER_SIZE     = 7       
MEDIAN_DEVIATION_RATIO = 0.3     

# Final cloud post-processing.
VOXEL_SIZE             = 0.02
SOR_NB_NEIGHBORS       = 20
SOR_STD_RATIO          = 2.0

# TSDF fusion (only used when --tsdf is passed). trunc >= pose drift magnitude to merge ghost layers.
TSDF_VOXEL             = 0.03    # voxel edge length (m)
TSDF_TRUNC             = 0.15    # truncation distance (m)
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
    pcd = o3d.io.read_point_cloud(str(ply_path))
    return np.asarray(pcd.points)


def mast3r_intrinsics(focals_i, pp_i, mast3r_HW, H, W):
    """MASt3R intrinsics scaled to (H, W). 
    Returns (fx, fy, cx, cy).
    Focal is a relavite unit, it shows like how many pixel wide will be a 1m wide object at the distance of 1m away.
    fx : focal length in x direction, pixel width
    fy : focal length in y direction, pixel height
    Theoritically, cx = W/2 and cy = H/2, but every camera will have small drift.
    cx : principal center point in x direction
    cy : principal center point in y direction
    u = fx · X/Z + cx
    v = fy · Y/Z + cy
    """
    mast3r_H, mast3r_W = mast3r_HW
    if mast3r_H is not None and (H != mast3r_H or W != mast3r_W):
        sx, sy = W / mast3r_W, H / mast3r_H
        return (float(focals_i) * sx, float(focals_i) * sy,
                float(pp_i[0]) * sx, float(pp_i[1]) * sy)
    return (float(focals_i), float(focals_i),
            float(pp_i[0]), float(pp_i[1]))


def oakd_intrinsics(oakd_calib, H, W):
    """OAK-D calibrated intrinsics scaled to (H, W). Returns (fx, fy, cx, cy)."""
    sx, sy = W / oakd_calib["width"], H / oakd_calib["height"]
    return (oakd_calib["fx"] * sx, oakd_calib["fy"] * sy,
            oakd_calib["cx"] * sx, oakd_calib["cy"] * sy)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir",   required=True)
    parser.add_argument("--no_viewer", action="store_true")
    parser.add_argument("--per_frame", action="store_true")
    parser.add_argument("--skip_frames", type=str, default=None, help="Comma-separated frame indices to skip (e.g. 0,24,25)")
    parser.add_argument("--max_depth", type=float, default=10.0)
    parser.add_argument("--use_aligned", action="store_true", help="Use gravity-aligned poses/sparse cloud")
    parser.add_argument("--tsdf", action="store_true", help="Additionally fuse frames with a ScalableTSDFVolume and write dense_mesh.ply + dense_pointcloud_tsdf.ply.")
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

    depth_filename = {"da3": "depth_da3.npy", "stereo": "depth_stereo.npy", "fused": "depth_fused.npy"}.get(depth_source, "depth_da3.npy")
    conf_filename  = {"da3": "conf_da3.npy", "stereo": None, "fused": "conf_fused.npy"}.get(depth_source)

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
    if depth_source in ("stereo", "fused"):
        sparse_name = "sparse_pointcloud_aligned.ply" if args.use_aligned else "sparse_pointcloud.ply"
        sparse_ply = mast3r_dir / sparse_name
        if not sparse_ply.exists():
            print(f"[ERROR] {sparse_name} missing — run {'align_gravity.py' if args.use_aligned else 'extract_poses_mast3r.py'}")
            sys.exit(1)

        sparse_pts = load_sparse_ply(sparse_ply)
        print(f"Loaded {len(sparse_pts):,} sparse points for scale alignment")

        # d represents depth, z represents z-coordinate in camera frame 
        # for every MASt3R cloudpoints and output, it has self-consistency inside. But we don't know every point's location.
        # first we need to calculate each point relative depth in camera's view.
        # Even though opened shared intrinsic paras for MASt3R, the focals it used is still estimated by the model itself.
        all_d, all_z = [], []
        for i, depth_path in enumerate(depth_files):
            depth_raw = np.load(str(depth_path)).astype(np.float32)
            if depth_source == "stereo":
                # stereo camera unit is mm, convert to m.
                depth_raw = depth_raw / 1000.0
            H_d, W_d = depth_raw.shape

            # if open shared intrinsic, estimate value has an average difference about 0.1%, it still need to be re-scaled for a large amount points.
            fx_m, fy_m, cx_m, cy_m = mast3r_intrinsics(focals[i], pp[i], (mast3r_H, mast3r_W), H_d, W_d)

            uv, z_sparse = project_sparse_to_depth(sparse_pts, poses[i], fx_m, cx_m, cy_m, H_d, W_d, fy=fy_m)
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
        r = np.corrcoef(all_d, all_z)[0, 1]
        print(f"Scale alignment: s={stereo_scale:.4f}  "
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

        np.save(str(mast3r_dir / "poses_metric.npy"), poses_metric)
        metric_info = {
            "mast3r_to_metric": float(1.0 / stereo_scale),
            "stereo_scale":     float(stereo_scale),
            "use_aligned":      bool(args.use_aligned),
            "n_correspondences": int(len(all_d)),
        }
        (mast3r_dir / "metric_scale.json").write_text(
            json.dumps(metric_info, indent=2))
        print(f"Saved poses_metric.npy  (mast3r→metric factor={1/stereo_scale:.4f})")
        poses = poses_metric   # downstream back-projection uses metric poses

    # ── Back-projection ──────────────────────────────────────────────────────
    # Incremental accumulation: buffer a few frames of raw points, then fold
    # them into a running cloud and voxel-downsample, so memory stays bounded
    # even for long, dense (fused/da3 = 100% valid) sequences. Avoids holding
    # tens of millions of raw points + a giant final concatenate/SOR (the hang
    # on long ducts). Result is identical for short sequences.
    buf_pts, buf_cols = [], []
    running = o3d.geometry.PointCloud()
    FLUSH_EVERY = 25

    def flush_buffer():
        nonlocal running
        if not buf_pts:
            return
        p = o3d.geometry.PointCloud()
        p.points = o3d.utility.Vector3dVector(
            np.concatenate(buf_pts, axis=0).astype(np.float64))
        if buf_cols:
            p.colors = o3d.utility.Vector3dVector(
                np.concatenate(buf_cols, axis=0).astype(np.float64))
        buf_pts.clear(); buf_cols.clear()
        running += p
        running = running.voxel_down_sample(voxel_size=VOXEL_SIZE)

    input_source = cfg_str(cfg, "input_source")
    image_name   = "rgb.jpg" if input_source == "video" else "mono_left.jpg"

    # TSDF volume: integrates per-frame depth+RGB into a voxel SDF. 
    # Multi-frame weighted averaging dilutes pose drift smaller than sdf_trunc, collapsing ghost shells into a single surface.
    tsdf_vol = None
    if args.tsdf:
        tsdf_vol = o3d.pipelines.integration.ScalableTSDFVolume(
            voxel_length=TSDF_VOXEL,
            sdf_trunc=TSDF_TRUNC,
            color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
        )
        print(f"TSDF: voxel={TSDF_VOXEL}m  trunc={TSDF_TRUNC}m")

    for i, depth_path in enumerate(depth_files):
        if i in skip_set:
            print(f"  frame_{i:06d}: SKIPPED")
            continue

        depth = np.load(str(depth_path)).astype(np.float32)

        if depth_source == "stereo":
            depth = depth / 1000.0
        # Note: depth stays in metric units; poses were rescaled above instead.

        H, W  = depth.shape
        pose  = poses[i]

        # Intrinsics: depth_source dictates which camera model to use
        if use_oakd:
            fx, fy, cx, cy = oakd_intrinsics(oakd_calib, H, W)
        else:
            fx, fy, cx, cy = mast3r_intrinsics(
                focals[i], pp[i], (mast3r_H, mast3r_W), H, W)

        # valid = (depth > DEPTH_MIN) & (depth < DEPTH_MAX) & np.isfinite(depth)
        valid = (depth > DEPTH_MIN) & (depth < args.max_depth) & np.isfinite(depth)
        valid_ratio = uniform_filter(valid.astype(np.float32), size=VALID_NEIGH_KERNEL)
        valid = valid & (valid_ratio > VALID_NEIGH_RATIO)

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

        # Depth outlier filter: fast C-level median_filter. Replace invalid pixels with the global valid median so zeros don't drag local median down (avoids edge erosion around holes).
        sentinel = float(np.median(depth[valid])) if valid.any() else 0.0
        depth_for_med = np.where(valid, depth, sentinel).astype(np.float32)
        local_med = median_filter(depth_for_med, size=MEDIAN_FILTER_SIZE, mode="reflect")

        deviation = np.abs(depth - local_med) / np.clip(local_med, 1e-6, None)
        outlier   = (local_med > 0) & (deviation > MEDIAN_DEVIATION_RATIO)
        if (outlier & valid).any():
            valid = valid & ~outlier

        uu, vv  = np.meshgrid(np.arange(W), np.arange(H))
        X_cam   = (uu[valid] - cx) / fx * depth[valid]
        Y_cam   = (vv[valid] - cy) / fy * depth[valid]
        Z_cam   = depth[valid]
        pts_cam = np.stack([X_cam, Y_cam, Z_cam, np.ones(X_cam.shape[0])], axis=0)
        pts_w   = (pose @ pts_cam)[:3].T
        buf_pts.append(pts_w.astype(np.float32))

        cur_colors = None
        if rgb_bgr is not None:
            rgb = cv2.cvtColor(rgb_bgr, cv2.COLOR_BGR2RGB)
            cur_colors = (rgb[valid].astype(np.float32) / 255.0)
            buf_cols.append(cur_colors)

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
            if cur_colors is not None:
                pcd_s.colors = o3d.utility.Vector3dVector(cur_colors.astype(np.float64))
            o3d.io.write_point_cloud(str(slice_dir / f"frame_{i:06d}.ply"), pcd_s)

        if len(buf_pts) >= FLUSH_EVERY:
            flush_buffer()

    # ── Save manifest ────────────────────────────────────────────────────────
    projected = [i for i in range(len(depth_files)) if i not in skip_set]
    manifest  = paths["final_dir"] / "projected_frames.json"
    with open(manifest, "w") as f:
        json.dump(projected, f)
    print(f"Projected frame manifest → {manifest}  ({len(projected)} frames)")

    # ── Save PLY ─────────────────────────────────────────────────────────────
    flush_buffer()                       # fold any remaining buffered frames
    pcd = running                        # already voxel-downsampled incrementally
    print(f"\nTotal after incremental voxel downsample: {len(pcd.points):,} points")
    if len(pcd.points) == 0:
        print("[ERROR] empty cloud — nothing projected.")
        sys.exit(1)
    print("  (with RGB colour)" if pcd.has_colors() else "  (no colour)")

    pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=SOR_NB_NEIGHBORS, std_ratio=SOR_STD_RATIO)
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

    print(f"\nNext step:\n  python script/diagnostics/evaluate_quality.py --exp_dir {args.exp_dir}")
    print(f"If the final dense cloudpoint is satisfied and stitching is needed,")
    print(f"run script/stitch_multiway --session_dir <session_dir(not exp_dir)> or \n python stitch_seam.py --a <segA>/exp_* --b <segB>/exp_* [--out merged.ply] ")


if __name__ == "__main__":
    main()
