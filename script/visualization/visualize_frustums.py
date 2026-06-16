#!/usr/bin/env python3
"""
visualize_frustums.py
---------------------
Overlay camera frustums on the dense point cloud to visualize the capture
trajectory — same style as MASt3R / DUSt3R demos.

Each frustum:
  - Apex   = camera position (pose translation)
  - Cone   = camera orientation (pose rotation)
  - Colour = frame index (viridis gradient: early=purple, late=yellow)

Usage:
    python script/visualization/visualize_frustums.py --exp_dir data/experiments/exp_001
    python script/visualization/visualize_frustums.py --exp_dir <dir> --show_trajectory
    python script/visualization/visualize_frustums.py --exp_dir <dir> --frustum_scale 0.08
"""

import argparse
import sys
import numpy as np
import open3d as o3d
import matplotlib.cm as cm
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exp_config import get_paths


def make_frustum(pose_c2w, scale=0.15, aspect=4/3):
    """Build a 5-vertex camera frustum as an Open3D LineSet.

    pose_c2w : (4,4) camera-to-world matrix
    scale    : frustum size (metres); tune so frustums are visible but not
               larger than the scene
    aspect   : image aspect ratio (4/3 matches OAK-D)
    """
    # 5 vertices in camera coordinates: apex + 4 image-plane corners
    w = scale * aspect / 2
    h = scale / 2
    d = scale
    verts_cam = np.array([
        [0,  0, 0],   # 0: apex (camera centre)
        [-w, -h, d],  # 1: bottom-left
        [ w, -h, d],  # 2: bottom-right
        [ w,  h, d],  # 3: top-right
        [-w,  h, d],  # 4: top-left
    ])

    # Transform to world frame
    verts_h = np.hstack([verts_cam, np.ones((5, 1))])
    verts_w = (pose_c2w @ verts_h.T).T[:, :3]

    # 8 edges: 4 apex-to-corner + 4 around the image plane rectangle
    lines = [
        [0, 1], [0, 2], [0, 3], [0, 4],
        [1, 2], [2, 3], [3, 4], [4, 1],
    ]
    ls = o3d.geometry.LineSet()
    ls.points = o3d.utility.Vector3dVector(verts_w)
    ls.lines  = o3d.utility.Vector2iVector(lines)
    return ls


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--frustum_scale", type=float, default=0.15,
                    help="Frustum size in metres (default 0.15)")
    ap.add_argument("--show_trajectory", action="store_true",
                    help="Draw a red line connecting consecutive camera centres")
    ap.add_argument("--cloud", choices=["dense", "sparse"], default="dense",
                    help="Which point cloud to load as background (default: dense)")
    ap.add_argument("--pose", choices=["auto", "metric", "aligned", "raw"], default="auto",
                    help="Which pose file to use. 'auto' picks the most processed available "
                         "(metric > aligned > raw) so visualization matches the dense cloud.")
    ap.add_argument("--ghost", action="store_true",
                    help="Add a second 'ghost' copy of the trajectory floating above the "
                         "ceiling, so the frustums are visible from a top-down view "
                         "without removing the cloud.")
    ap.add_argument("--ghost_offset", type=float, default=0.5,
                    help="Vertical offset (m) of the ghost trajectory above the ceiling "
                         "(default 0.5).")
    ap.add_argument("--invert_ghost", action="store_true",
                    help="Place the ghost trajectory in the -Z direction instead of +Z "
                         "(use if gravity alignment was inverted for this session).")
    args = ap.parse_args()

    paths = get_paths(args.exp_dir)
    mast3r_dir = paths["mast3r_dir"]

    # ── Load poses ────────────────────────────────────────────────────────────
    # Default: pick the most processed available, to match the dense cloud's frame.
    # back_projection.py uses poses_metric → cloud is in metric+aligned frame.
    candidates = {
        "metric":  mast3r_dir / "poses_metric.npy",
        "aligned": mast3r_dir / "poses_aligned.npy",
        "raw":     mast3r_dir / "poses.npy",
    }
    if args.pose == "auto":
        for name in ("metric", "aligned", "raw"):
            if candidates[name].exists():
                pose_file = candidates[name]
                chosen = name
                break
        else:
            print("[ERROR] No pose file found — run extract_poses_mast3r.py first.")
            sys.exit(1)
    else:
        pose_file = candidates[args.pose]
        chosen = args.pose
        if not pose_file.exists():
            print(f"[ERROR] {pose_file} not found.")
            sys.exit(1)
    poses = np.load(pose_file)
    print(f"Loaded {len(poses)} poses from {pose_file.name}  (mode: {chosen})")

    # ── Load point cloud ──────────────────────────────────────────────────────
    pcd_path = paths["dense_ply"] if args.cloud == "dense" else paths["sparse_ply"]
    if not pcd_path.exists():
        print(f"[ERROR] {pcd_path} not found — "
              f"run {'back_projection.py' if args.cloud == 'dense' else 'extract_poses_mast3r.py'} first.")
        sys.exit(1)
    pcd = o3d.io.read_point_cloud(str(pcd_path))
    print(f"Loaded {len(pcd.points):,} points from {pcd_path.name}")

    # ── Build frustums with rainbow colour gradient ───────────────────────────
    frustums = []
    cmap = cm.get_cmap("viridis")
    n = max(len(poses) - 1, 1)
    for i, pose in enumerate(poses):
        f = make_frustum(pose, scale=args.frustum_scale)
        color = cmap(i / n)[:3]
        f.paint_uniform_color(color)
        frustums.append(f)

    geoms = [pcd] + frustums

    # ── Optional trajectory line ──────────────────────────────────────────────
    if args.show_trajectory:
        centers = poses[:, :3, 3]
        traj_lines = [[i, i + 1] for i in range(len(centers) - 1)]
        traj = o3d.geometry.LineSet()
        traj.points = o3d.utility.Vector3dVector(centers)
        traj.lines  = o3d.utility.Vector2iVector(traj_lines)
        traj.paint_uniform_color([1.0, 0.2, 0.2])
        geoms.append(traj)

    # ── Optional ghost trajectory (floating above ceiling) ────────────────────
    # Duplicates the frustums + trajectory and translates them upward by
    # (ceiling_Z + ghost_offset) so they hover above the cloud and are visible
    # from a top-down view, while the original copy stays inside the corridor.
    if args.ghost:
        cloud_pts = np.asarray(pcd.points)
        if args.invert_ghost:
            # Floor side: use cloud Z-min as "ceiling" target
            target_z = float(cloud_pts[:, 2].min())
            camera_z = float(poses[:, 2, 3].min())
            dz = (target_z - camera_z) - args.ghost_offset
            print(f"Ghost trajectory (inverted, -Z): dz={dz:+.2f}m "
                  f"(target_z={target_z:.2f}, cam_z_min={camera_z:.2f})")
        else:
            target_z = float(cloud_pts[:, 2].max())
            camera_z = float(poses[:, 2, 3].max())
            dz = (target_z - camera_z) + args.ghost_offset
            print(f"Ghost trajectory (+Z): dz={dz:+.2f}m "
                  f"(target_z={target_z:.2f}, cam_z_max={camera_z:.2f})")

        offset_vec = np.array([0.0, 0.0, dz])

        # Ghost frustums: same colours, translated up
        for i, pose in enumerate(poses):
            ghost_pose = pose.copy()
            ghost_pose[:3, 3] += offset_vec
            gf = make_frustum(ghost_pose, scale=args.frustum_scale)
            color = cmap(i / n)[:3]
            gf.paint_uniform_color(color)
            geoms.append(gf)

        # Ghost trajectory line
        if args.show_trajectory:
            ghost_centers = poses[:, :3, 3] + offset_vec
            ghost_traj = o3d.geometry.LineSet()
            ghost_traj.points = o3d.utility.Vector3dVector(ghost_centers)
            ghost_traj.lines  = o3d.utility.Vector2iVector(traj_lines)
            ghost_traj.paint_uniform_color([1.0, 0.2, 0.2])
            geoms.append(ghost_traj)

    # ── Show ──────────────────────────────────────────────────────────────────
    print("Opening Open3D viewer (Z-up convention)...")
    print("  Hotkeys: R = reset view, P = screenshot, mouse-drag = rotate")

    # Pass up / front / lookat directly so the initial view is Z-up.
    # (Without these, Open3D defaults to Y-up, which makes our Z-aligned
    #  data appear sideways.)
    cloud_center = np.asarray(pcd.points).mean(axis=0).tolist()
    o3d.visualization.draw_geometries(
        geoms,
        window_name=f"{Path(args.exp_dir).name} — cloud + camera trajectory",
        front=[0.0, -1.0, 0.3],   # look from +Y slightly above
        lookat=cloud_center,
        up=[0.0, 0.0, 1.0],       # world Z is up
        zoom=0.6,
    )


if __name__ == "__main__":
    main()
