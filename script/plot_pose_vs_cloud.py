#!/usr/bin/env python3
"""
plot_pose_vs_cloud.py
=====================
Top-down (X-Y) comparison figure for a reconstructed segment:
  LEFT  = camera trajectory (metric), colored by frame, start/end marked
  RIGHT = dense point cloud (top-down) with the camera path overlaid

Reads:
  <exp_dir>/mast3r_output/poses_metric.npy   (camera-to-world, metric)
  <exp_dir>/final_output/dense_pointcloud.ply

Usage:
  python plot_pose_vs_cloud.py --exp_dir .../seg_000/exp_YYYYMMDD_HHMMSS
  python plot_pose_vs_cloud.py --exp_dir <...> --out fig.png --title "my turn"
  python plot_pose_vs_cloud.py --exp_dir <...> --poses poses_aligned.npy  # override

Notes:
  - Uses poses_metric.npy by default (real metres). Pass --poses to use another
    poses file under mast3r_output/ (e.g. a raw poses.npy -- but then the scale
    is MASt3R-internal, not metres).
"""
import argparse
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_ply_xyz(path):
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii", "replace")
    n, props = 0, []
    for line in header.splitlines():
        if line.startswith("element vertex"):
            n = int(line.split()[-1])
        elif line.startswith("property") and "list" not in line:
            props.append((line.split()[1], line.split()[2]))
    npmap = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1",
             "uint8": "u1", "int": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}
    dt = np.dtype([(nm, npmap[t]) for t, nm in props])
    arr = np.frombuffer(data[end:], dtype=dt, count=n)
    return np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_dir", required=True, help="seg_*/exp_* directory")
    ap.add_argument("--poses", default="poses_metric.npy",
                    help="poses file under mast3r_output/ (default poses_metric.npy)")
    ap.add_argument("--cloud", default="final_output/dense_pointcloud.ply",
                    help="point cloud path relative to exp_dir")
    ap.add_argument("--max_pts", type=int, default=60000, help="cloud points to plot")
    ap.add_argument("--out", default=None, help="output png (default figures/<exp>_pose_vs_cloud.png)")
    ap.add_argument("--title", default=None)
    args = ap.parse_args()

    P = np.load(os.path.join(args.exp_dir, "mast3r_output", args.poses))
    C = P[:, :3, 3]
    path = float(np.sum(np.linalg.norm(np.diff(C, axis=0), axis=1)))
    xyz = load_ply_xyz(os.path.join(args.exp_dir, args.cloud))

    fig, axs = plt.subplots(1, 2, figsize=(14, 6))
    # left: trajectory top-down, colored by frame
    axs[0].scatter(C[:, 0], C[:, 1], c=np.arange(len(C)), cmap="viridis", s=32, zorder=3)
    axs[0].plot(C[:, 0], C[:, 1], "-", color="0.7", lw=1)
    axs[0].scatter(*C[0, :2], c="green", s=130, marker="o", zorder=5, label="start")
    axs[0].scatter(*C[-1, :2], c="red", s=130, marker="s", zorder=5, label="end")
    axs[0].set_title(f"Camera trajectory top-down (metric)  path={path:.2f} m")
    axs[0].set_xlabel("X (m)"); axs[0].set_ylabel("Y (m)")
    axs[0].axis("equal"); axs[0].grid(alpha=0.3); axs[0].legend(fontsize=8)
    # right: dense cloud top-down + camera path
    idx = np.random.choice(len(xyz), min(args.max_pts, len(xyz)), replace=False)
    axs[1].scatter(xyz[idx, 0], xyz[idx, 1], s=0.4, c="0.25", alpha=0.35)
    axs[1].plot(C[:, 0], C[:, 1], "-", color="red", lw=2, label="camera path")
    axs[1].set_title(f"Dense cloud top-down ({len(xyz):,} pts)")
    axs[1].set_xlabel("X (m)"); axs[1].set_ylabel("Y (m)")
    axs[1].axis("equal"); axs[1].legend()
    if args.title:
        fig.suptitle(args.title)

    if args.out is None:
        figdir = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures")
        os.makedirs(figdir, exist_ok=True)
        tag = os.path.basename(args.exp_dir)
        args.out = os.path.join(figdir, f"{tag}_pose_vs_cloud.png")
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)
    print(f"saved -> {args.out}  (path {path:.2f}m, {len(xyz):,} pts)")


if __name__ == "__main__":
    main()
