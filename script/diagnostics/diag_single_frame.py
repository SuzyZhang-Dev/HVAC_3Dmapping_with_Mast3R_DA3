#!/usr/bin/env python3
"""diag_frames.py — single-frame/multi-frame stereo reprojection diagnostics

usage:
    # single frame
    python diag_frames.py <exp_dir> --frames 0

    # multiple frames (specify list)
    python diag_frames.py <exp_dir> --frames 0,4,10,20

    # range
    python diag_frames.py <exp_dir> --frames 0-43

    # all
    python diag_frames.py <exp_dir> --frames all

    # strict filtering
    python diag_frames.py <exp_dir> --frames 0-10 --strict
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from scipy.ndimage import uniform_filter


def parse_frames(spec: str, n_available: int) -> list[int]:
    if spec == "all":
        return list(range(n_available))
    out = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return sorted(i for i in out if 0 <= i < n_available)


def project_frame(exp_dir: Path, K: dict, frame_idx: int,
                  out_dir: Path, strict: bool):
    frame_dir = exp_dir / "frames" / f"frame_{frame_idx:06d}"
    depth_path = frame_dir / "depth_stereo.npy"
    if not depth_path.exists():
        return dict(frame=frame_idx, status="missing depth_stereo.npy")

    fx, fy, cx, cy = K["fx"], K["fy"], K["cx"], K["cy"]
    depth_mm = np.load(depth_path).astype(np.float32)
    depth    = depth_mm / 1000.0
    H, W     = depth.shape

    if strict:
        # narrow depth window + neighborhood valid filtering
        valid = (depth > 0.5) & (depth < 4.0) & np.isfinite(depth)
        valid_ratio = uniform_filter(valid.astype(np.float32), size=5)
        valid = valid & (valid_ratio > 0.8)
    else:
        valid = (depth > 0.3) & (depth < 6.0) & np.isfinite(depth)

    if valid.sum() == 0:
        return dict(frame=frame_idx, status="no valid depth")

    mono_path = frame_dir / "mono_left.jpg"
    gray = cv2.imread(str(mono_path), cv2.IMREAD_GRAYSCALE)
    if gray.shape != (H, W):
        gray = cv2.resize(gray, (W, H))
    col_src = np.repeat(gray[..., None], 3, axis=2)


    uu, vv = np.meshgrid(np.arange(W), np.arange(H))
    X = (uu[valid] - cx) / fx * depth[valid]
    Y = (vv[valid] - cy) / fy * depth[valid]
    Z = depth[valid]
    pts = np.stack([X, Y, Z], axis=1)
    col = col_src[valid].astype(np.float64) / 255.0

    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pts)
    pcd.colors = o3d.utility.Vector3dVector(col)

    tag = "_strict" if strict else ""
    out_path = out_dir / f"diag_frame_{frame_idx:06d}{tag}.ply"
    o3d.io.write_point_cloud(str(out_path), pcd)

    d_valid = depth[valid]
    return dict(
        frame    = frame_idx,
        status   = "OK",
        n_points = int(len(pts)),
        valid_pct= 100 * valid.mean(),
        d_min    = float(d_valid.min()),
        d_max    = float(d_valid.max()),
        d_mean   = float(d_valid.mean()),
        d_median = float(np.median(d_valid)),
        out_path = out_path,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("exp_dir", type=Path)
    ap.add_argument("--frames", default="0",
                    help="'0' | '0,4,10' | '0-43' | 'all'  (default: 0)")
    ap.add_argument("--strict", action="store_true",
                    help="strict filtering: depth 0.5-4m + neighborhood 80% valid")
    ap.add_argument("--out_dir", type=Path, default=None,
                    help="output directory (default: <exp_dir>/diag/)")
    args = ap.parse_args()

    exp_dir = args.exp_dir
    with open(exp_dir / "stereo_intrinsics.json") as f:
        K = json.load(f)

    frame_dirs = sorted((exp_dir / "frames").glob("frame_*"))
    n_total    = len(frame_dirs)
    indices    = parse_frames(args.frames, n_total)
    if not indices:
        print(f"No frames selected (available: 0-{n_total-1})")
        sys.exit(1)

    out_dir = args.out_dir or (exp_dir / "diag")
    out_dir.mkdir(exist_ok=True)

    print(f"Running on {len(indices)} frames  strict={args.strict}")
    print(f"Output: {out_dir}\n")

    results = []
    for idx in indices:
        r = project_frame(exp_dir, K, idx, out_dir, args.strict)
        results.append(r)
        if r["status"] != "OK":
            print(f"  frame_{idx:06d}: {r['status']}")
            continue
        print(f"  frame_{idx:06d}: {r['n_points']:>7,} pts  "
              f"valid={r['valid_pct']:>4.1f}%  "
              f"depth[min/med/max]={r['d_min']:.2f}/{r['d_median']:.2f}/{r['d_max']:.2f}m")

    # ── 汇总 ────────────────────────────────────────
    ok = [r for r in results if r["status"] == "OK"]
    if len(ok) >= 2:
        n_pts  = np.array([r["n_points"] for r in ok])
        v_pct  = np.array([r["valid_pct"] for r in ok])
        d_med  = np.array([r["d_median"]  for r in ok])
        print(f"\n── Summary over {len(ok)} frames ─────────────")
        print(f"  points : mean={n_pts.mean():>7,.0f}  "
              f"std={n_pts.std():>6,.0f}  "
              f"range={n_pts.min():,}-{n_pts.max():,}")
        print(f"  valid% : mean={v_pct.mean():>5.1f}  "
              f"std={v_pct.std():>4.1f}  "
              f"range={v_pct.min():.1f}-{v_pct.max():.1f}")
        print(f"  d_med  : mean={d_med.mean():>5.2f}m "
              f"std={d_med.std():>4.2f}m "
              f"range={d_med.min():.2f}-{d_med.max():.2f}m")

        # Abnormal frame detection
        if v_pct.std() > 10:
            low = [r["frame"] for r in ok if r["valid_pct"] < v_pct.mean() - v_pct.std()]
            print(f"  ⚠ frames with low valid%: {low}")
        if d_med.std() > 1.0:
            print(f"  ⚠ large depth distribution jitter (d_median std > 1m), drastic scene change or stereo instability")


if __name__ == "__main__":
    main()