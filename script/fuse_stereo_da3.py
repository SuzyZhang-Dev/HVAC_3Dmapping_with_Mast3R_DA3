#!/usr/bin/env python3
"""
fuse_stereo_da3.py
------------------
Fuse stereo depth (metric, has holes) with DA3 depth (dense, possibly biased).

Per-frame strategy:
  1. Compute stereo valid mask (in-range + neighborhood-valid).
  2. Fit affine transform DA3 → stereo on overlap pixels (robust percentile fit).
  3. Apply to all DA3 pixels → DA3_aligned (now metric-aligned to stereo).
  4. Fuse:
       - stereo valid            → stereo (geometrically trusted)
       - stereo invalid & DA3 OK → DA3_aligned (fill holes)
       - otherwise               → 0
  5. Save depth_fused.npy  (float32, metres)

Usage:
  python script/fuse_stereo_da3.py --exp_dir /path/to/exp
"""

import argparse
import json
import sys
import numpy as np
import cv2
from pathlib import Path
from scipy.ndimage import uniform_filter

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import get_paths, list_frame_dirs


def stereo_valid_mask(depth_m, min_d, max_d, nbhd_window, nbhd_thr):
    """Boolean mask: in-range + neighborhood valid ratio > thr."""
    valid = (depth_m > min_d) & (depth_m < max_d) & np.isfinite(depth_m)
    if nbhd_window > 1:
        ratio = uniform_filter(valid.astype(np.float32), size=nbhd_window)
        valid = valid & (ratio > nbhd_thr)
    return valid


def fit_affine_percentile(x, y, p_lo=5, p_hi=95):
    """
    Robust affine fit y ≈ a*x + b by least squares on the central percentile.
    Returns (a, b) or (None, None) on failure.
    """
    if len(x) < 50:
        return None, None
    # Filter to middle percentile band of y to kill outliers
    lo, hi = np.percentile(y, [p_lo, p_hi])
    keep   = (y >= lo) & (y <= hi)
    if keep.sum() < 50:
        return None, None
    xk, yk = x[keep], y[keep]
    A = np.stack([xk, np.ones_like(xk)], axis=1)
    sol, *_ = np.linalg.lstsq(A, yk, rcond=None)
    a, b = float(sol[0]), float(sol[1])
    return a, b


def fuse_one_frame(
    stereo_mm, da3_m, conf,
    min_d, max_d, nbhd_window, nbhd_thr, conf_thr,
):
    """Return (depth_fused, stats_dict)."""
    stereo_m = stereo_mm.astype(np.float32) / 1000.0
    da3_m    = da3_m.astype(np.float32)

    stereo_ok = stereo_valid_mask(stereo_m, min_d, max_d, nbhd_window, nbhd_thr)
    da3_ok    = (da3_m > 0) & np.isfinite(da3_m)
    if conf is not None:
        da3_ok = da3_ok & (conf > conf_thr)

    # Fit DA3 → stereo on overlap
    overlap = stereo_ok & da3_ok
    a, b = fit_affine_percentile(da3_m[overlap], stereo_m[overlap])
    if a is None or a <= 0:
        # Fallback: median ratio
        ratios = stereo_m[overlap] / np.clip(da3_m[overlap], 1e-6, None)
        a = float(np.median(ratios)) if len(ratios) else 1.0
        b = 0.0
        fit_mode = "median"
    else:
        fit_mode = "lstsq"

    da3_aligned = a * da3_m + b

    # Residual check on overlap after alignment
    if overlap.any():
        resid = np.abs(da3_aligned[overlap] - stereo_m[overlap])
        resid_median = float(np.median(resid))
    else:
        resid_median = np.nan

    # Compose fused
    fused = np.zeros_like(stereo_m)
    fused[stereo_ok]              = stereo_m[stereo_ok]
    fill_mask                     = ~stereo_ok & da3_ok
    fused[fill_mask]              = da3_aligned[fill_mask]

    stats = {
        "scale_a":        a,
        "shift_b":        b,
        "fit_mode":       fit_mode,
        "overlap_px":     int(overlap.sum()),
        "stereo_px":      int(stereo_ok.sum()),
        "da3_fill_px":    int(fill_mask.sum()),
        "total_valid_px": int((fused > 0).sum()),
        "img_px":         int(stereo_m.size),
        "resid_median_m": resid_median,
    }
    return fused, stats


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    parser.add_argument("--min_depth",   type=float, default=0.3)
    parser.add_argument("--max_depth",   type=float, default=4.0)
    parser.add_argument("--nbhd_window", type=int,   default=5)
    parser.add_argument("--nbhd_thr",    type=float, default=0.7)
    parser.add_argument("--conf_thr",    type=float, default=0.3)
    args = parser.parse_args()

    frame_dirs = list_frame_dirs(args.exp_dir)
    if not frame_dirs:
        print(f"[ERROR] No frame dirs in {args.exp_dir}")
        sys.exit(1)

    print(f"Fusing {len(frame_dirs)} frames ...")
    print(f"  stereo valid: {args.min_depth}-{args.max_depth}m, "
          f"nbhd window={args.nbhd_window}, ratio>{args.nbhd_thr}")
    print(f"  DA3 conf > {args.conf_thr}")

    all_stats = []
    n_ok = n_skip = 0

    for i, d in enumerate(frame_dirs):
        stereo_path = d / "depth_stereo.npy"
        da3_path    = d / "depth_da3.npy"
        conf_path   = d / "conf_da3.npy"

        if not stereo_path.exists() or not da3_path.exists():
            print(f"  [SKIP] {d.name}: missing depth")
            n_skip += 1
            continue

        stereo_mm = np.load(stereo_path).astype(np.float32)
        da3_m     = np.load(da3_path).astype(np.float32)
        conf      = np.load(conf_path).astype(np.float32) if conf_path.exists() else None

        # Resize if shapes mismatch (DA3 could have been computed at different res)
        if da3_m.shape != stereo_mm.shape:
            da3_m = cv2.resize(da3_m, (stereo_mm.shape[1], stereo_mm.shape[0]),
                               interpolation=cv2.INTER_LINEAR)
            if conf is not None:
                conf = cv2.resize(conf, (stereo_mm.shape[1], stereo_mm.shape[0]),
                                  interpolation=cv2.INTER_LINEAR)

        fused, stats = fuse_one_frame(
            stereo_mm, da3_m, conf,
            args.min_depth, args.max_depth,
            args.nbhd_window, args.nbhd_thr, args.conf_thr,
        )

        np.save(d / "depth_fused.npy", fused.astype(np.float32))

        pct_stereo = 100 * stats["stereo_px"]   / stats["img_px"]
        pct_fill   = 100 * stats["da3_fill_px"] / stats["img_px"]
        pct_total  = 100 * stats["total_valid_px"] / stats["img_px"]
        print(f"  {d.name}: s={stats['scale_a']:.3f}  b={stats['shift_b']:+.3f}  "
              f"({stats['fit_mode']}, resid={stats['resid_median_m']:.3f}m)  "
              f"stereo={pct_stereo:.1f}% +fill={pct_fill:.1f}% = {pct_total:.1f}%")

        stats["frame"] = d.name
        all_stats.append(stats)
        n_ok += 1

    # Summary
    print(f"\nDone: {n_ok} fused, {n_skip} skipped")
    if all_stats:
        scales = [s["scale_a"] for s in all_stats]
        resids = [s["resid_median_m"] for s in all_stats if np.isfinite(s["resid_median_m"])]
        fills  = [100 * s["da3_fill_px"] / s["img_px"] for s in all_stats]
        print(f"  scale a : median={np.median(scales):.3f}  "
              f"range=[{min(scales):.3f}, {max(scales):.3f}]")
        if resids:
            print(f"  residual: median={np.median(resids):.3f}m  "
                  f"(after alignment, lower is better)")
        print(f"  fill %  : median={np.median(fills):.1f}%  "
              f"range=[{min(fills):.1f}%, {max(fills):.1f}%]")

    # Write manifest
    summary_path = Path(args.exp_dir) / "fusion_report.json"
    with open(summary_path, "w") as f:
        json.dump({"params": vars(args), "frames": all_stats}, f, indent=2)
    print(f"  report → {summary_path}")

    print("\nNext:")
    print(f"  python script/back_projection.py --exp_dir {args.exp_dir} "
          f"--use_aligned --max_depth 4.0")
    print("  (config.txt should have depth_source=fused)")


if __name__ == "__main__":
    main()
