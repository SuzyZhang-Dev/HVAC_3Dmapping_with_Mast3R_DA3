#!/usr/bin/env python3
"""
viz_depth_compare.py
--------------------
Side-by-side visualization of stereo vs DA3 depth for a single frame.

Output: <frame_dir>/compare_stereo_da3.png   containing:
  [mono_left] [stereo depth] [DA3 depth] [stereo holes (where DA3 fills in)]

Usage:
  python script/visualization/viz_depth_compare.py --exp_dir <exp> --frame 4
  python script/visualization/viz_depth_compare.py --exp_dir <exp> --all
"""

import argparse
import sys
import numpy as np
import cv2
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exp_config import get_paths, list_frame_dirs


def colorize(depth, vmin=None, vmax=None, cmap=cv2.COLORMAP_TURBO):
    """Normalise depth to 0-255 colourmap. Invalid pixels (0 or NaN) → black."""
    d = depth.astype(np.float32)
    valid = (d > 0) & np.isfinite(d)
    if vmin is None:
        vmin = np.percentile(d[valid], 2) if valid.any() else 0.0
    if vmax is None:
        vmax = np.percentile(d[valid], 98) if valid.any() else 1.0
    norm = np.clip((d - vmin) / (vmax - vmin + 1e-8), 0, 1)
    u8   = (norm * 255).astype(np.uint8)
    col  = cv2.applyColorMap(u8, cmap)
    col[~valid] = 0
    return col, vmin, vmax


def make_comparison(frame_dir: Path, out_path: Path):
    stereo_npy = frame_dir / "depth_stereo.npy"
    da3_npy    = frame_dir / "depth_da3.npy"
    mono_jpg   = frame_dir / "mono_left.jpg"

    if not stereo_npy.exists() or not da3_npy.exists():
        print(f"  [SKIP] {frame_dir.name}: missing depth files")
        return False

    stereo = np.load(stereo_npy).astype(np.float32) / 1000.0  # mm → m
    da3    = np.load(da3_npy).astype(np.float32)
    mono   = cv2.imread(str(mono_jpg)) if mono_jpg.exists() else None

    H, W = stereo.shape

    stereo_valid = (stereo > 0) & (stereo < 6.0)
    da3_valid    = (da3 > 0) & np.isfinite(da3)

    # Use common depth range for fair colour comparison
    combined = np.concatenate([stereo[stereo_valid], da3[da3_valid]])
    vmin = float(np.percentile(combined, 2))
    vmax = float(np.percentile(combined, 98))

    stereo_col, _, _ = colorize(stereo, vmin, vmax)
    da3_col,    _, _ = colorize(da3,    vmin, vmax)

    # Holes panel: white = stereo invalid but DA3 valid (DA3 adds info),
    #              red   = stereo valid but DA3 invalid (DA3 loses info),
    #              grey  = both invalid
    holes = np.zeros((H, W, 3), dtype=np.uint8)
    holes[~stereo_valid & da3_valid]   = (255, 255, 255)  # DA3 fills stereo hole
    holes[stereo_valid & ~da3_valid]   = (0, 0, 255)      # red, DA3 missing
    holes[~stereo_valid & ~da3_valid]  = (80, 80, 80)     # grey, both missing
    # stereo_valid & da3_valid → black (no fill needed)

    pct_fill = 100 * (~stereo_valid & da3_valid).sum() / (H * W)
    pct_lose = 100 * (stereo_valid & ~da3_valid).sum() / (H * W)

    # Labels
    def label(img, text):
        cv2.putText(img, text, (8, 22), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, (255, 255, 255), 2, cv2.LINE_AA)
        return img

    panels = []
    if mono is not None:
        if mono.shape[:2] != (H, W):
            mono = cv2.resize(mono, (W, H))
        panels.append(label(mono.copy(), "mono_left"))
    panels.append(label(stereo_col, f"stereo  [{vmin:.2f}-{vmax:.2f}m]"))
    panels.append(label(da3_col,    f"DA3     [{vmin:.2f}-{vmax:.2f}m]"))
    panels.append(label(holes,
                        f"holes: +{pct_fill:.1f}% filled  -{pct_lose:.1f}% lost"))

    grid = cv2.hconcat(panels)
    cv2.imwrite(str(out_path), grid)
    print(f"  {frame_dir.name}: fill={pct_fill:.1f}%  lose={pct_lose:.1f}%  -> {out_path.name}")
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    parser.add_argument("--frame", type=int, default=None,
                        help="Single frame index (e.g. 4 → frame_000004)")
    parser.add_argument("--all", action="store_true",
                        help="Generate comparison for every frame")
    args = parser.parse_args()

    if not args.all and args.frame is None:
        print("Specify --frame N or --all")
        sys.exit(1)

    frame_dirs = list_frame_dirs(args.exp_dir)
    if args.frame is not None:
        if args.frame >= len(frame_dirs):
            print(f"[ERROR] Only {len(frame_dirs)} frames, asked for {args.frame}")
            sys.exit(1)
        targets = [frame_dirs[args.frame]]
        print(f"  (list index {args.frame} → dir {targets[0].name})")
    else:
        targets = frame_dirs

    for d in targets:
        make_comparison(d, d / "compare_stereo_da3.png")

    if args.all:
        print(f"\nDone. Open each frame's compare_stereo_da3.png to inspect.")
    else:
        print(f"\nOpen: {targets[0] / 'compare_stereo_da3.png'}")


if __name__ == "__main__":
    main()
