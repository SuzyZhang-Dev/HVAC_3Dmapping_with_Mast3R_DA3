#!/usr/bin/env python3
"""
generate_depth_da3.py
---------------------
Run DA3 depth estimation in **multi-view** mode, feeding in:
  - MASt3R camera poses   (from extract_poses_mast3r.py)
  - OAK-D real intrinsics (from stereo_intrinsics.json, optional)

This produces spatially consistent metric depth across all frames.

Output per FrameBundle:
  frames/frame_000000/depth_da3.npy   (float32 metric depth in metres)
  frames/frame_000000/depth_da3.png   (uint8 normalised preview)
  frames/frame_000000/conf_da3.npy    (float32 confidence)

Usage:
    conda activate da3
    KMP_DUPLICATE_LIB_OK=TRUE python script/generate_depth_da3.py \
        --exp_dir data/experiments/exp_001

Options:
    --batch_size N   Max frames per DA3 call (default: all at once).
                     Reduce if you hit OOM.
    --no_poses       Skip feeding MASt3R poses to DA3 (let DA3 estimate its own).
"""

import argparse
import json
import os
import sys
import numpy as np
import torch
from pathlib import Path
from PIL import Image
import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, cfg_str, print_config)


# ── Helpers ──────────────────────────────────────────────────────────────────

def load_oakd_intrinsics(exp_dir, n_frames):
    """
    Load OAK-D calibration from <exp_dir>/stereo_intrinsics.json.
    Returns ([N, 3, 3] float32, calib_dict) or (None, None).
    """
    # 1. test experiments level
    calib_path = Path(exp_dir) / "stereo_intrinsics.json"
    # 2. project level (keep)
    if not calib_path.exists():
        calib_path = Path(exp_dir).parent / "stereo_intrinsics.json"
    # 3. if no, video from other camera except oakd
    if not calib_path.exists():
        return None, None

    with open(calib_path) as f:
        calib = json.load(f)

    K = np.array([
        [calib["fx"], 0.0,         calib["cx"]],
        [0.0,         calib["fy"], calib["cy"]],
        [0.0,         0.0,         1.0        ],
    ], dtype=np.float32)
    return np.stack([K] * n_frames), calib


def load_mast3r_poses(mast3r_dir, n_frames):
    """
    Load MASt3R poses and convert to DA3's expected format.

    MASt3R outputs poses as [N, 4, 4] cam-to-world (c2w).
    DA3 expects extrinsics as [N, 4, 4] world-to-camera (w2c).

    Returns [N, 4, 4] float32 w2c or None.
    """
    poses_path = Path(mast3r_dir) / "poses.npy"
    if not poses_path.exists():
        return None

    poses_c2w = np.load(str(poses_path)).astype(np.float32)  # [N, 4, 4]

    if poses_c2w.shape[0] < n_frames:
        print(f"[WARN] MASt3R has {poses_c2w.shape[0]} poses but {n_frames} frames")

    n = min(poses_c2w.shape[0], n_frames)
    poses_c2w = poses_c2w[:n]

    # Invert c2w → w2c
    poses_w2c = np.zeros_like(poses_c2w)
    for i in range(n):
        poses_w2c[i] = np.linalg.inv(poses_c2w[i])

    return poses_w2c


def run_multiview(model, image_paths, intrinsics_array, extrinsics_array,
                  batch_size=None):
    """
    Run DA3 multi-view inference.

    Args:
        model:             DA3 model
        image_paths:       list of Path objects
        intrinsics_array:  [N, 3, 3] or None
        extrinsics_array:  [N, 4, 4] w2c or None
        batch_size:        int or None (None = all at once)

    Returns (depths, confidences) as numpy arrays [N, H, W].
    """
    all_paths = [str(p) for p in image_paths]
    n = len(all_paths)

    def _infer(paths, ixt, ext):
        kwargs = dict(image=paths)
        if ixt is not None:
            kwargs["intrinsics"] = ixt
        if ext is not None:
            kwargs["extrinsics"] = ext
        pred = model.inference(**kwargs)
        return pred.depth, pred.conf

    # ── Single batch (best cross-view consistency) ───────────────────────
    if batch_size is None or batch_size >= n:
        print(f"  Multi-view inference: {n} frames in one batch...")
        depths, confs = _infer(all_paths, intrinsics_array, extrinsics_array)
        return depths, confs

    # ── Chunked batches ──────────────────────────────────────────────────
    print(f"  Multi-view inference: {n} frames in batches of {batch_size}...")
    depths_list = [None] * n
    confs_list  = [None] * n

    for start in range(0, n, batch_size):
        end = min(start + batch_size, n)
        b_paths = all_paths[start:end]
        b_ixt   = intrinsics_array[start:end] if intrinsics_array is not None else None
        b_ext   = extrinsics_array[start:end] if extrinsics_array is not None else None

        print(f"    Batch [{start}:{end}]  ({end - start} frames)")
        d, c = _infer(b_paths, b_ixt, b_ext)

        for j, idx in enumerate(range(start, end)):
            depths_list[idx] = d[j]
            confs_list[idx]  = c[j]

    return np.stack(depths_list), np.stack(confs_list)


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir",    required=True)
    parser.add_argument("--batch_size", type=int, default=None,
                        help="Max frames per call (default: all at once)")
    parser.add_argument("--no_poses",   action="store_true",
                        help="Don't feed MASt3R poses to DA3")
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "da3")
    print_config(cfg)

    input_source = cfg_str(cfg, "input_source")
    image_name   = "rgb.jpg" if input_source == "video" else "mono_left.jpg"

    MODEL_MAP = {
        "DA3-SMALL": "depth-anything/DA3-SMALL",
        "DA3-BASE":  "depth-anything/DA3-BASE",
        "DA3-LARGE": "depth-anything/DA3-LARGE",
    }
    model_key = cfg_str(cfg, "da3_model")
    MODEL_DIR = MODEL_MAP.get(model_key, model_key)

    # ── Collect frame bundles ────────────────────────────────────────────
    frame_dirs = list_frame_dirs(args.exp_dir)
    if not frame_dirs:
        print(f"[ERROR] No frame bundles found in {paths['frames_dir']}")
        print(f"        Run extract_frames_from_video.py first.")
        sys.exit(1)

    image_paths = []
    for d in frame_dirs:
        img = d / image_name
        if not img.exists():
            print(f"[ERROR] Missing {image_name} in {d}")
            print(f"        Expected input_source='{input_source}' → '{image_name}'")
            sys.exit(1)
        image_paths.append(img)

    n_frames = len(image_paths)
    print(f"Found {n_frames} frames  (input_source={input_source})")

    # ── Load OAK-D intrinsics ────────────────────────────────────────────
    # intrinsics_array, calib = load_oakd_intrinsics(args.exp_dir, n_frames)
    # if calib is not None:
    #     print(f"✓ OAK-D intrinsics: "
    #           f"fx={calib['fx']:.1f}  fy={calib['fy']:.1f}  "
    #           f"cx={calib['cx']:.1f}  cy={calib['cy']:.1f}  "
    #           f"({calib['width']}×{calib['height']})")
    # else:
    #     print("No stereo_intrinsics.json — DA3 will estimate intrinsics")

    # ── Load intrinsics ────────────────────────────────────────────────────
    #  Priority: OAK-D calibration > MASt3R estimated > None
    intrinsics_array, calib = load_oakd_intrinsics(args.exp_dir, n_frames)
    if calib is not None:
        print(f"✓ OAK-D intrinsics: "
              f"fx={calib['fx']:.1f}  fy={calib['fy']:.1f}  "
              f"cx={calib['cx']:.1f}  cy={calib['cy']:.1f}  "
              f"({calib['width']}×{calib['height']})")
    else:
        # Fallback: build K from MASt3R focal/principal_points
        focals_path = paths["mast3r_dir"] / "focals.npy"
        pp_path = paths["mast3r_dir"] / "principal_points.npy"
        shape_path = paths["mast3r_dir"] / "mast3r_img_shape.npy"
        if focals_path.exists() and pp_path.exists():
            focals = np.load(str(focals_path)).flatten().astype(np.float32)
            pp = np.load(str(pp_path)).astype(np.float32)

            # MASt3R intrinsics are at its internal resolution — scale to
            # original image resolution so they match the images DA3 receives.
            scale_x, scale_y = 1.0, 1.0
            if shape_path.exists():
                mast3r_shape = np.load(str(shape_path))
                mast3r_H, mast3r_W = int(mast3r_shape[0]), int(mast3r_shape[1])
                first_img = cv2.imread(str(image_paths[0]))
                orig_H, orig_W = first_img.shape[:2]
                scale_x = orig_W / mast3r_W
                scale_y = orig_H / mast3r_H
                print(f"  Intrinsics scale: MASt3R {mast3r_W}x{mast3r_H} "
                      f"-> original {orig_W}x{orig_H}  "
                      f"(sx={scale_x:.2f}, sy={scale_y:.2f})")

            n = min(len(focals), n_frames)
            K_list = []
            for i in range(n):
                K_list.append(np.array([
                    [focals[i] * scale_x, 0.0, pp[i, 0] * scale_x],
                    [0.0, focals[i] * scale_y, pp[i, 1] * scale_y],
                    [0.0, 0.0, 1.0],
                ], dtype=np.float32))
            intrinsics_array = np.stack(K_list)
            print(f"✓ MASt3R intrinsics (scaled): "
                  f"fx={focals[0] * scale_x:.1f}  fy={focals[0] * scale_y:.1f}  "
                  f"cx={pp[0, 0] * scale_x:.1f}  cy={pp[0, 1] * scale_y:.1f}  "
                  f"({n} frames)")

        else:
            print("No intrinsics available — DA3 will estimate intrinsics")



    # ── Load MASt3R poses ────────────────────────────────────────────────
    extrinsics_array = None
    if not args.no_poses:
        extrinsics_array = load_mast3r_poses(paths["mast3r_dir"], n_frames)
        if extrinsics_array is not None:
            print(f"✓ MASt3R poses loaded: {extrinsics_array.shape}")
        else:
            print("No MASt3R poses found — DA3 will estimate poses")
    else:
        print("--no_poses flag set — DA3 will estimate poses")

    # ── Device ───────────────────────────────────────────────────────────
    device = ("cuda" if torch.cuda.is_available() else
              "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ───────────────────────────────────────────────────────
    from depth_anything_3.api import DepthAnything3
    print(f"Loading DA3 model: {MODEL_DIR}")
    model = DepthAnything3.from_pretrained(MODEL_DIR)
    model = model.to(device=device, dtype=torch.float32)

    # ── Multi-view inference ─────────────────────────────────────────────
    print(f"\nRunning multi-view depth estimation...")
    depths, confidences = run_multiview(
        model, image_paths, intrinsics_array, extrinsics_array,
        batch_size=args.batch_size,
    )

    # ── Save per-frame results ───────────────────────────────────────────
    print(f"\nSaving results...")
    for i, bundle_dir in enumerate(frame_dirs):
        if i >= depths.shape[0]:
            break

        depth = depths[i]   # (H_proc, W_proc)
        conf  = confidences[i]

        # Resize to original image resolution
        rgb = cv2.imread(str(image_paths[i]))
        h_orig, w_orig = rgb.shape[:2]
        depth_resized = cv2.resize(depth, (w_orig, h_orig),
                                   interpolation=cv2.INTER_LINEAR)
        conf_resized  = cv2.resize(conf, (w_orig, h_orig),
                                   interpolation=cv2.INTER_LINEAR)

        print(f"  [{i+1:03d}/{n_frames}] {bundle_dir.name}  "
              f"shape={depth_resized.shape}  "
              f"min={depth_resized.min():.3f}m  max={depth_resized.max():.3f}m")

        np.save(str(bundle_dir / "depth_da3.npy"), depth_resized)
        np.save(str(bundle_dir / "conf_da3.npy"),  conf_resized)

        # Normalised PNG for visual inspection
        d_norm = (depth_resized - depth_resized.min()) / \
                 (depth_resized.max() - depth_resized.min() + 1e-8)
        Image.fromarray((d_norm * 255).astype(np.uint8)).save(
            str(bundle_dir / "depth_da3.png"))

    print(f"\n✅  Multi-view depth estimation complete")
    print(f"    {n_frames} × depth_da3.npy   (float32, metric depth in metres)")
    print(f"    {n_frames} × conf_da3.npy    (float32, confidence)")
    print(f"    {n_frames} × depth_da3.png   (uint8 preview)")
    print(f"\nNext step(for stereo camera capture):")
    print(f"  python script/fuse_stereo_da3.py --exp_dir {args.exp_dir}")


if __name__ == "__main__":
    main()