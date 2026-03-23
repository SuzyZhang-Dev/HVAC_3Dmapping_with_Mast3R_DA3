#!/usr/bin/env python3
"""
generate_depth_da3.py
---------------------
Run DA3 depth estimation. Output goes into each FrameBundle:
  frames/frame_000000/depth_da3.npy   (float32, for back-projection)
  frames/frame_000000/depth_da3.png   (uint8, for visual inspection)

Usage:
    conda activate da3
    KMP_DUPLICATE_LIB_OK=TRUE python script/generate_depth_da3.py --exp_dir data/experiments/exp_001
"""

import argparse
import os
import sys
import numpy as np
import torch
from pathlib import Path
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, cfg_str, print_config)

DA3_ROOT = os.environ.get("DA3_ROOT", "/Users/yue/AIoTGarageProject/third_party/da3")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "da3")
    print_config(cfg)

    input_source = cfg_str(cfg, "input_source")
    image_name   = "rgb.jpg" if input_source == "video" else "mono_left.jpg"

    MODEL_MAP = {
        "DA3-SMALL": "depth-anything/DA3-SMALL",
        "DA3-BASE": "depth-anything/DA3-BASE",
        "DA3-LARGE": "depth-anything/DA3-LARGE",
    }
    model_key = cfg_str(cfg, "da3_model")
    MODEL_DIR = MODEL_MAP.get(model_key, model_key)

    # ── Collect frame bundles ────────────────────────────────────────────────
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

    print(f"Found {len(image_paths)} frames  (input_source={input_source})")

    # ── Device ───────────────────────────────────────────────────────────────
    device = ("cuda" if torch.cuda.is_available() else
              "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    # ── Load model ───────────────────────────────────────────────────────────
    from depth_anything_3.api import DepthAnything3
    print(f"Loading DA3 model: {MODEL_DIR}")
    model = DepthAnything3.from_pretrained(MODEL_DIR)
    model = model.to(device=device, dtype=torch.float32)

    # ── Run inference ────────────────────────────────────────────────────────
    print(f"\nRunning depth estimation...")
    for i, (img_path, bundle_dir) in enumerate(zip(image_paths, frame_dirs)):
        prediction = model.inference([str(img_path)])
        depth      = prediction.depth[0]   # (H, W) float, relative depth

        print(f"  [{i+1:03d}/{len(image_paths)}] {bundle_dir.name}  "
              f"shape={depth.shape}  min={depth.min():.3f}  max={depth.max():.3f}")

        # Raw depth for back-projection
        np.save(str(bundle_dir / "depth_da3.npy"), depth)

        # Normalised PNG for inspection
        d_norm = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        Image.fromarray((d_norm * 255).astype(np.uint8)).save(
            str(bundle_dir / "depth_da3.png"))

    print(f"\n✅  Depth maps saved into each frame bundle")
    print(f"    {len(image_paths)} x depth_da3.npy  (float32)")
    print(f"    {len(image_paths)} x depth_da3.png  (uint8 preview)")
    print(f"\nNext step:")
    print(f"  conda activate mast3r")
    print(f"  python script/back_projection.py --exp_dir {args.exp_dir}")


if __name__ == "__main__":
    main()