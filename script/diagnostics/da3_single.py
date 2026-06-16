#!/usr/bin/env python3
"""
da3_single.py -- run DA3 on individual frames (single-view, no poses needed).
============================================================================
Mirrors generate_depth_da3.py's inference, but takes a LIST of frame dirs and
runs DA3 on each frame's mono_left.jpg independently. Saves depth_da3.npy /
conf_da3.npy / depth_da3.png beside each image -- enough for the reliability map
(S1 conf + a depth) without running MASt3R.

Usage (conda activate da3):
  KMP_DUPLICATE_LIB_OK=TRUE python script/diagnostics/da3_single.py \
    --frame_dirs A/frames/frame_000136 B/frames/frame_000074 \
    [--model DA3-LARGE] [--image mono_left.jpg]
"""
import argparse, os
import numpy as np
import cv2
import torch
from PIL import Image

MODEL_MAP = {
    "DA3-SMALL": "depth-anything/DA3-SMALL",
    "DA3-BASE":  "depth-anything/DA3-BASE",
    "DA3-LARGE": "depth-anything/DA3-LARGE",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frame_dirs", nargs="+", required=True)
    ap.add_argument("--model", default="DA3-LARGE")
    ap.add_argument("--image", default="mono_left.jpg")
    args = ap.parse_args()

    device = ("cuda" if torch.cuda.is_available() else
              "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {device}")

    from depth_anything_3.api import DepthAnything3
    mdir = MODEL_MAP.get(args.model, args.model)
    print(f"Loading DA3 model: {mdir}")
    model = DepthAnything3.from_pretrained(mdir).to(device=device, dtype=torch.float32)

    for fd in args.frame_dirs:
        img_path = os.path.join(fd, args.image)
        if not os.path.exists(img_path):
            print(f"[SKIP] missing {img_path}")
            continue
        pred = model.inference(image=[img_path])     # single-view
        depth = np.asarray(pred.depth[0], dtype=np.float32)
        conf  = np.asarray(pred.conf[0],  dtype=np.float32)

        rgb = cv2.imread(img_path)
        h, w = rgb.shape[:2]
        depth = cv2.resize(depth, (w, h), interpolation=cv2.INTER_LINEAR)
        conf  = cv2.resize(conf,  (w, h), interpolation=cv2.INTER_LINEAR)

        np.save(os.path.join(fd, "depth_da3.npy"), depth)
        np.save(os.path.join(fd, "conf_da3.npy"),  conf)
        dn = (depth - depth.min()) / (depth.max() - depth.min() + 1e-8)
        Image.fromarray((dn * 255).astype(np.uint8)).save(os.path.join(fd, "depth_da3.png"))
        print(f"  OK {fd}  depth {depth.min():.2f}-{depth.max():.2f}m  "
              f"conf {conf.min():.1f}-{conf.max():.1f}")

    print("done.")


if __name__ == "__main__":
    main()
