#!/usr/bin/env python3
"""
read_intrinsics.py  (depthai v3 API)
------------------------------------------
Read OAK-D Lite left mono intrinsics at the resolution
matching your capture pipeline.

Run on Jetson:
    python script/read_intrinsics.py --exp_dir data/experiments/exp_001

Standalone (specify resolution manually):
    python script/read_intrinsics.py --width 640 --height 480
"""

import argparse
import json
import depthai as dai
from pathlib import Path
#from PIL import Image


def detect_resolution(exp_dir):
    """Auto-detect resolution from an existing mono_left.jpg."""
    frames_dir = Path(exp_dir) / "frames"
    if not frames_dir.exists():
        return None, None
    for d in sorted(frames_dir.iterdir()):
        img_path = d / "mono_left.jpg"
        if img_path.exists():
            img = Image.open(img_path)
            return img.size  # (width, height)
    return None, None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", default=None)
    parser.add_argument("--width",   type=int, default=None)
    parser.add_argument("--height",  type=int, default=None)
    args = parser.parse_args()

    # 1. Determine resolution
    w, h = args.width, args.height
    if w is None or h is None:
        if args.exp_dir:
            w, h = detect_resolution(args.exp_dir)
            if w and h:
                print(f"Auto-detected resolution from mono_left.jpg: {w}×{h}")
        if w is None or h is None:
            w, h = 640, 480
            print(f"Using default resolution: {w}×{h}")

    # 2. Read calibration from device (v3 API)
    with dai.Pipeline() as pipeline:
        pipeline.start()
        device = pipeline.getDefaultDevice()
        calib  = device.readCalibration()

        intrinsics = calib.getCameraIntrinsics(
            dai.CameraBoardSocket.CAM_B, w, h  # CAM_B = left mono
        )
        pipeline.stop()

    result = {
        "camera": "CAM_B (left mono)",
        "fx": intrinsics[0][0],
        "fy": intrinsics[1][1],
        "cx": intrinsics[0][2],
        "cy": intrinsics[1][2],
        "width":  w,
        "height": h,
    }

    print(json.dumps(result, indent=2))

    # 3. Save
    if args.exp_dir:
        out_path = Path(args.exp_dir) / "stereo_intrinsics.json"
        out_path.parent.mkdir(parents=True, exist_ok=True)
    else:
        out_path = Path("stereo_intrinsics.json")

    with open(out_path, "w") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()