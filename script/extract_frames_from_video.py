#!/usr/bin/env python3
"""
extract_frames_from_video.py
----------------------------
Extract frames from a video into FrameBundle structure.
Each frame gets its own subdirectory: frames/frame_000000/rgb.jpg

Usage:
    python script/extract_frames_from_video.py --exp_dir data/experiments/exp_001
    python script/extract_frames_from_video.py --exp_dir data/experiments/exp_001 --fps 3
"""

import argparse
import os
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        get_frame_dir, cfg_float, cfg_int, print_config)


def blur_score(frame) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def extract_frames(video_path, output_base_dir, fps, max_frames, blur_threshold):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path}")
        return 0

    video_fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    interval     = max(1, int(video_fps / fps))

    print(f"\n{'='*50}")
    print(f"Video    : {Path(video_path).name}")
    print(f"FPS      : {video_fps:.1f}  |  Duration: {total_frames/video_fps:.1f}s")
    print(f"Sampling : every {interval} frames  (~{fps} fps output)")
    print(f"Max save : {max_frames}  |  Blur threshold: {blur_threshold}")
    print(f"{'='*50}")

    saved        = 0
    skipped_blur = 0
    frame_idx    = 0

    while saved < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            score = blur_score(frame)
            if score < blur_threshold:
                skipped_blur += 1
                print(f"  [skip] frame {frame_idx:06d}  blur={score:.1f}")
            else:
                # Create FrameBundle directory
                bundle_dir = Path(output_base_dir) / f"frame_{saved:06d}"
                bundle_dir.mkdir(parents=True, exist_ok=True)
                out_path = bundle_dir / "rgb.jpg"
                cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                print(f"  [save] frame {frame_idx:06d}  blur={score:.1f}  → frame_{saved:06d}/rgb.jpg")
                saved += 1
        frame_idx += 1

    cap.release()
    print(f"\nResult : {saved} saved, {skipped_blur} skipped (blur)")
    if saved < 10:
        print(f"  [WARN] Only {saved} frames — MASt3R needs ≥10.")
        print(f"         Try lowering extract_fps or blur_threshold in config.txt")
    return saved


def make_contact_sheet(frames_dir, out_path, cols=8, thumb=120):
    """Preview grid from all rgb.jpg files in FrameBundle directories."""
    paths = sorted(Path(frames_dir).glob("frame_*/rgb.jpg"))
    if not paths:
        return
    thumbs = []
    for p in paths:
        img  = cv2.imread(str(p))
        h, w = img.shape[:2]
        s    = thumb / max(h, w)
        r    = cv2.resize(img, (int(w * s), int(h * s)))
        r    = cv2.copyMakeBorder(r, 0, thumb - r.shape[0], 0, thumb - r.shape[1],
                                  cv2.BORDER_CONSTANT, value=(30, 30, 30))
        thumbs.append(r)
    blank = thumbs[0] * 0
    rows  = (len(thumbs) + cols - 1) // cols
    grid  = []
    for i in range(rows):
        row = thumbs[i * cols: i * cols + cols]
        row += [blank] * (cols - len(row))
        grid.append(cv2.hconcat(row))
    cv2.imwrite(out_path, cv2.vconcat(grid))
    print(f"Contact sheet → {out_path}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir",    required=True)
    parser.add_argument("--fps",        type=float, default=None)
    parser.add_argument("--max_frames", type=int,   default=None)
    parser.add_argument("--blur",       type=float, default=None)
    parser.add_argument("--no_preview", action="store_true")
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "extract")
    print_config(cfg)

    fps            = args.fps        or cfg_float(cfg, "extract_fps")
    max_frames     = args.max_frames or cfg_int(cfg,   "extract_max_frames")
    blur_threshold = args.blur       or cfg_float(cfg, "blur_threshold")

    video_source = cfg.get("video_source", "").strip()
    if not video_source:
        print("[ERROR] video_source is empty in config.txt"); sys.exit(1)

    raw_videos_dir = paths["exp_dir"].parent.parent / "raw_videos"
    candidate      = raw_videos_dir / video_source
    if candidate.exists():
        video_path = str(candidate)
    elif Path(video_source).exists():
        video_path = str(Path(video_source).resolve())
    else:
        print(f"[ERROR] Video not found: {video_source}")
        print(f"        Looked in: {raw_videos_dir}"); sys.exit(1)

    frames_dir = str(paths["frames_dir"])
    saved      = extract_frames(video_path, frames_dir, fps, max_frames, blur_threshold)

    print(f"\n{'='*50}")
    print(f"Saved {saved} frames  →  {frames_dir}/frame_NNNNNN/rgb.jpg")
    mem_est = saved * 0.15
    print(f"Memory estimate (MASt3R on MPS): ~{mem_est:.1f} GB")
    if mem_est > 14:
        print("  [WARN] May be tight on 18 GB — consider reducing extract_max_frames")
    print(f"{'='*50}")

    if not args.no_preview:
        try:
            make_contact_sheet(frames_dir,
                               os.path.join(frames_dir, "_preview.jpg"))
        except Exception as e:
            print(f"  [skip] Contact sheet: {e}")

    print(f"\nNext step:")
    print(f"  conda activate mast3r")
    print(f"  python script/extract_poses_mast3r.py --exp_dir {args.exp_dir}")


if __name__ == "__main__":
    main()