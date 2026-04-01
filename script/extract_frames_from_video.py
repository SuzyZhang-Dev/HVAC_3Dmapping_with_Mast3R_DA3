#!/usr/bin/env python3
"""
extract_frames_from_video.py
----------------------------
Extract frames from a video into FrameBundle structure.
Each frame gets its own subdirectory: frames/frame_000000/rgb.jpg

Supports two modes:
  - Fixed-rate (default): uniform sampling at `extract_fps`
  - Adaptive  (--adaptive or config adaptive_extraction=true):
    ORB feature matching drives frame density — turns and fast motion
    automatically get more frames.

Usage:
    python script/extract_frames_from_video.py --exp_dir data/experiments/exp_001
    python script/extract_frames_from_video.py --exp_dir data/experiments/exp_001 --fps 3
    python script/extract_frames_from_video.py --exp_dir data/experiments/exp_001 --adaptive
"""

import argparse
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        get_frame_dir, cfg_float, cfg_int, print_config)


def blur_score(frame) -> float:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.Laplacian(gray, cv2.CV_64F).var()

# ── ORB matching helpers ────────────────────────────────────────────────────

_orb = None
_bf  = None

def _get_orb_matcher():
    global _orb, _bf
    if _orb is None:
        _orb = cv2.ORB_create(nfeatures=1000)
        _bf  = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
    return _orb, _bf

def orb_match_count(gray_a, gray_b) -> int:
    """Return the number of good ORB matches between two grayscale images.
    if len is large, change is obvious, usually happens when camera turns."""

    orb, bf = _get_orb_matcher()
    kp_a, des_a = orb.detectAndCompute(gray_a, None)
    kp_b, des_b = orb.detectAndCompute(gray_b, None)
    if des_a is None or des_b is None or len(des_a) < 2 or len(des_b) < 2:
        return 0
    matches = bf.match(des_a, des_b)
    return len(matches)

def _to_gray_small(frame, long_edge=640):
    """Convert rgb frames to grayscale and resize for faster ORB matching."""
    h, w = frame.shape[:2]
    if max(h, w) > long_edge:
        s = long_edge / max(h, w)
        frame = cv2.resize(frame, (int(w * s), int(h * s)))
    return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)


# ── Fixed-rate extraction (original logic) ──────────────────────────────────

def extract_frames_fixed(video_path, output_base_dir, fps, max_frames, blur_threshold):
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

    # Pass 1: collect all candidate frames with blur scores
    candidates = []
    frame_idx  = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            score = blur_score(frame)
            candidates.append((frame_idx, score))
        frame_idx += 1

    if not candidates:
        cap.release()
        return 0

    print(f"  Candidates: {len(candidates)}  (blur range: "
          f"{min(c[1] for c in candidates):.1f} ~ "
          f"{max(c[1] for c in candidates):.1f})")

    # Pass 2: split into equal segments, pick best frame per segment
    n_segments = max_frames
    seg_size   = max(1, len(candidates) // n_segments)
    selected   = []

    for seg_start in range(0, len(candidates), seg_size):
        seg = candidates[seg_start : seg_start + seg_size]
        best = max(seg, key=lambda c: c[1])
        if best[1] >= blur_threshold:
            selected.append(best)
        elif best[1] >= blur_threshold * 0.3:
            selected.append(best)
            print(f"  [soft] frame {best[0]:06d}  blur={best[1]:.1f}  "
                  f"(below threshold but best in segment)")
        else:
            print(f"  [skip] segment {seg_start//seg_size}  "
                  f"best blur={best[1]:.1f}  (too blurry)")

    if len(selected) > max_frames:
        selected = selected[:max_frames]

    # Pass 3: read and save selected frames
    saved = _save_selected(cap,selected, output_base_dir)

    cap.release()
    print(f"\nResult : {saved} saved from {len(candidates)} candidates")
    if saved < 10:
        print(f"  [WARN] Only {saved} frames — MASt3R needs ≥10.")
        print(f"        Try lowering blur_threshold in config.txt")
    return saved



# ── Adaptive extraction ─────────────────────────────────────────────────────
def extract_frames_adaptive(video_path, output_base_dir, max_frames,
                            blur_threshold, min_matches=80, sample_fps=8):
    """
    Adaptive frame extraction driven by ORB feature overlap.

    Algorithm:
      1. Sample the video at `sample_fps` (higher than target) to get a dense
         candidate pool.
      2. Greedily walk through candidates:
         - Always keep the first frame.
         - Compare each candidate to the last *selected* frame via ORB matching.
         - Select the candidate when match count drops below `min_matches`
           (= scene changed enough to need a new frame).
         - Also select if the time gap exceeds `max_gap` seconds (ensures
           coverage in static scenes).
      3. Skip frames whose blur score is too low (unless no better alternative).
      4. Trim to `max_frames`.

    Parameters
    ----------
    min_matches : int
        ORB match threshold.  Fewer matches → select the frame.
        Lower value = sparser output; higher = denser.
        80 is a first step try out, need to be adjust base on perfomance.
    sample_fps : float
        Internal sampling rate for the candidate pool.  Should be ≥2× the
        expected output density.  Does NOT affect final frame count.

    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path}")
        return 0

    video_fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / video_fps
    interval     = max(1, int(video_fps / sample_fps))
    max_gap      = max(2.0, duration / max_frames * 3)

    print(f"\n{'='*50}")
    print(f"Video        : {Path(video_path).name}")
    print(f"FPS          : {video_fps:.1f}  |  Duration: {duration:.1f}s")
    print(f"Candidate pool: every {interval} frames  (~{sample_fps} fps)")
    print(f"Max save     : {max_frames}  |  Blur threshold: {blur_threshold}")
    print(f"ORB min_matches: {min_matches}  |  Max gap: {max_gap:.1f}s")
    print(f"Mode         : adaptive (ORB)")
    print(f"{'='*50}")

    # Pass 1: collect candidates with blur + grayscale for ORB
    candidates = []   # (video_frame_idx, blur_score, gray_small)
    frame_idx  = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if frame_idx % interval == 0:
            score = blur_score(frame)
            gray  = _to_gray_small(frame)
            candidates.append((frame_idx, score, gray))
        frame_idx += 1

    if not candidates:
        cap.release()
        return 0

    blur_scores = [c[1] for c in candidates]
    print(f"  Candidates: {len(candidates)}  (blur range: "
          f"{min(blur_scores):.1f} ~ {max(blur_scores):.1f})")

    # Pass 2: greedy adaptive selection
    selected = []   # (video_frame_idx, blur_score)
    last_gray = candidates[0][2]
    selected.append((candidates[0][0], candidates[0][1]))
    print(f"  [select] frame {candidates[0][0]:06d}  blur={candidates[0][1]:.1f}  "
          f"(first frame)")

    for i in range(1, len(candidates)):
        vid_idx, bscore, gray = candidates[i]
        time_gap = (vid_idx - selected[-1][0]) / video_fps

        # Skip very blurry frames unless we're running out of candidates
        if bscore < blur_threshold * 0.3:
            if time_gap < max_gap:
                continue

        matches = orb_match_count(last_gray, gray)
        reason  = None

        if matches < min_matches:
            reason = f"matches={matches}<{min_matches}"
        elif time_gap >= max_gap:
            reason = f"gap={time_gap:.1f}s>={max_gap:.1f}s"

        if reason:
            selected.append((vid_idx, bscore))
            last_gray = gray
            print(f"  [select] frame {vid_idx:06d}  blur={bscore:.1f}  "
                  f"orb_matches={matches:3d}  ({reason})")
        else:
            print(f"  [skip  ] frame {vid_idx:06d}  blur={bscore:.1f}  "
                  f"orb_matches={matches:3d}  (sufficient overlap)")

    print(f"\n  Adaptive selection: {len(selected)} frames")

    if len(selected) > max_frames:
        # Evenly downsample to max_frames, always keeping first and last
        indices = np.round(np.linspace(0, len(selected) - 1, max_frames)).astype(int)
        selected = [selected[i] for i in indices]
        print(f"  Trimmed to {max_frames} (budget limit)")

    # Pass 3: read and save
    saved = _save_selected(cap, selected, output_base_dir)

    cap.release()
    print(f"\nResult : {saved} saved (adaptive) from {len(candidates)} candidates")
    if saved < 10:
        print(f"  [WARN] Only {saved} frames — MASt3R needs ≥10.")
    return saved


# ── Shared save logic ───────────────────────────────────────────────────────

def _save_selected(cap, selected, output_base_dir):
    """Read selected video frames by index and save to FrameBundle dirs."""
    saved = 0
    for vid_idx, score in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, vid_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        bundle_dir = Path(output_base_dir) / f"frame_{saved:06d}"
        bundle_dir.mkdir(parents=True, exist_ok=True)
        out_path = bundle_dir / "rgb.jpg"
        h, w = frame.shape[:2]
        if max(h, w) > 1920:
            scale = 1920 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [save] frame {vid_idx:06d}  blur={score:.1f}  "
              f"→ frame_{saved:06d}/rgb.jpg")
        saved += 1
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
    parser.add_argument("--adaptive",   action="store_true",
                        help="Enable adaptive ORB-based frame extraction")
    parser.add_argument("--min_matches", type=int, default=None,
                        help="ORB match threshold for adaptive mode (default: 80)")
    parser.add_argument("--sample_fps", type=float, default=None,
                        help="Internal candidate sampling rate for adaptive mode (default: 8)")
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "extract")
    print_config(cfg)

    fps            = args.fps        or cfg_float(cfg, "extract_fps")
    max_frames     = args.max_frames or cfg_int(cfg,   "extract_max_frames")
    blur_threshold = args.blur       or cfg_float(cfg, "blur_threshold")

    adaptive = args.adaptive
    if not adaptive:
        adaptive = cfg.get("adaptive_extraction", "").strip().lower() in ("true", "1", "yes")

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

    if adaptive:
        min_matches = args.min_matches or int(cfg.get("orb_min_matches", "80"))
        sample_fps  = args.sample_fps  or float(cfg.get("adaptive_sample_fps", "8"))
        saved = extract_frames_adaptive(video_path, frames_dir, max_frames,
                                        blur_threshold, min_matches, sample_fps)
    else:
        saved = extract_frames_fixed(video_path, frames_dir, fps, max_frames,
                                     blur_threshold)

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