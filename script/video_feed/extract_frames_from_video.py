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
    python script/video_feed/extract_frames_from_video.py --exp_dir data/experiments/exp_001
    python script/video_feed/extract_frames_from_video.py --exp_dir data/experiments/exp_001 --fps 3
    python script/video_feed/extract_frames_from_video.py --exp_dir data/experiments/exp_001 --adaptive
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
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
    Fewer matches = more visual change (e.g. camera turns).
    More matches = high similarity (e.g. straight corridor)."""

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
    saved = _save_selected(cap, selected, output_base_dir,
                           video_fps=video_fps, round_num=1, method_map=None)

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
    saved = _save_selected(cap, selected, output_base_dir,
                           video_fps=video_fps, round_num=1, method_map=None)

    cap.release()
    print(f"\nResult : {saved} saved (adaptive) from {len(candidates)} candidates")
    if saved < 10:
        print(f"  [WARN] Only {saved} frames — MASt3R needs ≥10.")
    return saved


# ── Adaptive V2: two-pass budget-based extraction ──────────────────────────

def extract_frames_adaptive_v2(video_path, output_base_dir, max_frames,
                               blur_threshold, min_matches=80, sample_fps=8):
    """
    Two-pass adaptive frame extraction with budget allocation.

    Unlike V1 (single greedy pass), V2 first scans the entire video to
    identify high-change regions (turns) and low-change regions (straight),
    then allocates the frame budget proportionally so turns get more frames.

    Algorithm:
      Pass 1 — Scan & segment:
        - Sample at sample_fps, compute ORB matches between consecutive candidates.
        - Divide candidates into windows. Classify each window as "turn" or
          "straight" based on average ORB match count.
      Pass 2 — Budget allocation & selection:
        - Distribute max_frames across segments proportional to visual change.
        - Within each segment, greedily select frames (same ORB logic as V1).
        - In turn segments, relax blur filtering to avoid discarding critical frames.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path}")
        return 0

    video_fps    = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration     = total_frames / video_fps
    interval     = max(1, int(video_fps / sample_fps))

    print(f"\n{'='*60}")
    print(f"Video        : {Path(video_path).name}")
    print(f"FPS          : {video_fps:.1f}  |  Duration: {duration:.1f}s")
    print(f"Candidate pool: every {interval} frames  (~{sample_fps} fps)")
    print(f"Max save     : {max_frames}  |  Blur threshold: {blur_threshold}")
    print(f"ORB min_matches: {min_matches}")
    print(f"Mode         : adaptive V2 (two-pass budget)")
    print(f"{'='*60}")

    # ── Pass 1: collect all candidates with blur + gray ──────────────────
    print(f"\n[Pass 1] Scanning video for candidates...")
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

    # ── Compute consecutive ORB matches ──────────────────────────────────
    consec_matches = []   # match count between candidate[i] and candidate[i+1]
    for i in range(len(candidates) - 1):
        m = orb_match_count(candidates[i][2], candidates[i + 1][2])
        consec_matches.append(m)
    consec_matches.append(consec_matches[-1] if consec_matches else 0)  # pad last

    # ── Segment into windows & classify ──────────────────────────────────
    # Window size: roughly 1 second of candidates
    win_size = max(2, int(sample_fps))
    n_cands  = len(candidates)
    segments = []   # list of (start_idx, end_idx, seg_type, avg_matches)

    for ws in range(0, n_cands, win_size):
        we = min(ws + win_size, n_cands)
        seg_matches = consec_matches[ws:we]
        avg_m = np.mean(seg_matches)
        # "turn" if average matches is low (scene changing fast)
        seg_type = "turn" if avg_m < min_matches * 1.5 else "straight"
        segments.append((ws, we, seg_type, avg_m))

    # Merge adjacent segments of same type
    merged = [segments[0]]
    for seg in segments[1:]:
        if seg[2] == merged[-1][2]:
            prev = merged[-1]
            new_start = prev[0]
            new_end   = seg[1]
            all_matches = consec_matches[new_start:new_end]
            new_avg = np.mean(all_matches) if all_matches else 0
            merged[-1] = (new_start, new_end, seg[2], new_avg)
        else:
            merged.append(seg)
    segments = merged

    print(f"\n[Pass 1] Segments found: {len(segments)}")
    for i, (ws, we, stype, avg_m) in enumerate(segments):
        n = we - ws
        t_start = candidates[ws][0] / video_fps
        t_end   = candidates[min(we - 1, n_cands - 1)][0] / video_fps
        print(f"  Seg {i}: [{t_start:5.1f}s - {t_end:5.1f}s]  "
              f"type={stype:8s}  candidates={n:3d}  avg_matches={avg_m:.0f}")

    # ── Pass 2: allocate budget proportionally ───────────────────────────
    print(f"\n[Pass 2] Allocating frame budget...")

    # Weight: use inverse of avg_matches as change density
    # Lower matches = higher change = more frames needed
    seg_weights = []
    for ws, we, stype, avg_m in segments:
        n = we - ws
        change_density = 1.0 / max(avg_m, 1.0)
        weight = n * change_density
        seg_weights.append(weight)

    total_weight = sum(seg_weights)
    if total_weight == 0:
        total_weight = 1.0

    # Allocate budget, ensuring each segment gets at least 2 frames
    seg_budgets = []
    for i, (ws, we, stype, avg_m) in enumerate(segments):
        budget = max(2, int(round(max_frames * seg_weights[i] / total_weight)))
        seg_budgets.append(budget)

    # Adjust if total budget exceeds max_frames
    while sum(seg_budgets) > max_frames:
        idx = seg_budgets.index(max(seg_budgets))
        seg_budgets[idx] -= 1
    # If under budget, add to turn segments first
    while sum(seg_budgets) < max_frames:
        turn_indices = [i for i, s in enumerate(segments) if s[2] == "turn"]
        if turn_indices:
            idx = turn_indices[0]
        else:
            idx = seg_budgets.index(min(seg_budgets))
        seg_budgets[idx] += 1

    for i, (ws, we, stype, avg_m) in enumerate(segments):
        n = we - ws
        print(f"  Seg {i} ({stype:8s}): {n:3d} candidates -> budget {seg_budgets[i]:3d} frames")

    # ── Select frames within each segment ────────────────────────────────
    print(f"\n[Pass 2] Selecting frames per segment...")
    all_selected = []   # (video_frame_idx, blur_score)

    for seg_i, (ws, we, stype, avg_m) in enumerate(segments):
        budget = seg_budgets[seg_i]
        seg_candidates = candidates[ws:we]

        if not seg_candidates:
            continue

        # For turn segments: relax blur filter significantly
        if stype == "turn":
            blur_floor = blur_threshold * 0.05  # almost no blur rejection
        else:
            blur_floor = blur_threshold * 0.3

        # Greedy selection within segment
        selected = []
        last_gray = seg_candidates[0][2]
        selected.append((seg_candidates[0][0], seg_candidates[0][1]))

        for j in range(1, len(seg_candidates)):
            if len(selected) >= budget:
                break
            vid_idx, bscore, gray = seg_candidates[j]

            # Skip extremely blurry, but much more lenient for turns
            if bscore < blur_floor:
                print(f"    [blur-skip] frame {vid_idx:06d}  blur={bscore:.1f} < {blur_floor:.1f}")
                continue

            matches = orb_match_count(last_gray, gray)

            # Adaptive threshold: if behind on budget, be less selective
            fill_ratio = len(selected) / budget
            if fill_ratio < 0.5:
                local_thresh = min_matches * 2.0
            else:
                local_thresh = min_matches

            if matches < local_thresh:
                selected.append((vid_idx, bscore))
                last_gray = gray

        # If under budget, evenly sample remaining candidates
        if len(selected) < budget:
            selected_vidx = {s[0] for s in selected}
            remaining = [(c[0], c[1]) for c in seg_candidates
                         if c[0] not in selected_vidx and c[1] >= blur_floor]
            need = budget - len(selected)
            if remaining and need > 0:
                step = max(1, len(remaining) // need)
                for k in range(0, len(remaining), step):
                    if len(selected) >= budget:
                        break
                    selected.append(remaining[k])

        # Sort by video frame index within segment
        selected.sort(key=lambda x: x[0])

        seg_label = f"Seg {seg_i} ({stype})"
        print(f"  {seg_label}: selected {len(selected)}/{budget} frames")
        for vid_idx, bscore in selected:
            t = vid_idx / video_fps
            print(f"    frame {vid_idx:06d}  t={t:5.1f}s  blur={bscore:.1f}")

        all_selected.extend(selected)

    # Sort all selected by video frame index
    all_selected.sort(key=lambda x: x[0])

    # Final trim (safety)
    if len(all_selected) > max_frames:
        indices = np.round(np.linspace(0, len(all_selected) - 1, max_frames)).astype(int)
        all_selected = [all_selected[i] for i in indices]

    print(f"\n  Total selected: {len(all_selected)} frames")

    # ── Save ─────────────────────────────────────────────────────────────
    saved = _save_selected(cap, all_selected, output_base_dir,
                           video_fps=video_fps, round_num=1, method_map=None)

    cap.release()
    print(f"\nResult : {saved} saved (adaptive V2) from {len(candidates)} candidates")
    if saved < 10:
        print(f"  [WARN] Only {saved} frames — MASt3R needs >= 10.")
    return saved


# ── Shared save logic ───────────────────────────────────────────────────────

def _save_selected(cap, selected, output_base_dir, video_fps=None,
                   round_num=1, method_map=None):
    """Read selected video frames by index and save to FrameBundle dirs.

    Also writes frame_map.json with orig_idx, time, blur, round, and method
    for each saved frame, enabling traceability back to the source video.

    Parameters
    ----------
    selected     : list of (video_frame_idx, blur_score)
    video_fps    : float — needed for time_s calculation (optional)
    round_num    : int — extraction round (1 = initial, 2 = force_frames, ...)
    method_map   : dict {video_frame_idx: method_str} — per-frame extraction
                   method label. Frames not in this dict default to the round's
                   primary method.
    """
    saved = 0
    frame_map = {}
    default_method = "adaptive" if round_num == 1 else "force"

    for vid_idx, score in selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, vid_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        bundle_name = f"frame_{saved:06d}"
        bundle_dir  = Path(output_base_dir) / bundle_name
        bundle_dir.mkdir(parents=True, exist_ok=True)
        out_path = bundle_dir / "rgb.jpg"
        h, w = frame.shape[:2]
        if max(h, w) > 1920:
            scale = 1920 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
        print(f"  [save] frame {vid_idx:06d}  blur={score:.1f}  "
              f"→ {bundle_name}/rgb.jpg")

        method = (method_map or {}).get(vid_idx, default_method)
        frame_map[bundle_name] = {
            "orig_idx": vid_idx,
            "time_s":   round(vid_idx / video_fps, 2) if video_fps else None,
            "blur":     round(score, 2),
            "round":    round_num,
            "method":   method,
        }
        saved += 1

    # Write frame_map.json
    map_path = Path(output_base_dir) / "frame_map.json"

    # Backup previous round's map if it exists
    if map_path.exists():
        prev = json.loads(map_path.read_text())
        prev_round = max((v.get("round", 1) for v in prev.values()), default=1)
        backup = map_path.with_name(f"frame_map_round{prev_round}.json")
        map_path.rename(backup)
        print(f"  Backed up previous frame_map → {backup.name}")

    map_path.write_text(json.dumps(frame_map, indent=2))
    print(f"  frame_map.json → {map_path}  ({saved} entries)")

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


# ── Force-insert frames (iterative refinement, round 2+) ─────────────────

def force_insert_frames(video_path, frames_dir, force_indices):
    """Insert forced frames into an existing frame set and re-save all.

    Reads the previous round's frame_map.json, merges in the forced frames,
    sorts by original video index, clears the frames/ directory, and re-saves
    everything with contiguous numbering.

    Parameters
    ----------
    video_path    : str — path to the source video
    frames_dir    : str — path to frames/ directory
    force_indices : list[int] — original video frame indices to force-insert
    """
    frames_path = Path(frames_dir)
    map_path    = frames_path / "frame_map.json"

    if not map_path.exists():
        print(f"[ERROR] frame_map.json not found in {frames_dir}")
        print(f"        Run an initial extraction first (adaptive or fixed).")
        sys.exit(1)

    prev_map = json.loads(map_path.read_text())
    prev_round = max((v.get("round", 1) for v in prev_map.values()), default=1)
    new_round  = prev_round + 1

    # Collect existing frames as (orig_idx, blur, round, method)
    existing = []
    for bundle_name, info in prev_map.items():
        existing.append((info["orig_idx"], info["blur"], info["round"], info["method"]))

    existing_set = {e[0] for e in existing}

    # Filter out duplicates
    new_indices = [idx for idx in force_indices if idx not in existing_set]
    if not new_indices:
        print(f"[WARN] All forced frames already exist. Nothing to insert.")
        return len(existing)

    print(f"\n{'='*60}")
    print(f"Force-insert round {new_round}")
    print(f"  Existing frames : {len(existing)}")
    print(f"  Forced (new)    : {len(new_indices)}  {new_indices}")
    print(f"  Total after merge: {len(existing) + len(new_indices)}")
    print(f"{'='*60}")

    # Read forced frames from video and compute blur
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open: {video_path}")
        sys.exit(1)

    video_fps = cap.get(cv2.CAP_PROP_FPS)
    forced_entries = []
    for vid_idx in new_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, vid_idx)
        ret, frame = cap.read()
        if not ret:
            print(f"  [WARN] Could not read frame {vid_idx} — skipping")
            continue
        score = blur_score(frame)
        forced_entries.append((vid_idx, score, new_round, "force"))
        print(f"  [force] frame {vid_idx:06d}  blur={score:.1f}")

    cap.release()

    if not forced_entries:
        print(f"[ERROR] No forced frames could be read from video.")
        return len(existing)

    # Merge and sort by orig_idx
    all_entries = existing + forced_entries
    all_entries.sort(key=lambda e: e[0])

    # Build merged selected list for _save_selected
    merged_selected = [(e[0], e[1]) for e in all_entries]
    method_map = {e[0]: e[3] for e in all_entries}

    # Track round per frame
    round_map = {e[0]: e[2] for e in all_entries}

    # Clear existing frame directories
    import shutil
    for d in sorted(frames_path.iterdir()):
        if d.is_dir() and d.name.startswith("frame_"):
            shutil.rmtree(d)

    # Re-save all frames
    cap = cv2.VideoCapture(video_path)
    video_fps = cap.get(cv2.CAP_PROP_FPS)

    saved = 0
    frame_map = {}
    for vid_idx, bscore in merged_selected:
        cap.set(cv2.CAP_PROP_POS_FRAMES, vid_idx)
        ret, frame = cap.read()
        if not ret:
            continue
        bundle_name = f"frame_{saved:06d}"
        bundle_dir  = frames_path / bundle_name
        bundle_dir.mkdir(parents=True, exist_ok=True)
        out_path = bundle_dir / "rgb.jpg"
        h, w = frame.shape[:2]
        if max(h, w) > 1920:
            scale = 1920 / max(h, w)
            frame = cv2.resize(frame, (int(w * scale), int(h * scale)))
        cv2.imwrite(str(out_path), frame, [cv2.IMWRITE_JPEG_QUALITY, 95])

        r = round_map.get(vid_idx, new_round)
        m = method_map.get(vid_idx, "force")
        tag = " [NEW]" if vid_idx in new_indices else ""
        print(f"  [save] frame {vid_idx:06d}  blur={bscore:.1f}  "
              f"→ {bundle_name}/rgb.jpg  round={r}{tag}")

        frame_map[bundle_name] = {
            "orig_idx": vid_idx,
            "time_s":   round(vid_idx / video_fps, 2),
            "blur":     round(bscore, 2),
            "round":    r,
            "method":   m,
        }
        saved += 1

    cap.release()

    # Backup previous map, write new one
    backup = map_path.with_name(f"frame_map_round{prev_round}.json")
    if map_path.exists():
        import shutil as sh
        sh.copy2(str(map_path), str(backup))
        print(f"  Backed up previous frame_map → {backup.name}")
    map_path.write_text(json.dumps(frame_map, indent=2))
    print(f"  frame_map.json → {map_path}  ({saved} entries)")

    return saved


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir",    required=True)
    parser.add_argument("--fps",        type=float, default=None)
    parser.add_argument("--max_frames", type=int,   default=None)
    parser.add_argument("--blur",       type=float, default=None)
    parser.add_argument("--no_preview", action="store_true")
    parser.add_argument("--adaptive",   action="store_true",
                        help="Enable adaptive ORB-based frame extraction (V1)")
    parser.add_argument("--adaptive_v2", action="store_true",
                        help="Enable two-pass budget-based adaptive extraction (V2)")
    parser.add_argument("--min_matches", type=int, default=None,
                        help="ORB match threshold for adaptive mode (default: 80)")
    parser.add_argument("--sample_fps", type=float, default=None,
                        help="Internal candidate sampling rate for adaptive mode (default: 8)")
    parser.add_argument("--force_frames", type=str, default=None,
                        help="Comma-separated original video frame indices to force-insert "
                             "(e.g. --force_frames 270,276,282). Requires a previous "
                             "extraction round with frame_map.json.")
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "extract")
    print_config(cfg)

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

    # ── Force-insert mode (round 2+) ─────────────────────────────────────
    if args.force_frames:
        force_indices = [int(x.strip()) for x in args.force_frames.split(",")]
        saved = force_insert_frames(video_path, frames_dir, force_indices)
    else:
        # ── Normal extraction (round 1) ──────────────────────────────────
        fps            = args.fps        or cfg_float(cfg, "extract_fps")
        max_frames     = args.max_frames or cfg_int(cfg,   "extract_max_frames")
        blur_threshold = args.blur       or cfg_float(cfg, "blur_threshold")

        adaptive = args.adaptive
        adaptive_v2 = args.adaptive_v2
        if not adaptive and not adaptive_v2:
            mode = cfg.get("adaptive_extraction", "").strip().lower()
            if mode in ("v2",):
                adaptive_v2 = True
            elif mode in ("true", "1", "yes"):
                adaptive = True

        if adaptive_v2:
            min_matches = args.min_matches or int(cfg.get("orb_min_matches", "80"))
            sample_fps  = args.sample_fps  or float(cfg.get("adaptive_sample_fps", "8"))
            saved = extract_frames_adaptive_v2(video_path, frames_dir, max_frames,
                                               blur_threshold, min_matches, sample_fps)
        elif adaptive:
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