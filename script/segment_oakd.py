#!/usr/bin/env python3
"""
segment_oakd.py
---------------
Split a large OAK-D FrameBundle experiment into MASt3R-friendly segments.

Two modes:
  Preview:  --preview_only        → generate _preview.jpg contact sheet, then exit
  Manual:   --cuts "0,72,140"     → split at given frame indices
  Auto:     (no --cuts)           → split every --segment_frames with IMU guard

Frame directories are symlinked (not copied) to avoid disk duplication.
Output mirrors the session structure used by the video pipeline so all
downstream scripts (extract_poses_mast3r, back_projection, stitch_*) work
without modification.

Usage:
    # Step 1: generate contact sheet to identify cut points
    python script/segment_oakd.py --exp_dir data/experiments/exp_001 --preview_only

    # Step 2a: manual cut
    python script/segment_oakd.py --exp_dir data/experiments/exp_001 --cuts "0,68,135,203"

    # Step 2b: fully automatic
    python script/segment_oakd.py --exp_dir data/experiments/exp_001 --segment_frames 70
"""

import argparse
import json
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import load_config, list_frame_dirs, update_config

# ── Contact sheet constants ────────────────────────────────────────────────────
PREVIEW_COLS      = 8
THUMB_W           = 160
THUMB_H           = 90
BORDER_PX         = 4


# ── Contact sheet ──────────────────────────────────────────────────────────────
def generate_preview(frame_dirs: list, out_path: Path):
    thumbs = []
    for d in frame_dirs:
        rgb_path = d / "rgb.jpg"
        if rgb_path.exists():
            img   = cv2.imread(str(rgb_path))
            thumb = cv2.resize(img, (THUMB_W, THUMB_H))
        else:
            thumb = np.zeros((THUMB_H, THUMB_W, 3), dtype=np.uint8)

        # IMU event border: red = uturn, yellow = turn
        imu_path = d / "imu.json"
        border_color = None
        if imu_path.exists():
            imu = json.loads(imu_path.read_text())
            if imu.get("uturn_event"):
                border_color = (0, 0, 255)       # red
            elif imu.get("turn_event"):
                border_color = (0, 200, 255)     # yellow

        if border_color:
            cv2.rectangle(thumb, (0, 0),
                          (THUMB_W - 1, THUMB_H - 1),
                          border_color, BORDER_PX)

        # Frame index label
        idx = int(d.name.split("_")[1])
        cv2.putText(thumb, str(idx), (4, 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 1, cv2.LINE_AA)
        thumbs.append(thumb)

    # Pad to complete the last row
    while len(thumbs) % PREVIEW_COLS:
        thumbs.append(np.zeros((THUMB_H, THUMB_W, 3), dtype=np.uint8))

    rows  = [np.hstack(thumbs[i:i + PREVIEW_COLS])
             for i in range(0, len(thumbs), PREVIEW_COLS)]
    sheet = np.vstack(rows)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 90])
    print(f"[preview] {out_path.name}  {sheet.shape[1]}×{sheet.shape[0]}px  "
          f"({len(frame_dirs)} frames, {PREVIEW_COLS} cols)")


# ── IMU-guided cut point refinement ───────────────────────────────────────────
def _imu_score(frame_dir: Path) -> float:
    """Lower = calmer frame. Returns inf if turn/uturn event present."""
    imu_path = frame_dir / "imu.json"
    if not imu_path.exists():
        return 0.0
    imu = json.loads(imu_path.read_text())
    if imu.get("uturn_event") or imu.get("turn_event"):
        return float("inf")
    rot = imu.get("gyro_integrated_deg", {"x": 0.0, "y": 0.0, "z": 0.0})
    return max(abs(v) for v in rot.values())


def find_cut_point(frame_dirs: list, target: int, window: int = 6) -> int:
    """Return the calmest frame index within target ± window."""
    lo = max(0, target - window)
    hi = min(len(frame_dirs) - 1, target + window)
    best_score, best_idx = float("inf"), target
    for i in range(lo, hi + 1):
        score = _imu_score(frame_dirs[i])
        if score < best_score:
            best_score, best_idx = score, i
    return best_idx


def auto_cuts(frame_dirs: list, segment_frames: int) -> list:
    """Generate cut points every segment_frames, refined by IMU calm-frame search."""
    cuts = [0]
    pos  = segment_frames
    while pos < len(frame_dirs):
        cuts.append(find_cut_point(frame_dirs, pos))
        pos = cuts[-1] + segment_frames
    return cuts


# ── Session builder ────────────────────────────────────────────────────────────
def build_segments(frame_dirs: list, cuts: list, overlap: int,
                   source_exp_dir: Path, session_dir: Path,
                   source_warmup_skip: int = 0):
    ts             = datetime.now().strftime("%Y%m%d_%H%M%S")
    boundaries     = list(cuts) + [len(frame_dirs)]
    segments_meta  = []

    for seg_idx, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if seg_idx == 0:
            seg_start = max(start, source_warmup_skip)
        else:
            seg_start = max(0, start - overlap)

        seg_dir    = session_dir / f"seg_{seg_idx:03d}" / f"exp_{ts}"
        frames_dir = seg_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        # Hardlink files from each source frame dir (hardlinks work per-file,
        # not per-directory; zero extra disk space, rsync-safe)
        for new_idx, src in enumerate(frame_dirs[seg_start:end]):
            dest = frames_dir / f"frame_{new_idx:06d}"
            dest.mkdir()
            for src_file in src.iterdir():
                os.link(src_file, dest / src_file.name)

        # Copy experiment-level files
        for fname in ["config.txt", "stereo_intrinsics.json"]:
            src_file = source_exp_dir / fname
            if src_file.exists():
                shutil.copy2(src_file, seg_dir / fname)

        # Warmup is consumed at seg_000's start; downstream must not re-skip
        if (seg_dir / "config.txt").exists():
            update_config(seg_dir, {"warmup_skip_frames": "0"})

        n_overlap = (start - seg_start) if seg_idx > 0 else 0
        print(f"  seg_{seg_idx:03d}: source frames {seg_start}–{end - 1}  "
              f"({end - seg_start} frames, {n_overlap} overlap)")

        segments_meta.append({
            "segment_index": seg_idx,
            "segment_dir":   f"seg_{seg_idx:03d}",
            "exp_dir":       str(seg_dir.resolve()),
            "frame_count":   end - seg_start,
            "source_start":  seg_start,
            "source_end":    end - 1,
        })

    manifest = {
        "source_exp_dir": str(source_exp_dir.resolve()),
        "created":        datetime.now().isoformat(),
        "segment_count":  len(segments_meta),
        "overlap_frames": overlap,
        "segments":       segments_meta,
    }
    with open(session_dir / "segments.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[segment] segments.json → {session_dir}")


# ── Entry point ────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description="Segment an OAK-D FrameBundle for MASt3R"
    )
    parser.add_argument("--exp_dir",        required=True,
                        help="Source experiment directory")
    parser.add_argument("--preview_only",   action="store_true",
                        help="Generate contact sheet and exit")
    parser.add_argument("--cuts",           type=str, default=None,
                        help="Comma-separated cut frame indices (manual mode)")
    parser.add_argument("--segment_frames", type=int, default=70,
                        help="Frames per segment in auto mode (default: 70)")
    parser.add_argument("--overlap_frames", type=int, default=5,
                        help="Overlap frames between adjacent segments (default: 5)")
    parser.add_argument("--output",         type=str, default=None,
                        help="Session output directory (default: auto-named sibling)")
    args = parser.parse_args()

    exp_dir    = Path(args.exp_dir)
    frame_dirs = list_frame_dirs(args.exp_dir, apply_warmup_skip=False)
    if not frame_dirs:
        print(f"[ERROR] No frame bundles found in {exp_dir}")
        sys.exit(1)
    print(f"Found {len(frame_dirs)} frames in {exp_dir}")

    # Read warmup skip once from the source config; consumed at seg_000 start
    try:
        source_warmup_skip = int(load_config(exp_dir).get("warmup_skip_frames", "0") or "0")
    except Exception:
        source_warmup_skip = 0

    # Always generate preview
    preview_path = exp_dir / "_preview.jpg"
    generate_preview(frame_dirs, preview_path)

    if args.preview_only:
        print(f"\nOpen {preview_path} to identify cut points, then re-run with --cuts.")
        return

    # Cut points
    if args.cuts:
        cuts = [int(x.strip()) for x in args.cuts.split(",")]
        print(f"[segment] Manual cuts at frames: {cuts}")
    else:
        cuts = auto_cuts(frame_dirs, args.segment_frames)
        print(f"[segment] Auto cuts (segment_frames={args.segment_frames}): {cuts}")

    print(f"[segment] {len(cuts)} segment(s), overlap={args.overlap_frames}")

    # Output session directory
    if args.output:
        session_dir = Path(args.output)
    else:
        ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = exp_dir.parent.parent / "sessions" / f"session_{ts}"
    session_dir.mkdir(parents=True, exist_ok=True)

    if source_warmup_skip > 0:
        print(f"[segment] Dropping first {source_warmup_skip} warmup frame(s) at seg_000 start")

    build_segments(frame_dirs, cuts, args.overlap_frames, exp_dir, session_dir,
                   source_warmup_skip=source_warmup_skip)

    print(f"\nNext — run MASt3R on each segment:")
    for seg in sorted(session_dir.glob("seg_*/exp_*")):
        print(f"  python script/extract_poses_mast3r.py --exp_dir {seg}")


if __name__ == "__main__":
    main()
