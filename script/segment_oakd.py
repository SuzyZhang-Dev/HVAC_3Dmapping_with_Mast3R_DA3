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


# ── Static-block-aware cutting ────────────────────────────────────────────────
def load_static_blocks_manifest(exp_dir: Path) -> list | None:
    """Return the static_blocks list from <exp_dir>/static_blocks.json, or None.

    Each entry has keys: id, first_frame, last_frame, n_frames.
    The list is filtered to blocks fully inside [0, len(frames)). Returns None
    if the manifest is missing (legacy session, fall back to time-based cuts).
    """
    manifest_path = Path(exp_dir) / "static_blocks.json"
    if not manifest_path.exists():
        return None
    try:
        data = json.loads(manifest_path.read_text())
    except Exception as e:
        print(f"[WARN] Could not parse {manifest_path}: {e}")
        return None
    blocks = data.get("static_blocks") or []
    # Defensive: sort by first_frame (manifest order is already correct, but
    # if it were edited by hand the algorithm needs monotonic input).
    blocks = sorted(blocks, key=lambda b: b["first_frame"])
    return blocks


def auto_cuts_from_blocks(n_total_frames: int,
                          blocks: list,
                          target_segment_frames: int,
                          min_segment_frames: int = 30,
                          block_overlap_extra: int = 5) -> tuple[list, list]:
    """Decide cut points by walking through static blocks in order.

    Overlap policy: both segments around a cut share the static block AND
    `block_overlap_extra` flanking frames on each side. That gives pose-based
    init a real trajectory baseline (not just one stationary point), which
    is essential for resolving yaw inside long corridors. See plan E.

      seg_(i-1) end:   block.last_frame + 1 + post_extra
      seg_i start:     block.first_frame - pre_extra
      overlap zone:    [first_frame - pre_extra, last_frame + post_extra]
                       (block + pre_extra + post_extra frames)

    `pre_extra` is clamped so it doesn't extend into the previous cut, and
    `post_extra` is clamped so the cut stays within total frames.

    A block is taken as a cut only if the resulting segment is at least
    `target_segment_frames` long. Trailing cuts that would leave a stub
    shorter than `min_segment_frames` are dropped.

    Returns (cuts, overlaps): two parallel lists of length N+1 where
        cuts[0] = 0,  overlaps[0] = 0    (seg_0 starts at frame 0, no overlap)
        cuts[i] = logical start frame of segment i (before applying overlap)
        overlaps[i] = head overlap of segment i (frames shared with segment i-1)
    """
    cuts: list[int]     = [0]
    overlaps: list[int] = [0]
    extra = max(0, int(block_overlap_extra))

    for block in blocks:
        first = int(block["first_frame"])
        last  = int(block["last_frame"])
        n     = int(block["n_frames"])

        # Clamp extras to segment / data boundaries.
        pre_extra  = min(extra, max(0, first - cuts[-1]))
        post_extra = min(extra, max(0, n_total_frames - last - 1))

        cut_pt   = last + 1 + post_extra
        overlap  = n + pre_extra + post_extra
        seg_size = cut_pt - cuts[-1]

        if seg_size >= target_segment_frames:
            cuts.append(cut_pt)
            overlaps.append(overlap)

    # Drop a trailing cut if it leaves a stub segment. We do this in a loop
    # because dropping one cut may reveal that the new last segment is also
    # too small (rare but possible with closely-spaced late blocks).
    while len(cuts) > 1:
        last_cut, last_overlap = cuts[-1], overlaps[-1]
        residual_start = last_cut - last_overlap
        residual_size  = n_total_frames - residual_start
        if residual_size < min_segment_frames:
            cuts.pop()
            overlaps.pop()
        else:
            break

    return cuts, overlaps


# ── Session builder ────────────────────────────────────────────────────────────
def build_segments(frame_dirs: list, cuts: list, overlaps,
                   source_exp_dir: Path, session_dir: Path,
                   source_warmup_skip: int = 0):
    """Materialise segments from a cut list.

    `overlaps` may be either:
      - int: legacy uniform overlap applied to every segment except seg_0
      - list[int] of length len(cuts): per-segment head overlap, with
        overlaps[0]==0 (seg_0 has no head overlap).
    """
    # Normalise overlaps to a per-segment list so the loop below is uniform.
    if isinstance(overlaps, int):
        per_seg_overlap = [0] + [overlaps] * (len(cuts) - 1)
    else:
        per_seg_overlap = list(overlaps)
        if len(per_seg_overlap) != len(cuts):
            raise ValueError(
                f"overlaps list length {len(per_seg_overlap)} must match "
                f"cuts length {len(cuts)}")
        if per_seg_overlap and per_seg_overlap[0] != 0:
            print(f"[WARN] overlaps[0]={per_seg_overlap[0]} non-zero — "
                  f"seg_0 has no preceding segment; forcing to 0.")
            per_seg_overlap[0] = 0

    ts             = datetime.now().strftime("%Y%m%d_%H%M%S")
    boundaries     = list(cuts) + [len(frame_dirs)]
    segments_meta  = []

    for seg_idx, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        if seg_idx == 0:
            seg_start = max(start, source_warmup_skip)
        else:
            seg_start = max(0, start - per_seg_overlap[seg_idx])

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

        # Copy experiment-level files. static_blocks.json is included so each
        # segment knows which of its frames belong to a static block (the
        # block ids/indices are still in the source frame index space; the
        # downstream consumer must re-map via source_start if it needs
        # in-segment indices).
        for fname in ["config.txt", "stereo_intrinsics.json",
                      "static_blocks.json"]:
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
            "head_overlap":  n_overlap,
        })

    # overlap_frames stays as a single int for backward compat with
    # stitch_multiway (it uses it as an upper cap on pose-init frames). Use
    # max of the actual per-segment overlaps so the cap is loose enough.
    overlap_max = max(per_seg_overlap) if per_seg_overlap else 0

    manifest = {
        "source_exp_dir":      str(source_exp_dir.resolve()),
        "created":             datetime.now().isoformat(),
        "segment_count":       len(segments_meta),
        "overlap_frames":      overlap_max,
        "overlap_per_segment": per_seg_overlap,
        "segments":            segments_meta,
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
    parser.add_argument("--segment_frames", type=int, default=30,
                        help="Minimum frames a segment must accumulate before "
                             "a static block is taken as a cut point "
                             "(default: 30). Blocks that arrive earlier are "
                             "kept inside the current segment (still usable "
                             "for gravity alignment). Set to 0 to cut at "
                             "every block; raise if operators stop too "
                             "frequently and you want larger segments. "
                             "In legacy (no-manifest) mode this is the hard "
                             "interval for time-based cuts.")
    parser.add_argument("--overlap_frames", type=int, default=5,
                        help="Overlap frames in legacy (no-manifest) auto "
                             "mode (default: 5). Ignored when cutting from "
                             "the static-block manifest — per-cut overlap is "
                             "set to the block's own n_frames.")
    parser.add_argument("--min_segment_frames", type=int, default=30,
                        help="Drop a trailing block-aware cut if it would "
                             "leave a residual segment shorter than this "
                             "(default: 30).")
    parser.add_argument("--block_overlap_extra", type=int, default=5,
                        help="In block-aware mode, also share this many "
                             "frames on EACH side of the static block "
                             "between adjacent segments. Default 5 gives a "
                             "~2-3m trajectory baseline at 2 FPS, enough to "
                             "anchor corridor yaw during pose-based init.")
    parser.add_argument("--no_blocks", action="store_true",
                        help="Force legacy time-based auto cuts even when "
                             "static_blocks.json exists.")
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

    # Cut points + overlap policy. Priority:
    #   1. --cuts manual   → uniform --overlap_frames
    #   2. static_blocks.json (unless --no_blocks) → per-block overlap
    #   3. legacy auto_cuts → uniform --overlap_frames
    overlaps = None
    if args.cuts:
        cuts = [int(x.strip()) for x in args.cuts.split(",")]
        print(f"[segment] Manual cuts at frames: {cuts}")
        overlaps = args.overlap_frames
    else:
        blocks = None if args.no_blocks else load_static_blocks_manifest(exp_dir)
        if blocks is not None:
            cuts, overlaps = auto_cuts_from_blocks(
                len(frame_dirs), blocks,
                target_segment_frames=args.segment_frames,
                min_segment_frames=args.min_segment_frames,
                block_overlap_extra=args.block_overlap_extra)
            print(f"[segment] Block-aware cuts from "
                  f"{len(blocks)} static block(s)  "
                  f"(block_overlap_extra={args.block_overlap_extra}):  "
                  f"cuts={cuts}  overlaps={overlaps}")
        else:
            cuts = auto_cuts(frame_dirs, args.segment_frames)
            overlaps = args.overlap_frames
            tag = "no_blocks flag set" if args.no_blocks else "no static_blocks.json"
            print(f"[segment] Legacy auto cuts ({tag}, "
                  f"segment_frames={args.segment_frames}): {cuts}")

    if isinstance(overlaps, list):
        print(f"[segment] {len(cuts)} segment(s), per-seg overlap={overlaps}")
    else:
        print(f"[segment] {len(cuts)} segment(s), uniform overlap={overlaps}")

    # Output session directory
    if args.output:
        session_dir = Path(args.output)
    else:
        ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = exp_dir.parent.parent / "sessions" / f"session_{ts}"
    session_dir.mkdir(parents=True, exist_ok=True)

    if source_warmup_skip > 0:
        print(f"[segment] Dropping first {source_warmup_skip} warmup frame(s) at seg_000 start")

    build_segments(frame_dirs, cuts, overlaps, exp_dir, session_dir,
                   source_warmup_skip=source_warmup_skip)

    print(f"\nNext — run MASt3R on each segment:")
    for seg in sorted(session_dir.glob("seg_*/exp_*")):
        print(f"  python script/extract_poses_mast3r.py --exp_dir {seg}")


if __name__ == "__main__":
    main()
