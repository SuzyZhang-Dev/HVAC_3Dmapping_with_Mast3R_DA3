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


# ── U-turn cluster detection ──────────────────────────────────────────────────
# Thresholds match capture_save2jetson.py's dual-trigger detector (2026-05-19):
#   window-sum ≥ UTURN_THRESHOLD_DEG over UTURN_WINDOW_SEC
#   OR  ≥ DENSE_TURN_FIRE_COUNT turn_event firings in UTURN_WINDOW_SEC
# We RE-DERIVE uturn_event from raw IMU fields (gyro_integrated_deg.y and
# turn_event) rather than trusting the stored uturn_event boolean, because:
#   1. Old captures (pre-2026-05-19) wrote uturn_event=False using a 150°/5s
#      detector that missed real ~130° U-turns. Re-deriving lets us reuse
#      that data with the new (correct) thresholds.
#   2. We may want to tune thresholds at segment time without re-capturing.
#   3. Consistency: the same logic runs at capture and at segment, only the
#      thresholds differ if the user overrides them.
UTURN_DETECT_THRESHOLD_DEG  = 110.0
UTURN_DETECT_WINDOW_SEC     = 8.0
UTURN_DETECT_DENSE_FIRE     = 3
SAVE_FPS_FALLBACK           = 2.0    # used only if frame_timestamp_ms missing


def detect_uturn_clusters(frame_dirs: list,
                           max_gap_frames: int = 10,
                           min_cluster_size: int = 3,
                           uturn_threshold_deg: float = UTURN_DETECT_THRESHOLD_DEG,
                           uturn_window_sec:    float = UTURN_DETECT_WINDOW_SEC,
                           dense_turn_fire:     int   = UTURN_DETECT_DENSE_FIRE) -> list:
    """Re-derive U-turn clusters from raw IMU data in each frame's imu.json.

    Applies the same dual-trigger logic as capture_save2jetson.py:
      Path 1: |signed sum of gyro_integrated_deg.y in the trailing
              `uturn_window_sec`| ≥ `uturn_threshold_deg`
      Path 2: ≥ `dense_turn_fire` turn_event firings in the same window
    Either path triggers a per-frame uturn flag.

    Contiguous runs of True flags (bridging gaps ≤ max_gap_frames to absorb
    single-frame dropouts) become clusters; clusters smaller than
    `min_cluster_size` are discarded as noise.

    Returns: list of (cluster_first_frame, cluster_last_frame) tuples (both
    inclusive) in frame_dirs index space. Empty if no U-turn detected.
    """
    from collections import deque

    # Pull raw per-frame data
    yaw_steps    = []
    turn_events  = []
    timestamps_s = []
    for fd in frame_dirs:
        imu_path = fd / "imu.json"
        if not imu_path.exists():
            yaw_steps.append(0.0)
            turn_events.append(False)
            timestamps_s.append(None)
            continue
        try:
            imu = json.loads(imu_path.read_text())
        except Exception:
            yaw_steps.append(0.0)
            turn_events.append(False)
            timestamps_s.append(None)
            continue
        yaw_steps.append(
            float(imu.get("gyro_integrated_deg", {}).get("y", 0.0))
        )
        turn_events.append(bool(imu.get("turn_event", False)))
        ts_ms = imu.get("frame_timestamp_ms")
        timestamps_s.append(ts_ms / 1000.0 if ts_ms is not None else None)

    # Fill missing timestamps using SAVE_FPS_FALLBACK (uniform spacing). This
    # is only the fallback path — every modern capture has frame_timestamp_ms.
    for i, ts in enumerate(timestamps_s):
        if ts is None:
            timestamps_s[i] = i / SAVE_FPS_FALLBACK

    # Compute per-frame uturn flag with dual-trigger logic, exactly mirroring
    # capture_save2jetson.py.
    flags = []
    window           = deque()    # (ts_s, step_y)
    turn_event_times = deque()    # ts_s of recent turn_event fires
    for i in range(len(frame_dirs)):
        ts_s = timestamps_s[i]

        window.append((ts_s, yaw_steps[i]))
        while window and window[0][0] < ts_s - uturn_window_sec:
            window.popleft()

        if turn_events[i]:
            turn_event_times.append(ts_s)
        while turn_event_times and turn_event_times[0] < ts_s - uturn_window_sec:
            turn_event_times.popleft()

        signed_sum   = sum(e[1] for e in window)
        window_uturn = abs(signed_sum) >= uturn_threshold_deg
        dense_uturn  = len(turn_event_times) >= dense_turn_fire
        flags.append(window_uturn or dense_uturn)

    # Cluster True runs, bridging small gaps
    clusters = []
    i = 0
    n = len(flags)
    while i < n:
        if not flags[i]:
            i += 1
            continue
        cluster_start = i
        last_true = i
        j = i + 1
        while j < n:
            if flags[j]:
                last_true = j
                j += 1
            elif (j - last_true) <= max_gap_frames:
                j += 1
            else:
                break
        if (last_true - cluster_start + 1) >= min_cluster_size:
            clusters.append((cluster_start, last_true))
        i = j
    return clusters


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


# ── Unified cut planner ───────────────────────────────────────────────────────
def plan_segments(n_total_frames: int,
                  static_blocks: list | None,
                  uturn_clusters: list,
                  target_segment_frames: int = 30,
                  min_segment_frames: int = 30,
                  block_overlap_extra: int = 5,
                  uturn_drop_buffer: int = 5) -> list:
    """Produce a list of segment specs from static-block + U-turn events.

    Each segment spec dict has:
      seg_start    : int  — first frame (inclusive) of this segment
      seg_end      : int  — last frame  (exclusive) of this segment
      head_overlap : int  — frames at seg_start shared with previous segment
      uturn_cut    : bool — True if the boundary with the PREVIOUS segment
                            was a U-turn cut (no shared frames, gap dropped)

    Semantics:
      - Static-block boundary: both segments share the static block AND
        `block_overlap_extra` flanking frames on each side. Head_overlap
        on the segment AFTER the block reflects this shared region.
        uturn_cut = False.
      - U-turn boundary: cluster frames + `uturn_drop_buffer` on each side
        are dropped from BOTH neighbouring segments. head_overlap = 0,
        uturn_cut = True.

    U-turn clusters take priority over static-block cuts that fall inside
    them (the static block is dropped — it's inside the unreliable U-turn
    zone anyway). Static-block cuts inside the buffer region are also
    suppressed to avoid creating a 5-frame stub segment.
    """
    # Build event timeline (kind, pivot_start, pivot_end, extras)
    events = []
    if static_blocks:
        for blk in static_blocks:
            events.append({
                "kind": "static",
                "block": blk,
            })
    for cstart, cend in uturn_clusters:
        events.append({
            "kind": "uturn",
            "first": cstart,
            "last":  cend,
        })

    # Sort by the earliest frame each event touches
    def event_pivot(e):
        if e["kind"] == "static":
            return int(e["block"]["first_frame"])
        return e["first"]
    events.sort(key=event_pivot)

    # Suppress static blocks that fall inside a U-turn drop region
    drop_zones = []
    for e in events:
        if e["kind"] == "uturn":
            drop_lo = max(0, e["first"] - uturn_drop_buffer)
            drop_hi = min(n_total_frames - 1, e["last"] + uturn_drop_buffer)
            drop_zones.append((drop_lo, drop_hi))

    def in_any_drop_zone(frame: int) -> bool:
        return any(lo <= frame <= hi for lo, hi in drop_zones)

    pruned = []
    for e in events:
        if e["kind"] == "static":
            blk = e["block"]
            if in_any_drop_zone(int(blk["first_frame"])) or \
               in_any_drop_zone(int(blk["last_frame"])):
                continue   # block lives inside a U-turn drop zone
        pruned.append(e)
    events = pruned

    # Walk events in order, emitting segments. We maintain the "open" segment
    # (seg_start, head_overlap, uturn_cut_from_prev). At each event we close
    # the open segment and open the next one.
    extra = max(0, int(block_overlap_extra))
    buf   = max(0, int(uturn_drop_buffer))

    segments = []
    open_start    = 0
    open_overlap  = 0
    open_was_uturn = False

    for e in events:
        if e["kind"] == "static":
            blk = e["block"]
            first = int(blk["first_frame"])
            last  = int(blk["last_frame"])
            n_blk = int(blk["n_frames"])
            # Both segments share [first - pre_extra, last + post_extra].
            pre_extra  = min(extra, max(0, first - open_start))
            post_extra = min(extra, max(0, n_total_frames - last - 1))
            seg_end    = last + 1 + post_extra            # exclusive
            seg_size   = seg_end - open_start
            if seg_size < target_segment_frames:
                # Block too close to the previous cut → keep growing the open
                # segment (skip this cut entirely, block still usable for
                # gravity alignment because it's inside the segment).
                continue
            segments.append({
                "seg_start":    open_start,
                "seg_end":      seg_end,
                "head_overlap": open_overlap,
                "uturn_cut":    open_was_uturn,
            })
            # Open next segment starting before the block (with pre_extra)
            open_start     = first - pre_extra
            open_overlap   = n_blk + pre_extra + post_extra
            open_was_uturn = False

        else:  # U-turn
            drop_lo = max(0, e["first"] - buf)
            drop_hi = min(n_total_frames - 1, e["last"] + buf)
            seg_end = drop_lo                           # exclusive — drop_lo NOT in seg
            seg_size = seg_end - open_start
            if seg_size < target_segment_frames:
                # U-turn too close to the start of the current segment.
                # Better to drop the U-turn cluster frames but extend the
                # previous segment up to where good frames resume (still no
                # overlap). This is an edge case (operator U-turns right after
                # starting capture); we emit a tiny stub anyway because we
                # have no choice — losing data > forcing MASt3R to swallow a
                # U-turn.
                pass
            segments.append({
                "seg_start":    open_start,
                "seg_end":      seg_end,
                "head_overlap": open_overlap,
                "uturn_cut":    open_was_uturn,
            })
            # Open next segment AFTER the drop zone, no overlap with prev
            open_start     = drop_hi + 1
            open_overlap   = 0
            open_was_uturn = True

    # Emit the final segment running to the end of frames
    segments.append({
        "seg_start":    open_start,
        "seg_end":      n_total_frames,
        "head_overlap": open_overlap,
        "uturn_cut":    open_was_uturn,
    })

    # Drop trailing stub segments (too short to be useful). Walk from the end
    # in case multiple short segments accumulate near the end of capture.
    while len(segments) > 1:
        s = segments[-1]
        if (s["seg_end"] - s["seg_start"]) < min_segment_frames:
            segments.pop()
        else:
            break

    return segments


# ── Session builder ────────────────────────────────────────────────────────────
def build_segments_from_specs(frame_dirs: list,
                                specs: list,
                                source_exp_dir: Path,
                                session_dir: Path,
                                source_warmup_skip: int = 0):
    """Materialise segments from a list of SegmentSpec dicts.

    Each spec has: seg_start (int), seg_end (int, exclusive),
                   head_overlap (int), uturn_cut (bool).

    `uturn_cut=True` means the boundary with the PREVIOUS segment is a
    U-turn cut (no shared frames, gap of dropped frames between them).
    Downstream stitch_multiway uses this flag to route the pair through
    the FPFH+RANSAC+ICP path instead of pose_based init.

    `seg_start`s are absolute frame indices already accounting for any
    head_overlap (so seg_start[i] = boundary_i - head_overlap[i] in the
    static-block case, or boundary_i + drop_buffer in the U-turn case).
    """
    ts            = datetime.now().strftime("%Y%m%d_%H%M%S")
    segments_meta = []

    for seg_idx, spec in enumerate(specs):
        seg_start = spec["seg_start"]
        seg_end   = spec["seg_end"]
        head_overlap = spec["head_overlap"]
        uturn_cut    = spec.get("uturn_cut", False)

        if seg_idx == 0:
            seg_start = max(seg_start, source_warmup_skip)

        seg_dir    = session_dir / f"seg_{seg_idx:03d}" / f"exp_{ts}"
        frames_dir = seg_dir / "frames"
        frames_dir.mkdir(parents=True, exist_ok=True)

        for new_idx, src in enumerate(frame_dirs[seg_start:seg_end]):
            dest = frames_dir / f"frame_{new_idx:06d}"
            dest.mkdir()
            for src_file in src.iterdir():
                os.link(src_file, dest / src_file.name)

        for fname in ["config.txt", "stereo_intrinsics.json",
                      "static_blocks.json"]:
            src_file = source_exp_dir / fname
            if src_file.exists():
                shutil.copy2(src_file, seg_dir / fname)

        if (seg_dir / "config.txt").exists():
            update_config(seg_dir, {"warmup_skip_frames": "0"})

        tag = "uturn-cut" if uturn_cut else "static-overlap"
        print(f"  seg_{seg_idx:03d}: source frames {seg_start}–{seg_end - 1}  "
              f"({seg_end - seg_start} frames, head_overlap={head_overlap}, "
              f"boundary={tag})")

        segments_meta.append({
            "segment_index": seg_idx,
            "segment_dir":   f"seg_{seg_idx:03d}",
            "exp_dir":       str(seg_dir.resolve()),
            "frame_count":   seg_end - seg_start,
            "source_start":  seg_start,
            "source_end":    seg_end - 1,
            "head_overlap":  head_overlap,
            # NEW: stitch_multiway reads this to route the boundary through
            # FPFH+RANSAC+ICP instead of pose_based init when True.
            "uturn_cut":     uturn_cut,
        })

    per_seg_overlap = [s["head_overlap"] for s in specs]
    overlap_max     = max(per_seg_overlap) if per_seg_overlap else 0
    uturn_cuts      = [bool(s.get("uturn_cut", False)) for s in specs]

    manifest = {
        "source_exp_dir":      str(source_exp_dir.resolve()),
        "created":             datetime.now().isoformat(),
        "segment_count":       len(segments_meta),
        "overlap_frames":      overlap_max,
        "overlap_per_segment": per_seg_overlap,
        # NEW: per-segment flag matching segments[*].uturn_cut. Convenient
        # parallel array for stitch_multiway to consume without traversing
        # segments[].
        "uturn_cut_per_segment": uturn_cuts,
        "segments":            segments_meta,
    }
    with open(session_dir / "segments.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\n[segment] segments.json → {session_dir}")


def build_segments(frame_dirs: list, cuts: list, overlaps,
                   source_exp_dir: Path, session_dir: Path,
                   source_warmup_skip: int = 0):
    """Legacy wrapper: convert (cuts, overlaps) → specs, then delegate.

    `overlaps` may be either:
      - int: legacy uniform overlap applied to every segment except seg_0
      - list[int] of length len(cuts): per-segment head overlap
    None of these legacy callers produce U-turn cuts, so uturn_cut=False
    for every segment.
    """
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

    boundaries = list(cuts) + [len(frame_dirs)]
    specs = []
    for seg_idx, (start, end) in enumerate(zip(boundaries[:-1], boundaries[1:])):
        head_overlap = per_seg_overlap[seg_idx]
        seg_start    = max(0, start - head_overlap) if seg_idx > 0 else start
        specs.append({
            "seg_start":    seg_start,
            "seg_end":      end,
            "head_overlap": head_overlap,
            "uturn_cut":    False,
        })

    build_segments_from_specs(
        frame_dirs, specs, source_exp_dir, session_dir,
        source_warmup_skip=source_warmup_skip)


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
    # U-turn auto-cut flags (added 2026-05-19). The new capture script fires
    # uturn_event for the duration of any 180°-ish rotation; MASt3R cannot
    # handle such a turn within a single segment (vision-only SfM has no
    # visual overlap across a U-turn), so we force a cut and DROP the U-turn
    # frames from any MASt3R input. The cut is marked uturn_cut=True in
    # segments.json so stitch_multiway routes the pair through the FPFH
    # path instead of pose_based init.
    parser.add_argument("--no_uturn_cuts", action="store_true",
                        help="Disable automatic segment cuts at uturn_event "
                             "clusters. Use this if you want to test how "
                             "downstream behaves on a U-turn segment without "
                             "the cut, or if the IMU U-turn detector was too "
                             "noisy on a particular capture.")
    parser.add_argument("--uturn_drop_buffer", type=int, default=5,
                        help="When cutting at a U-turn cluster, also drop "
                             "this many extra frames on EACH side of the "
                             "cluster (default 5). Provides safety margin "
                             "against MASt3R pose drift starting before / "
                             "ending after the uturn_event firings.")
    parser.add_argument("--uturn_min_cluster_size", type=int, default=3,
                        help="Ignore uturn_event clusters smaller than this "
                             "(default 3). Single-frame fires are usually "
                             "IMU noise rather than a real U-turn; the new "
                             "capture detector typically produces 15-25 "
                             "consecutive fires for a real U-turn.")
    parser.add_argument("--uturn_max_gap", type=int, default=10,
                        help="Bridge gaps of up to N missing-or-False frames "
                             "between uturn_event=True hits when forming a "
                             "cluster (default 10). The dual-trigger detector "
                             "occasionally has a 1-2 frame dropout mid-turn — "
                             "without this the cluster would falsely split "
                             "into two and we'd cut twice through one U-turn.")
    parser.add_argument("--manual_uturn_drop", type=str, default=None,
                        help="Manually specify U-turn drop ranges, OVERRIDING "
                             "auto-detection from uturn_event. Use this when "
                             "the auto-detector mis-locates the U-turn (fires "
                             "late because turn_accum threshold is high, so "
                             "the cluster start lands on motion-blurred frames "
                             "and seg_(j-1)'s last frame is unusable). "
                             "Format: 'X-Y' for one range, 'X-Y;A-B' for "
                             "multiple. Both endpoints inclusive, in source-"
                             "frame index space. seg_(j-1) ends at X-1; "
                             "seg_j starts at Y+1. Static-block-driven cuts "
                             "between OTHER segments are unaffected — only "
                             "the U-turn boundary moves. Implicitly sets "
                             "--uturn_drop_buffer 0 because the user gave the "
                             "exact range. Example: '--manual_uturn_drop "
                             "143-176' drops 34 frames, seg ends at 142 and "
                             "the next seg starts at 177.")
    # The next three flags let you re-tune the U-turn detector at segment time
    # without re-capturing. Defaults match capture_save2jetson.py's defaults.
    # Useful for re-segmenting OLD captures (pre-2026-05-19) where the stored
    # uturn_event was generated by a 150°/5s detector that missed real
    # ~130° U-turns. segment_oakd ALWAYS re-derives uturn flags from raw
    # gyro_integrated_deg.y + turn_event fields, so stored uturn_event is
    # ignored.
    parser.add_argument("--uturn_threshold", type=float,
                        default=UTURN_DETECT_THRESHOLD_DEG,
                        help=f"Window-sum threshold (degrees) for re-deriving "
                             f"uturn_event from raw IMU data "
                             f"(default {UTURN_DETECT_THRESHOLD_DEG}°, same as "
                             f"capture_save2jetson.py's --uturn_threshold).")
    parser.add_argument("--uturn_window_sec", type=float,
                        default=UTURN_DETECT_WINDOW_SEC,
                        help=f"Sliding window length (seconds) for U-turn "
                             f"detection (default {UTURN_DETECT_WINDOW_SEC}s).")
    parser.add_argument("--uturn_dense_fire", type=int,
                        default=UTURN_DETECT_DENSE_FIRE,
                        help=f"≥ this many turn_event firings in the window "
                             f"also triggers U-turn (default "
                             f"{UTURN_DETECT_DENSE_FIRE}).")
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

    # Cut policy. Priority:
    #   1. --cuts manual   → uniform --overlap_frames, no U-turn cuts
    #   2. static_blocks.json (unless --no_blocks) + uturn clusters from imu.json
    #      (unless --no_uturn_cuts) → unified planner
    #   3. legacy auto_cuts → uniform --overlap_frames
    specs = None      # If set, takes the new code path
    use_legacy = False
    if args.cuts:
        cuts     = [int(x.strip()) for x in args.cuts.split(",")]
        overlaps = args.overlap_frames
        print(f"[segment] Manual cuts at frames: {cuts}")
        use_legacy = True
    else:
        blocks = None if args.no_blocks else load_static_blocks_manifest(exp_dir)
        uturn_clusters = []
        manual_drop_active = False
        if args.manual_uturn_drop:
            # Parse user-supplied drop ranges and use them verbatim. Treats
            # each range as a "cluster" that plan_segments will drop exactly
            # (no extra buffer expansion — user already specified the exact
            # range they want).
            try:
                for piece in args.manual_uturn_drop.split(";"):
                    piece = piece.strip()
                    if not piece:
                        continue
                    a_s, b_s = piece.split("-")
                    a, b = int(a_s), int(b_s)
                    if a > b or a < 0 or b >= len(frame_dirs):
                        print(f"[ERROR] --manual_uturn_drop range '{piece}' "
                              f"invalid (a≤b, 0≤a, b<{len(frame_dirs)} "
                              f"required)")
                        sys.exit(1)
                    uturn_clusters.append((a, b))
            except (ValueError, IndexError) as e:
                print(f"[ERROR] --manual_uturn_drop: cannot parse "
                      f"'{args.manual_uturn_drop}' (expected 'X-Y' or "
                      f"'X-Y;A-B'): {e}")
                sys.exit(1)
            # Force buffer to 0 — user gave the exact range, no expansion.
            args.uturn_drop_buffer = 0
            manual_drop_active = True
            print(f"[segment] Using MANUAL U-turn drop range(s): "
                  f"{uturn_clusters}  (overriding auto-detection)")
        elif not args.no_uturn_cuts:
            uturn_clusters = detect_uturn_clusters(
                frame_dirs,
                max_gap_frames=args.uturn_max_gap,
                min_cluster_size=args.uturn_min_cluster_size,
                uturn_threshold_deg=args.uturn_threshold,
                uturn_window_sec=args.uturn_window_sec,
                dense_turn_fire=args.uturn_dense_fire,
            )
            if uturn_clusters:
                print(f"[segment] {len(uturn_clusters)} U-turn cluster(s) "
                      f"from uturn_event flags  "
                      f"(drop_buffer={args.uturn_drop_buffer}, "
                      f"min_cluster_size={args.uturn_min_cluster_size}):")
                for cs, ce in uturn_clusters:
                    drop_lo = max(0, cs - args.uturn_drop_buffer)
                    drop_hi = min(len(frame_dirs) - 1, ce + args.uturn_drop_buffer)
                    print(f"    frames {cs}-{ce}  "
                          f"(drops {drop_lo}-{drop_hi}, "
                          f"{drop_hi - drop_lo + 1} frames removed)")
            else:
                if not args.no_uturn_cuts:
                    print(f"[segment] No U-turn clusters detected "
                          f"(min_cluster_size={args.uturn_min_cluster_size})")

        if blocks is not None or uturn_clusters:
            specs = plan_segments(
                n_total_frames=len(frame_dirs),
                static_blocks=blocks,
                uturn_clusters=uturn_clusters,
                target_segment_frames=args.segment_frames,
                min_segment_frames=args.min_segment_frames,
                block_overlap_extra=args.block_overlap_extra,
                uturn_drop_buffer=args.uturn_drop_buffer,
            )
            n_uturn = sum(1 for s in specs if s.get("uturn_cut"))
            print(f"[segment] Unified planner produced {len(specs)} segment(s)  "
                  f"({n_uturn} U-turn boundary, "
                  f"{len(specs) - 1 - n_uturn} static-block boundary)")
            for i, s in enumerate(specs):
                tag = "uturn-cut" if s.get("uturn_cut") else "static-overlap"
                print(f"    spec[{i}]: frames {s['seg_start']}-{s['seg_end']-1}  "
                      f"head_overlap={s['head_overlap']}  boundary_with_prev={tag}")
        else:
            cuts     = auto_cuts(frame_dirs, args.segment_frames)
            overlaps = args.overlap_frames
            tag = "no_blocks flag set" if args.no_blocks else "no static_blocks.json"
            print(f"[segment] Legacy auto cuts ({tag}, "
                  f"segment_frames={args.segment_frames}): {cuts}")
            use_legacy = True

    # Output session directory
    if args.output:
        session_dir = Path(args.output)
    else:
        ts          = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_dir = exp_dir.parent.parent / "sessions" / f"session_{ts}"
    session_dir.mkdir(parents=True, exist_ok=True)

    if source_warmup_skip > 0:
        print(f"[segment] Dropping first {source_warmup_skip} warmup frame(s) at seg_000 start")

    if specs is not None:
        build_segments_from_specs(
            frame_dirs, specs, exp_dir, session_dir,
            source_warmup_skip=source_warmup_skip)
    else:
        build_segments(frame_dirs, cuts, overlaps, exp_dir, session_dir,
                       source_warmup_skip=source_warmup_skip)

    print(f"\nNext — run MASt3R on each segment:")
    for seg in sorted(session_dir.glob("seg_*/exp_*")):
        print(f"  python script/extract_poses_mast3r.py --exp_dir {seg}")


if __name__ == "__main__":
    main()
