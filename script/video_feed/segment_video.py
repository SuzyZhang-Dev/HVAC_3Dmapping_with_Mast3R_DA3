#!/usr/bin/env python3
"""
segment_video.py
----------------
Split a long video into overlapping segments for independent reconstruction,
then stitch via ICP.

An operator watches the video and marks cut points using mm:ss timestamps.
Adjacent segments should share 5-10 seconds of overlap.

Usage:
    python script/video_feed/segment_video.py \\
        --video ~/videos/pipe_2min.mp4 \\
        --segments "0:00-0:35, 0:30-1:15, 1:10-2:00, 1:55-2:40" \\
        --note "Building A, 4-inch duct, second floor"

    # Custom session name:
    python script/video_feed/segment_video.py \\
        --video ~/videos/pipe_2min.mp4 \\
        --segments "0:00-0:35, 0:30-1:15" \\
        --session_name pipe_A

Output:
    data/sessions/session_<YYYYMMDD_HHMMSS>[_<name>]/
        session_manifest.json
        seg_000/exp_NNN/   (standard experiment dir + trimmed video)
        seg_001/exp_NNN/
        ...

The session_manifest.json is compatible with stitch_pointclouds_video.py --session_dir.
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path


# ── Project root detection (same logic as new_experiment.py) ─────────────────

def find_project_root() -> Path:
    candidates = [
        Path(__file__).resolve().parent.parent,
        Path.cwd(),
        Path.cwd().parent,
    ]
    for c in candidates:
        if (c / "data" / "experiments").exists():
            return c
        # hardcoded path.
        if c.name == "HVAC_Mapping":
            return c
    print("[WARN] Could not auto-detect project root. Using current directory.")
    return Path.cwd()


# ── Experiment directory structure (matches new_experiment.py) ───────────────

SUBDIRS = ["frames", "mast3r_output", "final_output", "eval"]


def next_exp_id(exp_root: Path) -> str:
    existing = []
    if exp_root.exists():
        for d in exp_root.iterdir():
            if d.is_dir() and d.name.startswith("exp_"):
                try:
                    existing.append(int(d.name.split("_")[1]))
                except ValueError:
                    pass
    n = max(existing, default=0) + 1
    return f"exp_{n:03d}"


def write_config(exp_dir: Path, exp_id: str, video_path: str,
                 note: str, segment_index: int, time_range: str):
    lines = [
        f"experiment_id  : {exp_id}",
        f"created_at     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"note           : {note or '(none)'}",
        f"video_source   : {video_path}",
        f"segment_index  : {segment_index}",
        f"segment_range  : {time_range}",
        "",
        "# Pipeline parameters",
        "extract_fps        : ",
        "extract_max_frames : ",
        "mast3r_image_size  : 512",
        "mast3r_optim_level : refine+depth",
        "mast3r_scenegraph  : swin-12",
        "mast3r_matching_conf_thr : 0.0",
        "da3_model          : DA3-LARGE",
        "",
        "# Results (auto-written by pipeline scripts)",
        "pose_check_result  : ",
        "depth_scale_result : ",
        "overall_verdict    : ",
        "",
        "# Notes",
        "scene_type         : ",
        "lighting           : ",
        "duct_diameter_mm   : ",
    ]
    (exp_dir / "config.txt").write_text("\n".join(lines))


# ── Time parsing ─────────────────────────────────────────────────────────────

def parse_time(s: str) -> float:
    """Parse mm:ss or m:ss into seconds. Also accepts plain seconds."""
    s = s.strip()
    m = re.match(r'^(\d+):(\d{1,2})$', s)
    if m:
        return int(m.group(1)) * 60 + int(m.group(2))
    try:
        return float(s)
    except ValueError:
        raise ValueError(f"Cannot parse time '{s}'. Use mm:ss format (e.g. 1:30)")


def format_time(seconds: float) -> str:
    """Format seconds as m:ss for display."""
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m}:{s:02d}"


def parse_segments(segments_str: str) -> list[tuple[float, float]]:
    """Parse segment string like '0:00-0:35, 0:30-1:15' into [(start, end), ...]."""
    segments = []
    for part in segments_str.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" not in part:
            raise ValueError(f"Segment '{part}' missing '-'. Use format start-end (e.g. 0:00-0:35)")
        start_str, end_str = part.split("-", 1)
        start = parse_time(start_str)
        end = parse_time(end_str)
        if end <= start:
            raise ValueError(f"Segment end ({format_time(end)}) must be after start ({format_time(start)})")
        segments.append((start, end))
    return segments


# ── Overlap validation ───────────────────────────────────────────────────────

def validate_overlaps(segments: list[tuple[float, float]], min_overlap: float = 5.0):
    """Check that consecutive segments have sufficient overlap."""
    issues = []
    for i in range(len(segments) - 1):
        _, end_a = segments[i]
        start_b, _ = segments[i + 1]
        overlap = end_a - start_b
        if overlap < 0:
            issues.append(
                f"  seg_{i:03d} ends at {format_time(end_a)} but "
                f"seg_{i+1:03d} starts at {format_time(start_b)} — GAP of {-overlap:.0f}s, no overlap!"
            )
        elif overlap < min_overlap:
            issues.append(
                f"  seg_{i:03d} / seg_{i+1:03d}: overlap is only {overlap:.0f}s "
                f"(recommended >= {min_overlap:.0f}s)"
            )
    return issues


# ── Video trimming ───────────────────────────────────────────────────────────

def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds using ffprobe."""
    result = subprocess.run(
        ["ffprobe", "-v", "quiet", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", video_path],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"ffprobe failed on {video_path}: {result.stderr}")
    return float(result.stdout.strip())


def trim_video(input_path: str, output_path: str, start: float, end: float):
    """Trim video segment using ffmpeg (re-encode for frame-accurate cuts)."""
    duration = end - start
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}",
        "-i", input_path,
        "-t", f"{duration:.3f}",
        "-c:v", "libx264", "-preset", "fast", "-crf", "18",
        "-an",  # drop audio
        output_path,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg trim failed: {result.stderr[-500:]}")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Split a long video into overlapping segments for reconstruction"
    )
    parser.add_argument("--video", required=True,
                        help="Path to source video file")
    parser.add_argument("--segments", required=True,
                        help='Time ranges, e.g. "0:00-0:35, 0:30-1:15, 1:10-2:00"')
    parser.add_argument("--note", default="",
                        help="Description of this session")
    parser.add_argument("--session_name", default=None,
                        help="Optional suffix for session directory name")
    parser.add_argument("--min_overlap", type=float, default=5.0,
                        help="Minimum overlap in seconds to warn (default: 5)")
    parser.add_argument("--session_dir", default=None,
                        help="Append segments to an existing session directory "
                             "(instead of creating a new one)")
    parser.add_argument("--seg_prefix", default=None,
                        help="Custom segment name prefix (e.g. seg_002a). "
                             "Only works with --session_dir.")
    parser.add_argument("--root", default=None,
                        help="Project root directory (default: auto-detect)")
    args = parser.parse_args()

    # Resolve paths
    project_root = Path(args.root).resolve() if args.root else find_project_root()
    video_path = Path(args.video).expanduser().resolve()
    if not video_path.exists():
        print(f"[ERROR] Video not found: {video_path}")
        sys.exit(1)

    # Parse segments
    try:
        segments = parse_segments(args.segments)
    except ValueError as e:
        print(f"[ERROR] {e}")
        sys.exit(1)

    if len(segments) < 1:
        print("[ERROR] Need at least 1 segment.")
        sys.exit(1)

    if len(segments) < 2 and not args.session_dir:
        print("[ERROR] Need at least 2 segments for a new session. "
              "Use --session_dir to append a single segment to an existing session.")
        sys.exit(1)

    # Validate video duration
    try:
        duration = get_video_duration(str(video_path))
    except RuntimeError as e:
        print(f"[WARN] {e}")
        duration = None

    if duration:
        for i, (start, end) in enumerate(segments):
            if end > duration + 0.5:
                print(f"[ERROR] seg_{i:03d} end ({format_time(end)}) exceeds "
                      f"video duration ({format_time(duration)})")
                sys.exit(1)

    # Validate overlaps
    issues = validate_overlaps(segments, args.min_overlap)
    if issues:
        print("\n[WARN] Overlap issues:")
        for issue in issues:
            print(issue)
        print()

    # Create or reuse session directory
    existing_manifest = None
    if args.session_dir:
        session_dir = Path(args.session_dir).resolve()
        if not session_dir.exists():
            print(f"[ERROR] Session directory not found: {session_dir}")
            sys.exit(1)
        # Load existing manifest to determine next segment index
        manifest_path = session_dir / "segments.json"
        if manifest_path.exists():
            with open(manifest_path) as f:
                existing_manifest = json.load(f)
    else:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        session_name = f"session_{ts}"
        if args.session_name:
            session_name += f"_{args.session_name}"
        sessions_root = project_root / "data" / "sessions"
        session_dir = sessions_root / session_name
        session_dir.mkdir(parents=True, exist_ok=True)

    # Copy source video to session (skip if already there)
    raw_video_dest = session_dir / video_path.name
    if not raw_video_dest.exists():
        shutil.copy2(video_path, raw_video_dest)

    exp_root = project_root / "data" / "experiments"

    # Determine starting segment index
    if existing_manifest:
        next_seg_idx = max(s["segment_index"] for s in existing_manifest["segments"]) + 1
    else:
        next_seg_idx = 0

    # Print plan
    mode = "Appending to" if args.session_dir else "Session"
    print(f"\n{mode} : {session_dir}")
    print(f"Video   : {video_path.name} ({format_time(duration) if duration else '?'})")
    print(f"Segments: {len(segments)} (starting at index {next_seg_idx})\n")

    manifest_segments = []

    for i, (start, end) in enumerate(segments):
        seg_idx = next_seg_idx + i
        if args.seg_prefix and len(segments) == 1:
            seg_name = args.seg_prefix
        elif args.seg_prefix:
            seg_name = f"{args.seg_prefix}_{i}"
        else:
            seg_name = f"seg_{seg_idx:03d}"
        seg_dir = session_dir / seg_name
        exp_id = next_exp_id(exp_root)
        exp_dir = seg_dir / exp_id

        # Create experiment structure
        for sub in SUBDIRS:
            (exp_dir / sub).mkdir(parents=True, exist_ok=True)

        # Also register in global experiments dir (symlink for discoverability)
        exp_root.mkdir(parents=True, exist_ok=True)
        global_link = exp_root / exp_id
        if not global_link.exists():
            global_link.symlink_to(exp_dir.resolve())

        # Trim video
        time_range = f"{format_time(start)}-{format_time(end)}"
        trimmed_name = f"{exp_id}_{video_path.stem}_{time_range.replace(':', '')}.mp4"
        trimmed_path = exp_dir / trimmed_name

        print(f"  seg_{i:03d}  {time_range}  ({end - start:.0f}s)  ->  {exp_id}")
        trim_video(str(video_path), str(trimmed_path), start, end)

        # Write config
        write_config(exp_dir, exp_id, str(trimmed_path), args.note, i, time_range)

        # Compute overlap with previous segment
        overlap_sec = 0.0
        if i > 0:
            _, prev_end = segments[i - 1]
            overlap_sec = max(0.0, prev_end - start)

        manifest_segments.append({
            "segment_index": i,
            "segment_dir": seg_name,
            "exp_dir": str(exp_dir.resolve()),
            "exp_id": exp_id,
            "start_sec": start,
            "end_sec": end,
            "duration_sec": end - start,
            "time_range": time_range,
            "video_file": str(trimmed_path),
            "overlap_with_prev_sec": overlap_sec,
            "frame_count": 0,
        })

    # Write session manifest (compatible with stitch_pointclouds_video.py)
    if existing_manifest:
        # Append to existing manifest
        manifest = existing_manifest
        manifest["segments"].extend(manifest_segments)
        manifest["segment_count"] = len(manifest["segments"])
        manifest["updated_at"] = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    else:
        manifest = {
            "session_dir": str(session_dir.resolve()),
            "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "source_video": str(video_path),
            "video_duration_sec": duration,
            "note": args.note,
            "segment_count": len(segments),
            "overlap_frames": 5,  # default for stitch; actual overlap is time-based
            "segments": manifest_segments,
        }

    manifest_path = session_dir / "segments.json"
    with open(manifest_path, "w") as f:
        json.dump(manifest, f, indent=2)

    # Print summary and next steps
    print(f"\n{'='*60}")
    print(f"Session ready: {session_dir}")
    print(f"Manifest     : {manifest_path}")
    print(f"\nNext: run the pipeline on each segment:")
    print()
    for seg in manifest_segments:
        exp = seg["exp_id"]
        d = seg["exp_dir"]
        print(f"  # --- {seg['segment_dir']} ({seg['time_range']}) ---")
        print(f"  python script/video_feed/extract_frames_from_video.py --exp_dir {d} --adaptive")
        print(f"  python script/extract_poses_mast3r.py      --exp_dir {d}")
        print(f"  python script/generate_depth_da3.py        --exp_dir {d}")
        print(f"  python script/back_projection.py           --exp_dir {d}")
        print(f"  python script/diagnostics/evaluate_quality.py          --exp_dir {d}")
        print()

    print(f"  # --- Stitch all segments ---")
    print(f"  python script/video_feed/stitch_pointclouds_video.py --session_dir {session_dir}")
    print(f"{'='*60}")


if __name__ == "__main__":
    main()
