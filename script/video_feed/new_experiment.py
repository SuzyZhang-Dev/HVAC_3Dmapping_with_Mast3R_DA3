#!/usr/bin/env python3
"""
new_experiment.py
-----------------
Create a new experiment folder under data/experiments/ with the correct
structure, and optionally copy a video into raw_videos/.

Usage:
    # Auto-detect next experiment number:
    python new_experiment.py

    # Attach a video and add a note:
    python new_experiment.py --video ~/Desktop/corridor_test.mp4 --note "Indoor corridor, 2x speed"

    # Force a specific ID:
    python new_experiment.py --id exp_005 --video path/to/video.mp4

Output structure created:
    data/
    ├── experiments/
    │   └── exp_NNN/
    │       ├── frames/
    │       ├── mast3r_output/
    │       ├── da3_output/
    │       ├── final_output/
    │       ├── eval/                  ← for evaluate_quality.py output
    │       └── config.txt             ← auto-filled with metadata
    └── raw_videos/
        └── exp_NNN_<original_name>    ← copied here if --video given
"""

import argparse
import os
import shutil
import sys
from datetime import datetime
from pathlib import Path


# ── Project root detection ───────────────────────────────────────────────────
# Walk up from this script's location until we find the HVAC_Mapping folder.
def find_project_root() -> Path:
    candidates = [
        Path(__file__).resolve().parent.parent,          # script/ → HVAC_Mapping/
        Path.cwd(),
        Path.cwd().parent,
    ]
    for c in candidates:
        if (c / "data" / "experiments").exists():
            return c
        if c.name == "HVAC_Mapping":
            return c
    # Fallback: use cwd
    print("[WARN] Could not auto-detect project root. Using current directory.")
    return Path.cwd()


# ── Sub-directories every experiment needs ──────────────────────────────────
SUBDIRS = [
    "frames",
    "mast3r_output",
    "final_output",
    "eval",
]


def next_exp_id(exp_root: Path) -> str:
    """Return the next available exp_NNN string (zero-padded to 3 digits)."""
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


def write_config(exp_dir: Path, exp_id: str,
                 video_path: str | None, note: str):
    """Write a human-readable config.txt into the experiment folder."""
    lines = [
        f"experiment_id  : {exp_id}",
        f"created_at     : {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"note           : {note or '(none)'}",
        f"video_source   : {video_path or '(not provided)'}",
        "",
        "# Pipeline parameters (fill in after running each step)",
        "extract_fps        : ",
        "extract_max_frames : ",
        "mast3r_image_size  : 512",
        "mast3r_optim_level : refine+depth",
        "mast3r_scenegraph  : complete",
        "da3_model          : DA3-SMALL",
        "",
        "# Results (fill in after evaluate_quality.py)",
        "pose_check_result  : ",
        "depth_scale_result : ",
        "overall_verdict    : ",
        "",
        "# Notes",
        "scene_type         : ",   # e.g. straight / corner / variable_width
        "lighting           : ",   # e.g. indoor_bright / dark_simulated
        "duct_diameter_mm   : ",
    ]
    config_path = exp_dir / "config.txt"
    config_path.write_text("\n".join(lines))
    print(f"  config.txt  → {config_path}")


def create_experiment(exp_id: str, project_root: Path,
                      video_src: str | None, note: str):
    exp_root  = project_root / "data" / "experiments"
    raw_root  = project_root / "data" / "raw_videos"
    exp_dir   = exp_root / exp_id

    # Guard: don't overwrite
    if exp_dir.exists():
        print(f"[ERROR] {exp_dir} already exists. Use a different --id or delete it first.")
        sys.exit(1)

    print(f"\nCreating experiment: {exp_id}")
    print(f"  Location: {exp_dir}\n")

    # Create subdirectories
    for sub in SUBDIRS:
        (exp_dir / sub).mkdir(parents=True, exist_ok=True)
        print(f"  mkdir  {sub}/")

    # Copy video
    video_final = None
    if video_src:
        raw_root.mkdir(parents=True, exist_ok=True)
        src  = Path(video_src).expanduser().resolve()
        if not src.exists():
            print(f"[WARN] Video not found: {src}  (skipping copy)")
        else:
            dest = raw_root / f"{exp_id}_{src.name}"
            shutil.copy2(src, dest)
            video_final = str(dest)
            print(f"\n  video  → {dest}")

    # Write config
    write_config(exp_dir, exp_id, video_final, note)

    # Print next-step instructions
    print(f"""
{'='*55}
✅  Experiment {exp_id} ready.

Next steps:
  1. Extract frames: NNN = experiment id
     python script/video_feed/extract_frames_from_video.py --exp_dir data/experiments/exp_NNN --fps n

  2. Run MASt3R:
     python script/extract_poses_mast3r.py  --exp_dir data/experiments/exp_NNN
     (edit IMAGE_DIR / OUTPUT_DIR inside the script to point to {exp_id})

  3. Run DA3:
     python script/generate_depth_da3.py  --exp_dir data/experiments/exp_NNN
     (edit FRAMES_DIR / OUTPUT_DIR to point to {exp_id})

  4. Back-project:
     python script/back_projection.py  --exp_dir data/experiments/exp_NNN
     (edit paths to point to {exp_id})

  5. Evaluate:
     python script/diagnostics/evaluate_quality.py \\
       --exp_dir data/experiments/{exp_id}
{'='*55}
""")


def main():
    parser = argparse.ArgumentParser(
        description="Create a new experiment folder with the correct structure.")
    parser.add_argument("--video", default=None,
                        help="Path to raw video file (will be copied to raw_videos/)")
    parser.add_argument("--note", default="",
                        help="Short description of this experiment")
    parser.add_argument("--id", default=None,
                        help="Force a specific experiment ID, e.g. exp_005 (default: auto)")
    parser.add_argument("--root", default=None,
                        help="Project root directory (default: auto-detect)")
    args = parser.parse_args()

    project_root = Path(args.root).resolve() if args.root else find_project_root()
    exp_root     = project_root / "data" / "experiments"

    exp_id = args.id if args.id else next_exp_id(exp_root)

    create_experiment(exp_id, project_root, args.video, args.note)


if __name__ == "__main__":
    main()
