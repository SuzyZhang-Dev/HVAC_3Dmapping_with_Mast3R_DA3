#!/usr/bin/env python3
"""
suggest_reextract.py
--------------------
Diagnose pose jumps from evaluate_quality.py results, trace them back to
original video frames via frame_map.json, and output a ready-to-use
--force_frames command for iterative refinement.

Prerequisites:
  1. extract_frames_from_video.py must have been run (produces frame_map.json)
  2. extract_poses_mast3r.py must have been run (produces poses.npy)
  3. evaluate_quality.py must have been run (produces quality_report.txt)

Usage:
    python script/video_feed/suggest_reextract.py --exp_dir data/experiments/exp_014

Options:
    --max_step   Float — step threshold in metres (default: 0.5)
    --max_rot    Float — rotation threshold in degrees (default: 45.0)
    --insert_n   Int   — how many frames to suggest between each jump pair (default: 3)
"""

import argparse
import json
import sys
import numpy as np
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from exp_config import load_config, get_paths, print_config


def rotation_angle_deg(R):
    cos_val = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_val))


def main():
    parser = argparse.ArgumentParser(
        description="Diagnose pose jumps and suggest force-insert frames.")
    parser.add_argument("--exp_dir",  required=True)
    parser.add_argument("--max_step", type=float, default=0.5,
                        help="Step size threshold in metres (default: 0.5)")
    parser.add_argument("--max_rot",  type=float, default=45.0,
                        help="Rotation threshold in degrees (default: 45.0)")
    parser.add_argument("--insert_n", type=int,   default=3,
                        help="Number of frames to suggest per gap (default: 3)")
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    print_config(cfg)

    # ── Load frame_map.json ──────────────────────────────────────────────
    map_path = paths["frames_dir"] / "frame_map.json"
    if not map_path.exists():
        print(f"[ERROR] frame_map.json not found in {paths['frames_dir']}")
        print(f"        Re-run extract_frames_from_video.py (latest version)")
        print(f"        to generate it.")
        sys.exit(1)

    frame_map = json.loads(map_path.read_text())
    # Build sorted list: [(saved_idx, orig_idx, bundle_name, info), ...]
    entries = []
    for bundle_name, info in sorted(frame_map.items()):
        saved_idx = int(bundle_name.split("_")[1])
        entries.append((saved_idx, info["orig_idx"], bundle_name, info))
    entries.sort(key=lambda e: e[0])

    print(f"Loaded frame_map.json: {len(entries)} frames")

    # ── Load poses ───────────────────────────────────────────────────────
    poses_path = paths["poses_npy"]
    if not poses_path.exists():
        print(f"[ERROR] poses.npy not found — run extract_poses_mast3r.py first.")
        sys.exit(1)

    poses = np.load(str(poses_path))
    N = min(poses.shape[0], len(entries))
    print(f"Loaded {poses.shape[0]} poses, using {N} (matched to frame_map)")

    # ── Detect jumps ─────────────────────────────────────────────────────
    jumps = []
    for i in range(N - 1):
        t_i = poses[i][:3, 3]
        t_j = poses[i + 1][:3, 3]
        step_m  = float(np.linalg.norm(t_j - t_i))
        R_rel   = poses[i + 1][:3, :3].T @ poses[i][:3, :3]
        rot_deg = rotation_angle_deg(R_rel)

        if step_m > args.max_step or rot_deg > args.max_rot:
            saved_i, orig_i = entries[i][0], entries[i][1]
            saved_j, orig_j = entries[i + 1][0], entries[i + 1][1]
            gap = orig_j - orig_i
            jumps.append({
                "saved_i": saved_i, "saved_j": saved_j,
                "orig_i":  orig_i,  "orig_j":  orig_j,
                "step_m":  step_m,  "rot_deg": rot_deg,
                "gap":     gap,
            })

    if not jumps:
        print(f"\n✅  No pose jumps detected (step < {args.max_step}m, "
              f"rot < {args.max_rot}°).")
        print(f"    Pipeline looks good — proceed to DA3 / back-projection.")
        return

    # ── Print diagnostics ────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  POSE JUMP DIAGNOSTICS")
    print(f"{'='*60}")
    print(f"  Thresholds: step > {args.max_step}m  OR  rot > {args.max_rot}°")
    print(f"  Jumps found: {len(jumps)}")
    print()

    all_suggestions = []

    for j in jumps:
        print(f"  ⚠  frame_{j['saved_i']:06d} → frame_{j['saved_j']:06d}  "
              f"step={j['step_m']:.2f}m  rot={j['rot_deg']:.1f}°")
        print(f"      Original video frames: {j['orig_i']} → {j['orig_j']}  "
              f"(gap = {j['gap']} frames)")

        if j['gap'] <= 1:
            print(f"      No room to insert frames (consecutive in video).")
            print(f"      This jump is likely a genuine scene discontinuity.")
            continue

        # Suggest evenly spaced frames within the gap
        n_insert = min(args.insert_n, j['gap'] - 1)
        step = j['gap'] / (n_insert + 1)
        suggestions = [int(round(j['orig_i'] + step * (k + 1)))
                       for k in range(n_insert)]

        # Don't suggest frames that already exist
        existing_orig = {e[1] for e in entries}
        suggestions = [s for s in suggestions if s not in existing_orig]

        if suggestions:
            print(f"      Suggested inserts ({len(suggestions)}): {suggestions}")
            all_suggestions.extend(suggestions)
        else:
            print(f"      All candidate positions already have frames.")

    # ── Output the command ───────────────────────────────────────────────
    if all_suggestions:
        all_suggestions = sorted(set(all_suggestions))
        force_str = ",".join(str(s) for s in all_suggestions)

        print(f"\n{'='*60}")
        print(f"  SUGGESTED COMMAND")
        print(f"{'='*60}")
        print(f"\n  python script/video_feed/extract_frames_from_video.py \\")
        print(f"    --exp_dir {args.exp_dir} \\")
        print(f"    --force_frames {force_str}")
        print()
        print(f"  Then re-run MASt3R and evaluate:")
        print(f"    python script/extract_poses_mast3r.py --exp_dir {args.exp_dir}")
        print(f"    python script/diagnostics/evaluate_quality.py     --exp_dir {args.exp_dir}")
        print(f"    python script/video_feed/suggest_reextract.py    --exp_dir {args.exp_dir}")
        print()

        # Also write to a file for scripting
        suggest_path = paths["eval_dir"] / "suggested_force_frames.txt"
        paths["eval_dir"].mkdir(exist_ok=True)
        suggest_path.write_text(force_str + "\n")
        print(f"  Written to: {suggest_path}")
    else:
        print(f"\n  No insertable positions found. Consider:")
        print(f"    - Re-recording the video with slower camera motion at turns")
        print(f"    - Using a higher --sample_fps in the initial extraction")


if __name__ == "__main__":
    main()
