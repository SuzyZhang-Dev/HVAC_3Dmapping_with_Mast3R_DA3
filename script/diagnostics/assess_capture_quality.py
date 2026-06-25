#!/usr/bin/env python3
"""
assess_capture_quality.py
=========================
Evaluate the quality of a raw OAK-D capture BEFORE running the reconstruction pipeline, so bad captures can be caught/compared early. Reports the same items
used in manual review:

  * frame count, config metadata completeness 
  * motion-trigger breakdown (time / gyro / static_block)
  * static blocks  -> needed for clean GRAVITY ALIGNMENT (0 = problem)
  * U-turn / turn detection from the IMU yaw window
  * image sharpness  (variance-of-Laplacian blur) per frame
  * image brightness (dark / over-exposed)
  * stereo depth validity %
  * warm-up frame detection
  * a VERDICT with ranked warnings

Reads, per capture dir:
  config.txt, static_blocks.json (optional), session_log.csv (optional),
  frames/frame_XXXXXX/{imu.json, mono_left.jpg, depth_stereo.npy}

USAGE
-----
  python assess_capture_quality.py --exp_dir path/to/exp_2026...
  python assess_capture_quality.py --exp_dir A --exp_dir B      # compare 2+ captures
  python assess_capture_quality.py --exp_dir ... --verbose       # full per-frame table

Run in an env with numpy + opencv (e.g. the `mast3r` conda env).
"""
import argparse
import glob
import json
import os

import cv2
import numpy as np

# ─── quality thresholds (tune here) ──────────────────────────────────────────
BLUR_WARN = 150.0     # variance-of-Laplacian below this = motion-blurred
DEPTH_WARN = 25.0     # stereo-valid pixel % below this = depth-starved frame
DARK_WARN = 70.0      # mean gray below this = too dark
BRIGHT_WARN = 210.0   # mean gray above this = washed out / over-exposed (warm-up)
UTURN_DEG = 150.0     # |yaw window| above this = a (near-)U-turn happened


def load_frame_metrics(frame_dir):
    """Return dict of metrics for one frame, or None if unreadable."""
    out = {"idx": int(os.path.basename(frame_dir).split("_")[-1])}
    imu_p = os.path.join(frame_dir, "imu.json")
    if os.path.exists(imu_p):
        im = json.load(open(imu_p))
        out["motion_state"] = im.get("motion_state", "?")
        out["turn_event"] = bool(im.get("turn_event", False))
        out["uturn_event"] = bool(im.get("uturn_event", False))
        out["static_block"] = bool(im.get("static_block", False))
        out["trigger"] = im.get("motion_trigger", "?")
        out["uturn_window"] = im.get("uturn_window_deg", {})  # {x,y,z}
        out["turn_accum"] = im.get("turn_accum_deg", {})
    g = cv2.imread(os.path.join(frame_dir, "mono_left.jpg"), cv2.IMREAD_GRAYSCALE)
    if g is None:  # fall back to rgb
        rgb = cv2.imread(os.path.join(frame_dir, "rgb.jpg"))
        g = cv2.cvtColor(rgb, cv2.COLOR_BGR2GRAY) if rgb is not None else None
    if g is not None:
        out["blur"] = float(cv2.Laplacian(g, cv2.CV_64F).var())
        out["bright"] = float(g.mean())
    dp = os.path.join(frame_dir, "depth_stereo.npy")
    if os.path.exists(dp):
        d = np.load(dp)
        out["depth_valid"] = float(100 * np.mean((d > 0) & np.isfinite(d)))
    return out


def dominant_yaw_axis(rows):
    """Pick the IMU axis that accumulates the most rotation (= heading/yaw)."""
    best, best_rng = "y", -1
    for ax in ("x", "y", "z"):
        vals = [r["uturn_window"].get(ax, 0.0) for r in rows if r.get("uturn_window")]
        if not vals:
            continue
        rng = max(vals) - min(vals)
        if rng > best_rng:
            best, best_rng = ax, rng
    return best


def stat(vals):
    a = np.asarray([v for v in vals if v is not None], float)
    if a.size == 0:
        return (float("nan"),) * 3
    return float(a.min()), float(np.median(a)), float(a.max())


def assess(exp_dir, verbose=False):
    name = os.path.basename(os.path.normpath(exp_dir))
    print("=" * 64)
    print(f"CAPTURE QUALITY REPORT  ::  {name}")
    print("=" * 64)

    # config
    cfg = {}
    cfg_p = os.path.join(exp_dir, "config.txt")
    if os.path.exists(cfg_p):
        for ln in open(cfg_p):
            if ":" in ln:
                k, v = ln.split(":", 1)
                cfg[k.strip()] = v.strip()
    empty_meta = [k for k in ("scene_type", "lighting", "note") if k in cfg and not cfg[k]]

    # static blocks
    sb = {"n_static_blocks": 0, "static_blocks": []}
    sb_p = os.path.join(exp_dir, "static_blocks.json")
    if os.path.exists(sb_p):
        sb = json.load(open(sb_p))

    # frames
    frame_dirs = sorted(glob.glob(os.path.join(exp_dir, "frames", "frame_*")))
    rows = [m for m in (load_frame_metrics(fd) for fd in frame_dirs) if m]
    n = len(rows)
    if n == 0:
        print("  No readable frames found.")
        return None

    yaw = dominant_yaw_axis(rows)
    yaw_win = [r["uturn_window"].get(yaw, 0.0) for r in rows if r.get("uturn_window")]
    peak = max(yaw_win, key=abs) if yaw_win else 0.0
    n_uturn = sum(r.get("uturn_event", False) for r in rows)
    n_turn = sum(r.get("turn_event", False) for r in rows)
    n_static = sum(r.get("static_block", False) for r in rows)

    blur = [r.get("blur") for r in rows]
    bright = [r.get("bright") for r in rows]
    depthv = [r.get("depth_valid") for r in rows]

    trig = {}
    for r in rows:
        trig[r.get("trigger", "?")] = trig.get(r.get("trigger", "?"), 0) + 1

    # ── summary ──
    print(f"Frames                : {n}")
    print(f"Config capture_fps    : {cfg.get('capture_fps', '?')}  "
          f"depth_source={cfg.get('depth_source', '?')}")
    print(f"Motion triggers       : " +
          ", ".join(f"{k}={v}" for k, v in sorted(trig.items())))
    print(f"Static blocks         : {sb.get('n_static_blocks', 0)} block(s), "
          f"{n_static} frames  "
          + " ".join(f"[{b['first_frame']}-{b['last_frame']}]"
                     for b in sb.get("static_blocks", [])))
    print(f"Turn / U-turn         : yaw-axis={yaw.upper()}, "
          f"window peak={peak:+.0f}deg, uturn_frames={n_uturn}, turn_events={n_turn}")
    b0, b1, b2 = stat(blur)
    print(f"Blur (Laplacian var)  : min {b0:.0f} / median {b1:.0f} / max {b2:.0f}   "
          f"(<{BLUR_WARN:.0f}: {sum(v is not None and v < BLUR_WARN for v in blur)} frames)")
    r0, r1, r2 = stat(bright)
    print(f"Brightness            : min {r0:.0f} / median {r1:.0f} / max {r2:.0f}   "
          f"(dark<{DARK_WARN:.0f}: {sum(v is not None and v < DARK_WARN for v in bright)}, "
          f"bright>{BRIGHT_WARN:.0f}: {sum(v is not None and v > BRIGHT_WARN for v in bright)})")
    d0, d1, d2 = stat(depthv)
    print(f"Depth valid %         : min {d0:.1f} / median {d1:.1f} / max {d2:.1f}   "
          f"(<{DEPTH_WARN:.0f}%: {sum(v is not None and v < DEPTH_WARN for v in depthv)} frames)")

    # ── per-frame flags ──
    def flags(r):
        f = []
        if r.get("blur") is not None and r["blur"] < BLUR_WARN:
            f.append("BLUR")
        if r.get("depth_valid") is not None and r["depth_valid"] < DEPTH_WARN:
            f.append("LOWDEPTH")
        if r.get("bright") is not None and r["bright"] < DARK_WARN:
            f.append("DARK")
        if r.get("bright") is not None and r["bright"] > BRIGHT_WARN:
            f.append("OVEREXP")
        if r.get("uturn_event"):
            f.append("UTURN")
        return f

    flagged = [(r, flags(r)) for r in rows]
    show = [(r, f) for r, f in flagged if (verbose or f)]
    if show:
        print(f"\n{'frame':>5} {'state':>11} {'yaw_win':>8} {'blur':>5} "
              f"{'bright':>6} {'depth%':>6}  flags")
        for r, f in show:
            print(f"{r['idx']:5d} {r.get('motion_state', '?'):>11} "
                  f"{r['uturn_window'].get(yaw, 0.0):8.1f} "
                  f"{r.get('blur', 0):5.0f} {r.get('bright', 0):6.0f} "
                  f"{r.get('depth_valid', 0):6.1f}  {' '.join(f)}")

    # ── verdict ──
    warns = []
    if n_static == 0:
        warns.append("CRITICAL: 0 static frames -> gravity alignment will be "
                     "degraded. Pause 2-3s at start/end (and mid-path) next time.")
    elif n_static < 8:
        warns.append(f"LOW: only {n_static} static frames -> verify "
                     "gravity_alignment.json sample count after processing.")
    nb = sum(v is not None and v < BLUR_WARN for v in blur)
    if nb > 0:
        warns.append(f"{nb} motion-blurred frame(s) (blur<{BLUR_WARN:.0f}); "
                     "check pose stability there (usually the turn).")
    nd = sum(v is not None and v < DEPTH_WARN for v in depthv)
    if nd > 0:
        warns.append(f"{nd} depth-starved frame(s) (<{DEPTH_WARN:.0f}% valid).")
    if rows[0].get("bright", 0) > BRIGHT_WARN or rows[0].get("depth_valid", 100) < DEPTH_WARN:
        warns.append("frame 0 looks like a warm-up frame -> skip it "
                     "(warmup_skip_frames).")
    if abs(peak) >= UTURN_DEG:
        warns.append(f"contains a ~{abs(peak):.0f}deg U-turn -> hardest segment "
                     "for pose; rely on segmentation + loop closure across it.")
    if empty_meta:
        warns.append(f"config metadata empty: {', '.join(empty_meta)}.")

    print("\nVERDICT:")
    if warns:
        for w in warns:
            print(f"  - {w}")
    else:
        print("  - no major issues detected.")
    print("=" * 64 + "\n")

    return {
        "name": name, "frames": n, "static_frames": n_static,
        "blur_med": b1, "blur_bad": nb, "depth_med": d1, "depth_bad": nd,
        "uturn_peak": peak, "n_warnings": len(warns),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_dir", action="append", required=True,
                    help="capture directory (repeat to compare multiple)")
    ap.add_argument("--verbose", action="store_true",
                    help="print every frame, not just flagged ones")
    args = ap.parse_args()

    summaries = []
    for ed in args.exp_dir:
        s = assess(ed, verbose=args.verbose)
        if s:
            summaries.append(s)

    if len(summaries) > 1:
        print("COMPARISON")
        print(f"{'capture':>24} {'frames':>7} {'static':>7} {'blurMed':>8} "
              f"{'blurBad':>8} {'depthMed':>9} {'uturn':>7} {'warns':>6}")
        for s in summaries:
            print(f"{s['name'][:24]:>24} {s['frames']:7d} {s['static_frames']:7d} "
                  f"{s['blur_med']:8.0f} {s['blur_bad']:8d} {s['depth_med']:9.1f} "
                  f"{s['uturn_peak']:+7.0f} {s['n_warnings']:6d}")


if __name__ == "__main__":
    main()
