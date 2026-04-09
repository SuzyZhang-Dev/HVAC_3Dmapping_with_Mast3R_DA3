#!/usr/bin/env python3
"""
Adaptive capture for OAK-D Lite on Jetson — with auto-segmentation.

Uses the Myriad X VPU's FeatureTracker to detect camera motion in real-time.
Turns and fast movement trigger denser frame saving; straight/static scenes
save at a lower fallback rate. Zero extra CPU/GPU cost on Jetson — all
feature tracking runs on the camera chip.

Auto-segmentation:
    Every --segment_size frames (default 45), the script automatically starts
    a new experiment directory. The last --overlap_frames (default 5) frames
    from the previous segment are copied into the beginning of the new segment,
    providing visual overlap for downstream point cloud stitching (ICP).
    A segments.json manifest is written to the base output directory linking
    all segments from a single capture session.

Directory layout (pipeline.md compatible):
    <OUTPUT_DIR>/
        session_<YYYYMMDD_HHMMSS>/
            segments.json               ← manifest linking all segments
            seg_000/
                exp_<ts>/               ← standard experiment dir
                    config.txt
                    frames/frame_NNNNNN/{rgb.jpg, mono_left.jpg, ...}
                    session_log.csv
            seg_001/
                exp_<ts>/
                    ...

Usage:
    python3 capture_adaptive.py [options]

    --output            Base output directory       (default: /home/iml/oakd_capture)
    --fps               OAK-D hardware capture FPS  (default: 30)
    --max_frames        Stop after N total frames   (default: 0 = unlimited, stop with Ctrl+C)
    --delay             Countdown before capture     (default: 0)
    --motion_threshold  Mean px displacement to trigger save (default: 10.0)
    --min_save_fps      Fallback save rate for static scenes (default: 1)
    --max_save_fps      Max save rate cap during motion       (default: 8)
    --segment_size      Frames per segment before auto-split  (default: 45)
    --overlap_frames    Overlap frames copied to next segment (default: 5)

Example — adaptive capture with auto-segmentation:
    python3 capture_adaptive.py --delay 5 --segment_size 45 --overlap_frames 5

Requirements:
    pip install depthai numpy opencv-python
"""

import argparse
import csv
import json
import math
import queue
import shutil
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai
import numpy as np

# ── Defaults ──────────────────────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR      = "/home/iml/oakd_capture"
DEFAULT_FPS             = 30
DEFAULT_MAX_FRAMES      = 0       # 0 = unlimited (stop with Ctrl+C or segment limit)
DEFAULT_DELAY           = 0
DEFAULT_MOTION_THRESH   = 10.0
DEFAULT_MIN_SAVE_FPS    = 1
DEFAULT_MAX_SAVE_FPS    = 8
DEFAULT_SEGMENT_SIZE    = 45
DEFAULT_OVERLAP_FRAMES  = 5
WRITER_QUEUE_SIZE       = 60

# ── Graceful shutdown ─────────────────────────────────────────────────────────
_stop_event = threading.Event()

def _handle_signal(sig, frame):
    print("\n[capture] Stop signal received, flushing writer queue...")
    _stop_event.set()

signal.signal(signal.SIGINT,  _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ── Background writer ────────────────────────────────────────────────────────
def writer_thread(write_queue: queue.Queue, stats: dict):
    while True:
        try:
            item = write_queue.get(timeout=0.5)
        except queue.Empty:
            if _stop_event.is_set():
                break
            continue
        if item is None:
            break
        frame_type, path, data = item
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if frame_type == "jpg":
                cv2.imwrite(str(path), data, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:
                np.save(str(path), data)
            stats["written"] += 1
        except Exception as e:
            print(f"[writer] ERROR saving {path}: {e}", file=sys.stderr)
            stats["errors"] += 1
        finally:
            write_queue.task_done()


# ── OAK-D pipeline with FeatureTracker ───────────────────────────────────────
def build_pipeline(fps: int):
    pipeline = dai.Pipeline()

    rgb_cam    = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    mono_left  = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    mono_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DENSITY)
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(False)
    stereo.setSubpixel(False)

    mono_left.requestFullResolutionOutput(fps=fps).link(stereo.left)
    mono_right.requestFullResolutionOutput(fps=fps).link(stereo.right)

    feature_tracker = pipeline.create(dai.node.FeatureTracker)
    mono_left.requestFullResolutionOutput(fps=fps).link(feature_tracker.inputImage)

    rgb_queue     = rgb_cam.requestOutput(size=(1920, 1080), fps=fps).createOutputQueue()
    left_queue    = stereo.rectifiedLeft.createOutputQueue()
    right_queue   = stereo.rectifiedRight.createOutputQueue()
    depth_queue   = stereo.depth.createOutputQueue()
    feature_queue = feature_tracker.outputFeatures.createOutputQueue()

    return pipeline, rgb_queue, left_queue, right_queue, depth_queue, feature_queue


# ── Feature displacement ─────────────────────────────────────────────────────
_prev_features = {}

def compute_displacement(tracked_features) -> float:
    global _prev_features

    current = {}
    for f in tracked_features.trackedFeatures:
        current[f.id] = (f.position.x, f.position.y)

    if not _prev_features or not current:
        _prev_features = current
        return 0.0

    displacements = []
    for fid, (cx, cy) in current.items():
        if fid in _prev_features:
            px, py = _prev_features[fid]
            d = math.sqrt((cx - px) ** 2 + (cy - py) ** 2)
            displacements.append(d)

    _prev_features = current

    if not displacements:
        return 0.0
    return sum(displacements) / len(displacements)


# ── Segment (experiment) directory management ────────────────────────────────
class SegmentManager:
    """Manages auto-segmentation: creates experiment dirs, handles overlap copies."""

    def __init__(self, session_dir: Path, args):
        self.session_dir = session_dir
        self.args = args
        self.segment_idx = 0
        self.segments = []         # list of {seg_dir, exp_dir, frame_count}
        self.current_exp_dir = None
        self.csv_file = None
        self.csv_writer = None

        session_dir.mkdir(parents=True, exist_ok=True)

    def start_new_segment(self) -> Path:
        """Create a new segment directory and return the experiment dir."""
        seg_name = f"seg_{self.segment_idx:03d}"
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        exp_dir = self.session_dir / seg_name / f"exp_{ts}"
        (exp_dir / "frames").mkdir(parents=True, exist_ok=True)

        # Write config.txt
        args = self.args
        with open(exp_dir / "config.txt", "w") as f:
            f.write(f"input_source       : oakd\n")
            f.write(f"capture_mode       : adaptive\n")
            f.write(f"capture_fps        : {args.fps}\n")
            f.write(f"motion_threshold   : {args.motion_threshold}\n")
            f.write(f"min_save_fps       : {args.min_save_fps}\n")
            f.write(f"max_save_fps       : {args.max_save_fps}\n")
            f.write(f"extract_max_frames : {args.segment_size}\n")
            f.write(f"segment_index      : {self.segment_idx}\n")
            f.write(f"overlap_frames     : {args.overlap_frames}\n")
            f.write(f"depth_source       : da3\n")
            f.write(f"scene_type         : \n")
            f.write(f"lighting           : \n")
            f.write(f"da3_model          : DA3-SMALL\n")

        # Open CSV log
        if self.csv_file is not None:
            self.csv_file.close()

        csv_path = exp_dir / "session_log.csv"
        self.csv_file = open(csv_path, "w", newline="")
        self.csv_writer = csv.writer(self.csv_file)
        self.csv_writer.writerow([
            "frame_idx", "wall_time_s",
            "rgb_ts_ms", "left_ts_ms", "right_ts_ms", "depth_ts_ms",
            "left_depth_delta_ms", "mean_displacement_px",
            "save_reason", "queue_size",
        ])

        self.current_exp_dir = exp_dir
        self.segments.append({
            "segment_index": self.segment_idx,
            "segment_dir": seg_name,
            "exp_dir": str(exp_dir),
            "frame_count": 0,
        })

        print(f"\n[segment] ═══ Segment {self.segment_idx} ═══")
        print(f"[segment] Experiment directory : {exp_dir}")

        self.segment_idx += 1
        return exp_dir

    def copy_overlap_frames(self, prev_exp_dir: Path, new_exp_dir: Path,
                            prev_frame_count: int, overlap: int) -> int:
        """
        Copy the last `overlap` frames from prev_exp_dir into the beginning
        of new_exp_dir. Returns the number of frames copied (= starting index
        for new captures in the new segment).
        """
        if overlap <= 0 or prev_frame_count <= 0:
            return 0

        start_idx = max(0, prev_frame_count - overlap)
        copied = 0

        for i in range(start_idx, prev_frame_count):
            src = prev_exp_dir / "frames" / f"frame_{i:06d}"
            dst = new_exp_dir / "frames" / f"frame_{copied:06d}"
            if src.exists():
                shutil.copytree(str(src), str(dst))
                copied += 1

        if copied > 0:
            print(f"[segment] Copied {copied} overlap frames from previous segment")

        return copied

    def write_csv_row(self, row: list):
        if self.csv_writer:
            self.csv_writer.writerow(row)

    def update_frame_count(self, count: int):
        if self.segments:
            self.segments[-1]["frame_count"] = count

    def save_manifest(self):
        """Write segments.json linking all segments for downstream stitching."""
        if self.csv_file is not None:
            self.csv_file.close()

        manifest = {
            "session_dir": str(self.session_dir),
            "created": datetime.now().isoformat(),
            "total_segments": len(self.segments),
            "overlap_frames": self.args.overlap_frames,
            "segment_size": self.args.segment_size,
            "segments": self.segments,
        }

        manifest_path = self.session_dir / "segments.json"
        with open(manifest_path, "w") as f:
            json.dump(manifest, f, indent=2)

        print(f"\n[segment] Manifest saved: {manifest_path}")
        return manifest_path


# ── Countdown ─────────────────────────────────────────────────────────────────
def countdown(seconds: int):
    if seconds <= 0:
        return
    print(f"[capture] Starting in ", end="", flush=True)
    for i in range(seconds, 0, -1):
        print(f"{i}... ", end="", flush=True)
        time.sleep(1)
    print("GO")


# ── Main capture loop ────────────────────────────────────────────────────────
def run(args):
    global _prev_features
    _prev_features = {}

    # Session directory groups all segments from this capture run
    session_ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    session_dir = Path(args.output) / f"session_{session_ts}"
    seg_mgr = SegmentManager(session_dir, args)

    write_queue  = queue.Queue(maxsize=WRITER_QUEUE_SIZE)
    writer_stats = {"written": 0, "errors": 0}

    wt = threading.Thread(
        target=writer_thread, args=(write_queue, writer_stats),
        daemon=True, name="frame-writer",
    )
    wt.start()

    # Start first segment
    exp_dir = seg_mgr.start_new_segment()
    seg_frame_count = 0   # frames saved in current segment

    pipeline, q_rgb, q_left, q_right, q_depth, q_feat = build_pipeline(args.fps)
    pipeline.start()

    min_interval = 1.0 / args.max_save_fps
    max_interval = 1.0 / args.min_save_fps

    total_saved    = 0
    dropped_count  = 0
    last_saved_t   = -max_interval
    motion_saves   = 0
    fallback_saves = 0

    countdown(args.delay)

    max_info = f"max {args.max_frames} total" if args.max_frames > 0 else "unlimited (Ctrl+C to stop)"
    print(
        f"[capture] Adaptive capture at {args.fps} FPS, "
        f"segment every {args.segment_size} frames, "
        f"{args.overlap_frames} overlap, {max_info}"
    )

    try:
        t_start = time.monotonic()

        while not _stop_event.is_set():
            # Global max frames guard
            if args.max_frames > 0 and total_saved >= args.max_frames:
                print(f"[capture] Reached max_frames={args.max_frames}.")
                _stop_event.set()
                break

            # ── Auto-segmentation: start new segment ──
            if seg_frame_count >= args.segment_size:
                # Flush writer queue before segment switch
                write_queue.join()

                prev_exp_dir = exp_dir
                prev_count = seg_frame_count
                seg_mgr.update_frame_count(seg_frame_count)

                exp_dir = seg_mgr.start_new_segment()

                # Copy overlap frames
                seg_frame_count = seg_mgr.copy_overlap_frames(
                    prev_exp_dir, exp_dir, prev_count, args.overlap_frames
                )

                last_saved_t = time.monotonic() - t_start  # reset timing

            # Read all streams
            in_rgb   = q_rgb.get()
            in_left  = q_left.tryGet()
            in_right = q_right.tryGet()
            in_depth = q_depth.tryGet()
            in_feat  = q_feat.tryGet()

            if in_left is None or in_right is None or in_depth is None:
                dropped_count += 1
                continue

            now = time.monotonic() - t_start
            time_since_save = now - last_saved_t

            displacement = compute_displacement(in_feat) if in_feat else 0.0

            if time_since_save < min_interval:
                continue

            should_save = False
            reason = ""

            if seg_frame_count == 0 and seg_mgr.segment_idx == 1:
                # Very first frame of entire session
                should_save = True
                reason = "first"
            elif displacement >= args.motion_threshold:
                should_save = True
                reason = "motion"
            elif time_since_save >= max_interval:
                should_save = True
                reason = "fallback"

            if not should_save:
                continue

            last_saved_t = now

            # Timestamps
            rgb_ts   = in_rgb.getTimestampDevice().total_seconds()   * 1000
            left_ts  = in_left.getTimestampDevice().total_seconds()  * 1000
            right_ts = in_right.getTimestampDevice().total_seconds() * 1000
            depth_ts = in_depth.getTimestampDevice().total_seconds() * 1000
            left_depth_delta = abs(left_ts - depth_ts)

            # Save frame into current segment
            frame_dir = exp_dir / "frames" / f"frame_{seg_frame_count:06d}"
            files = [
                ("jpg", frame_dir / "rgb.jpg",          in_rgb.getCvFrame()),
                ("jpg", frame_dir / "mono_left.jpg",    in_left.getCvFrame()),
                ("jpg", frame_dir / "mono_right.jpg",   in_right.getCvFrame()),
                ("npy", frame_dir / "depth_stereo.npy", in_depth.getFrame()),
            ]

            frame_dropped = False
            for ft, fp, data in files:
                try:
                    write_queue.put_nowait((ft, fp, data))
                except queue.Full:
                    dropped_count += 1
                    frame_dropped = True
                    print(
                        f"[capture] WARNING: writer queue full at frame {seg_frame_count}"
                        f" -- frame dropped", file=sys.stderr,
                    )
                    break

            if frame_dropped:
                continue

            seg_mgr.write_csv_row([
                seg_frame_count, f"{now:.3f}",
                f"{rgb_ts:.3f}", f"{left_ts:.3f}",
                f"{right_ts:.3f}", f"{depth_ts:.3f}",
                f"{left_depth_delta:.3f}", f"{displacement:.2f}",
                reason, write_queue.qsize(),
            ])

            if reason == "motion":
                motion_saves += 1
            else:
                fallback_saves += 1

            seg_frame_count += 1
            total_saved += 1

            seg_idx = seg_mgr.segment_idx - 1
            print(
                f"[capture] seg{seg_idx:02d}/frame_{seg_frame_count-1:06d}  "
                f"(total={total_saved})  "
                f"disp={displacement:.1f}px  reason={reason}  "
                f"queue={write_queue.qsize()}"
            )

        # ── Shutdown ──
        print("[capture] Waiting for writer to flush...")
        write_queue.put(None)
        wt.join(timeout=30)

        seg_mgr.update_frame_count(seg_frame_count)
        seg_mgr.save_manifest()

        elapsed = time.monotonic() - t_start if t_start else 0
        print(f"\n--- Adaptive Session Summary ----------------------------------")
        print(f"  Session dir     : {session_dir}")
        print(f"  Segments        : {len(seg_mgr.segments)}")
        for s in seg_mgr.segments:
            print(f"    {s['segment_dir']}: {s['frame_count']} frames")
        print(f"  Total saved     : {total_saved}")
        print(f"    motion-triggered : {motion_saves}")
        print(f"    fallback (timer) : {fallback_saves}")
        print(f"  Frames dropped  : {dropped_count}")
        print(f"  Files written   : {writer_stats['written']}")
        print(f"  Write errors    : {writer_stats['errors']}")
        if elapsed > 0:
            print(f"  Elapsed         : {elapsed:.1f}s")
            print(f"  Avg save rate   : {total_saved/elapsed:.2f} fps")
        print(f"---------------------------------------------------------------")

    except KeyboardInterrupt:
        print("[capture] Interrupted.")
        seg_mgr.update_frame_count(seg_frame_count)
        seg_mgr.save_manifest()
    finally:
        pipeline.stop()


# ── Entry point ───────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OAK-D Lite: adaptive capture with VPU FeatureTracker and auto-segmentation"
    )
    parser.add_argument("--output", default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS,
                        help="OAK-D hardware FPS (default: 30)")
    parser.add_argument("--max_frames", type=int, default=DEFAULT_MAX_FRAMES,
                        help="Stop after N total frames, 0=unlimited (default: 0)")
    parser.add_argument("--delay", type=int, default=DEFAULT_DELAY,
                        help="Countdown seconds (default: 0)")
    parser.add_argument("--motion_threshold", type=float, default=DEFAULT_MOTION_THRESH,
                        help="Mean px displacement to trigger save (default: 10.0)")
    parser.add_argument("--min_save_fps", type=int, default=DEFAULT_MIN_SAVE_FPS,
                        help="Fallback save rate for static scenes (default: 1)")
    parser.add_argument("--max_save_fps", type=int, default=DEFAULT_MAX_SAVE_FPS,
                        help="Max save rate during motion (default: 8)")
    parser.add_argument("--segment_size", type=int, default=DEFAULT_SEGMENT_SIZE,
                        help="Frames per segment before auto-split (default: 45)")
    parser.add_argument("--overlap_frames", type=int, default=DEFAULT_OVERLAP_FRAMES,
                        help="Overlap frames copied to next segment (default: 5)")
    args = parser.parse_args()

    if args.overlap_frames >= args.segment_size:
        print(f"[ERROR] --overlap_frames ({args.overlap_frames}) must be < "
              f"--segment_size ({args.segment_size})")
        sys.exit(1)

    run(args)
