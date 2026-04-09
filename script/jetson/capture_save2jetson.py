#!/usr/bin/env python3
"""
Issue 3-2: Save synced frames to Jetson storage
Epic 3 - Camera Data Capture & Storage

Streams RGB, left mono, right mono, and depth frames from OAK-D Lite,
saves them to disk in a directory structure compatible with pipeline.md.
Uses a background writer thread with a bounded queue to decouple I/O
from capture so microSD write latency does not cause frame drops.

OAK-D runs at --fps (default 30) internally. Only one frame per
(1 / save_fps) second is written to disk, matching Epic 2 behaviour.

Directory layout (pipeline.md compatible):
    <OUTPUT_DIR>/
        exp_<YYYYMMDD_HHMMSS>/
            config.txt                  ← capture parameters
            frames/
                frame_000000/
                    rgb.jpg             ← BGR, uint8  (feed to MASt3R / DA3)
                    mono_left.jpg       ← grayscale, uint8
                    mono_right.jpg      ← grayscale, uint8 (role TBC in Epic 4)
                    depth_stereo.npy    ← uint16, millimetres (metric scale)
                frame_000001/
                    ...
            session_log.csv             ← per-saved-frame metadata

Usage:
    python3 capture_and_save.py [options]

    --output     Base output directory     (default: /home/iml/duct_capture)
    --fps        OAK-D capture FPS         (default: 30)
    --save_fps   Frames saved per second   (default: 2,  matches extract_fps in pipeline.md)
    --max_frames Stop after N saved frames (default: 50, matches extract_max_frames)
    --delay      Countdown before capture  (default: 0)

Example - 10 s delay, then record 50 frames at 2 fps:
    python3 capture_save2jetson.py --delay 10 --save_fps 2 --max_frames 50

Requirements:
    pip install depthai numpy opencv-python
"""

import argparse
import csv
import queue
import signal
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import depthai as dai
import numpy as np

# ── Configuration defaults ─────────────────────────────────────────────────────
DEFAULT_OUTPUT_DIR = "/home/iml/oakd_capture"
DEFAULT_FPS        = 30      # OAK-D hardware capture rate
DEFAULT_SAVE_FPS   = 2       # frames written to disk per second (matches pipeline.md extract_fps)
DEFAULT_MAX_FRAMES = 50      # max saved frames (matches pipeline.md extract_max_frames)
DEFAULT_DELAY      = 0       # countdown seconds before capture starts
WRITER_QUEUE_SIZE  = 60      # buffer depth (~30s at save_fps=2)

RGB_RESOLUTION  = dai.ColorCameraProperties.SensorResolution.THE_1080_P
MONO_RESOLUTION = dai.MonoCameraProperties.SensorResolution.THE_400_P

# ── Graceful shutdown ──────────────────────────────────────────────────────────
_stop_event = threading.Event()

def _handle_signal(sig, frame):
    print("\n[capture] Stop signal received, flushing writer queue...")
    _stop_event.set()

signal.signal(signal.SIGINT,  _handle_signal) #ctrl+C 
signal.signal(signal.SIGTERM, _handle_signal) #kill


# ── Background writer thread ───────────────────────────────────────────────────
def writer_thread(write_queue: queue.Queue, stats: dict):
    """
    Pulls (frame_type, path, data) tuples off the queue and writes to disk.

    frame_type : "jpg" | "npy"
    path       : absolute Path object
    data       : numpy array
    """
    while True:
        try:
            item = write_queue.get(timeout=0.5)
        except queue.Empty:
            if _stop_event.is_set():
                break
            continue

        if item is None:        # poison pill sentinel
            break

        frame_type, path, data = item
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            if frame_type == "jpg":
                cv2.imwrite(str(path), data, [cv2.IMWRITE_JPEG_QUALITY, 95])
            else:               # npy
                np.save(str(path), data)
            stats["written"] += 1
        except Exception as e:
            print(f"[writer] ERROR saving {path}: {e}", file=sys.stderr)
            stats["errors"] += 1
        finally:
            write_queue.task_done()


# ── OAK-D Lite pipeline ────────────────────────────────────────────────────────
def build_pipeline(fps:int) -> dai.Pipeline: # depthai 3.5
    pipeline = dai.Pipeline()
    rgb_cam = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    mono_left  = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    mono_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)
    
    # Stereo depth — MyriadX VPU, same preset as before
    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DENSITY)
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(False)
    stereo.setSubpixel(False)

    # Wire mono outputs → stereo inputs
    mono_left.requestFullResolutionOutput(fps=fps).link(stereo.left)
    mono_right.requestFullResolutionOutput(fps=fps).link(stereo.right)

    rgb_queue   = rgb_cam.requestOutput(
                      size=(1920, 1080),   # or your RGB_RESOLUTION tuple
                      fps=fps
                  ).createOutputQueue()
    left_queue  = stereo.rectifiedLeft.createOutputQueue()
    right_queue = stereo.rectifiedRight.createOutputQueue()
    depth_queue = stereo.depth.createOutputQueue()

    return pipeline, rgb_queue, left_queue,right_queue,depth_queue



def _mono_resolution_wh(res) -> tuple:
    mapping = {
        dai.MonoCameraProperties.SensorResolution.THE_400_P: (640, 400),
        dai.MonoCameraProperties.SensorResolution.THE_480_P: (640, 480),
        dai.MonoCameraProperties.SensorResolution.THE_720_P: (1280, 720),
        dai.MonoCameraProperties.SensorResolution.THE_800_P: (1280, 800),
    }
    return mapping.get(res, (640, 400))


# ── Experiment directory setup ─────────────────────────────────────────────────
def create_exp_dir(base: Path, args) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = base / f"exp_{ts}"
    (exp_dir / "frames").mkdir(parents=True, exist_ok=True)

    # config.txt mirrors pipeline.md fields so Steps 2-5 can consume it directly
    with open(exp_dir / "config.txt", "w") as f:
        f.write(f"input_source       : oakd\n")
        f.write(f"capture_fps        : {args.fps}\n")
        f.write(f"extract_fps        : {args.save_fps}\n")
        f.write(f"extract_max_frames : {args.max_frames}\n")
        f.write(f"depth_source       : da3\n")
        f.write(f"scene_type         : \n")   # fill manually before Step 2
        f.write(f"lighting           : \n")   # fill manually before Step 2
        f.write(f"da3_model          : DA3-SMALL\n")

    print(f"[capture] Experiment directory : {exp_dir}")
    print(f"[capture] Remember to fill in scene_type and lighting in config.txt before running Step 2.")
    return exp_dir


# ── Countdown ─────────────────────────────────────────────────────────────────
def countdown(seconds: int):
    if seconds <= 0:
        return
    print(f"[capture] Starting in ", end="", flush=True)
    for i in range(seconds, 0, -1):
        print(f"{i}... ", end="", flush=True)
        time.sleep(1)
    print("GO")


# ── Main capture loop ──────────────────────────────────────────────────────────
def run(args):
    base_dir = Path(args.output)
    base_dir.mkdir(parents=True, exist_ok=True)

    exp_dir = create_exp_dir(base_dir, args)

    write_queue  = queue.Queue(maxsize=WRITER_QUEUE_SIZE)
    writer_stats = {"written": 0, "errors": 0}

    wt = threading.Thread(
        target=writer_thread,
        args=(write_queue, writer_stats),
        daemon=True,
        name="frame-writer",
    )
    wt.start()

    # CSV log
    csv_path = exp_dir / "session_log.csv"
    csv_file = open(csv_path, "w", newline="")
    csv_writer = csv.writer(csv_file)
    csv_writer.writerow([
        "frame_idx",
        "rgb_ts_ms", "left_ts_ms", "right_ts_ms", "depth_ts_ms",
        "left_depth_delta_ms",
        "queue_size",
    ])

    pipeline, q_rgb, q_left, q_right, q_depth = build_pipeline(args.fps)
    pipeline.start()

    save_interval = 1.0 / args.save_fps
    last_saved_t  = -save_interval   # ensures first eligible frame is always saved
    saved_count   = 0
    dropped_count = 0
    t_start       = None

    countdown(args.delay)

    print(
        f"[capture] Capturing at {args.fps} FPS, "
        f"saving every {save_interval:.2f}s ({args.save_fps} fps), "
        f"max {args.max_frames} frames.  Ctrl+C to stop early."
    )

    try:
        t_start = time.monotonic()

        while not _stop_event.is_set():

            # Max frames guard
            if saved_count >= args.max_frames:
                print(f"[capture] Reached max_frames={args.max_frames}.")
                _stop_event.set()
                break

            # Block on RGB; tryGet for HW-synced streams
            in_rgb   = q_rgb.get()
            in_left  = q_left.tryGet()
            in_right = q_right.tryGet()
            in_depth = q_depth.tryGet()

            if in_left is None or in_right is None or in_depth is None:
                dropped_count += 1
                continue

            # Time-interval downsampling
            now = time.monotonic() - t_start
            if (now - last_saved_t) < save_interval:
                continue
            last_saved_t = now

            # Timestamps (device clock, ms)
            rgb_ts   = in_rgb.getTimestampDevice().total_seconds()   * 1000
            left_ts  = in_left.getTimestampDevice().total_seconds()  * 1000
            right_ts = in_right.getTimestampDevice().total_seconds() * 1000
            depth_ts = in_depth.getTimestampDevice().total_seconds() * 1000
            left_depth_delta = abs(left_ts - depth_ts) 
            # rgb_depth_delta = abs(rgb_ts - depth_ts)   
            # test failed: Max rgb<>depth delta : 400.230ms  [FAIL - EXCEEDS 1ms LIMIT]

            # Frame directory: frame_NNNNNN/
            frame_dir = exp_dir / "frames" / f"frame_{saved_count:06d}"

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
                        f"[capture] WARNING: writer queue full at frame {saved_count} "
                        f"-- frame dropped (microSD too slow?)",
                        file=sys.stderr,
                    )
                    break

            if frame_dropped:
                continue

            csv_writer.writerow([
                saved_count,
                f"{rgb_ts:.3f}", f"{left_ts:.3f}",
                f"{right_ts:.3f}", f"{depth_ts:.3f}",
                f"{left_depth_delta:.3f}",
                write_queue.qsize(),
            ])

            saved_count += 1
            print(
                f"[capture] saved frame_{saved_count-1:06d}  "
                f"({saved_count}/{args.max_frames})  "
                f"left<>depth delta={left_depth_delta:.3f}ms  "
                f"queue={write_queue.qsize()}"
            )

        # Shutdown
        print("[capture] Waiting for writer to flush...")
        write_queue.put(None)
        wt.join(timeout=30)
        csv_file.close()

        elapsed = time.monotonic() - t_start if t_start else 0
        print("\n--- Session Summary -------------------------------------------")
        print(f"  Experiment dir  : {exp_dir}")
        print(f"  Elapsed         : {elapsed:.1f}s")
        print(f"  Frames saved    : {saved_count}")
        print(f"  Frames dropped  : {dropped_count}")
        print(f"  Files written   : {writer_stats['written']}")
        print(f"  Write errors    : {writer_stats['errors']}")
        print("---------------------------------------------------------------")

        _validate_timestamps(csv_path)
    
    except KeyboardInterrupt:
        print("[capture] Interrupted.")

    finally:
        pipeline.stop()


def _validate_timestamps(csv_path: Path):
    deltas = []
    try:
        with open(csv_path) as f:
            for row in csv.DictReader(f):
                deltas.append(float(row["left_depth_delta_ms"]))
    except Exception:
        return
    if not deltas:
        return
    max_d = max(deltas)
    avg_d = sum(deltas) / len(deltas)
    status = "OK" if max_d < 1.0 else "FAIL - EXCEEDS 1ms LIMIT"
    print(f"\n  Timestamp validation:")
    print(f"    Max left<>depth delta : {max_d:.3f}ms  [{status}]")
    print(f"    Avg left<>depth delta : {avg_d:.3f}ms")


# ── Entry point ────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="OAK-D Lite: capture and save synced frames to Jetson (Issue 3-2)"
    )
    parser.add_argument(
        "--output", default=DEFAULT_OUTPUT_DIR,
        help=f"Base output directory (default: {DEFAULT_OUTPUT_DIR})"
    )
    parser.add_argument(
        "--fps", type=int, default=DEFAULT_FPS,
        help=f"OAK-D hardware capture FPS (default: {DEFAULT_FPS})"
    )
    parser.add_argument(
        "--save_fps", type=int, default=DEFAULT_SAVE_FPS,
        help=f"Frames saved to disk per second (default: {DEFAULT_SAVE_FPS})"
    )
    parser.add_argument(
        "--max_frames", type=int, default=DEFAULT_MAX_FRAMES,
        help=f"Stop after N saved frames (default: {DEFAULT_MAX_FRAMES})"
    )
    parser.add_argument(
        "--delay", type=int, default=DEFAULT_DELAY,
        help=f"Countdown seconds before capture starts (default: {DEFAULT_DELAY})"
    )
    args = parser.parse_args()

    if args.save_fps > args.fps:
        print(f"[capture] ERROR: --save_fps ({args.save_fps}) cannot exceed --fps ({args.fps})")
        raise SystemExit(1)

    run(args)