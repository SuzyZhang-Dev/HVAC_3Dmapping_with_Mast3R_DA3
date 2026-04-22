#!/usr/bin/env python3
"""
Issue 3-2: Save synced frames to Jetson storage
Epic 3 - Camera Data Capture & Storage

Streams RGB, left mono, right mono, and depth frames from OAK-D Lite,
saves them to disk in a directory structure compatible with pipeline.md.
Uses a background writer thread with a bounded queue to decouple I/O
from capture so microSD write latency does not cause frame drops.

IMU-driven adaptive frame selection:
  - Time trigger  : save if more than (1/save_fps) seconds have elapsed.
  - Gyro trigger  : save if integrated rotation exceeds --gyro_threshold
                    degrees on any axis since the last saved frame.
Each saved frame gets an imu.json alongside the image files.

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
                    imu.json            ← IMU snapshot at save time
                frame_000001/
                    ...
            session_log.csv             ← per-saved-frame metadata

Usage:
    python3 capture_and_save.py [options]

    --output          Base output directory     (default: /home/iml/duct_capture)
    --fps             OAK-D capture FPS         (default: 30)
    --save_fps        Frames saved per second   (default: 2)
    --max_frames      Stop after N saved frames (default: 50)
    --delay           Countdown before capture  (default: 0)
    --gyro_threshold  Rotation threshold in deg (default: 5.0)

Example - 10 s delay, then record 50 frames at 2 fps:
    python3 capture_save2jetson.py --delay 10 --save_fps 2 --max_frames 50

Requirements:
    pip install depthai numpy opencv-python
"""

import argparse
import collections
import csv
import json
import math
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
DEFAULT_OUTPUT_DIR     = "/home/iml/oakd_capture"
DEFAULT_FPS            = 30      # OAK-D hardware capture rate
DEFAULT_SAVE_FPS       = 2       # frames written to disk per second
DEFAULT_MAX_FRAMES     = 500      # max saved frames
DEFAULT_DELAY          = 0       # countdown seconds before capture starts
DEFAULT_GYRO_THRESHOLD  = 5.0    # degrees of rotation that triggers a save
DEFAULT_UTURN_THRESHOLD = 150.0  # net rotation that flags a U-turn event (~180° turn)
TURN_THRESHOLD_DEG      = 45.0   # net rotation that flags a regular turn (not a CLI arg)
WRITER_QUEUE_SIZE       = 60     # buffer depth (~30s at save_fps=2)
IMU_BUFFER_MAXLEN       = 500    # rolling IMU packet history

RGB_RESOLUTION  = dai.ColorCameraProperties.SensorResolution.THE_1080_P
MONO_RESOLUTION = dai.MonoCameraProperties.SensorResolution.THE_400_P

# ── Graceful shutdown ──────────────────────────────────────────────────────────
_stop_event = threading.Event()

def _handle_signal(sig, frame):
    print("\n[capture] Stop signal received, flushing writer queue...")
    _stop_event.set()

signal.signal(signal.SIGINT,  _handle_signal)
signal.signal(signal.SIGTERM, _handle_signal)


# ── Background writer thread ───────────────────────────────────────────────────
def writer_thread(write_queue: queue.Queue, stats: dict):
    """
    Pulls (frame_type, path, data) tuples off the queue and writes to disk.

    frame_type : "jpg" | "npy" | "json"
    path       : absolute Path object
    data       : numpy array (jpg/npy) or dict (json)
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
            elif frame_type == "npy":
                np.save(str(path), data)
            else:               # json
                with open(path, "w") as fh:
                    json.dump(data, fh, indent=2)
            stats["written"] += 1
        except Exception as e:
            print(f"[writer] ERROR saving {path}: {e}", file=sys.stderr)
            stats["errors"] += 1
        finally:
            write_queue.task_done()


# ── IMU state (shared between IMU reader thread and main capture loop) ─────────
class ImuState:
    def __init__(self):
        self.lock = threading.Lock()
        # Rolling buffer of dicts: {ts_ms, accel:{x,y,z}, gyro:{x,y,z}}
        self.buffer: collections.deque = collections.deque(maxlen=IMU_BUFFER_MAXLEN)
        # Accumulated rotation (degrees) since last saved frame — resets every save
        self.gyro_accum_deg  = {"x": 0.0, "y": 0.0, "z": 0.0}
        # Net rotation since last regular turn (≥TURN_THRESHOLD_DEG) — resets on turn
        self.turn_accum_deg  = {"x": 0.0, "y": 0.0, "z": 0.0}
        # Net rotation since last U-turn (≥uturn_threshold) — resets on U-turn only
        self.uturn_accum_deg = {"x": 0.0, "y": 0.0, "z": 0.0}
        self._last_gyro_ts_s: float | None = None

    def reset_integrator(self):
        with self.lock:
            self.gyro_accum_deg = {"x": 0.0, "y": 0.0, "z": 0.0}

    def reset_turn(self):
        with self.lock:
            self.turn_accum_deg = {"x": 0.0, "y": 0.0, "z": 0.0}

    def reset_uturn(self):
        with self.lock:
            self.uturn_accum_deg = {"x": 0.0, "y": 0.0, "z": 0.0}

    def snapshot(self, frame_ts_ms: float):
        """
        Return (accel, gyro, gyro_integrated_deg, turn_accum_deg, uturn_accum_deg).
        All values are plain dicts safe for json.dump.
        Returns None sensor values if buffer is empty.
        """
        with self.lock:
            accum       = {k: v for k, v in self.gyro_accum_deg.items()}
            turn_accum  = {k: v for k, v in self.turn_accum_deg.items()}
            uturn_accum = {k: v for k, v in self.uturn_accum_deg.items()}
            if not self.buffer:
                return None, None, accum, turn_accum, uturn_accum
            best = min(self.buffer, key=lambda p: abs(p["ts_ms"] - frame_ts_ms))
            return (
                {k: best["accel"][k] for k in "xyz"},
                {k: best["gyro"][k]  for k in "xyz"},
                accum,
                turn_accum,
                uturn_accum,
            )

    def max_accum_deg(self) -> float:
        with self.lock:
            return max(abs(v) for v in self.gyro_accum_deg.values())

    def max_turn_deg(self) -> float:
        with self.lock:
            return max(abs(v) for v in self.turn_accum_deg.values())

    def max_uturn_deg(self) -> float:
        with self.lock:
            return max(abs(v) for v in self.uturn_accum_deg.values())


# ── IMU reader thread ──────────────────────────────────────────────────────────
def imu_reader_thread(imu_queue, imu_state: ImuState):
    """Drains the non-blocking IMU queue; updates rolling buffer + integrator."""
    while not _stop_event.is_set():
        try:
            imu_data = imu_queue.tryGet()
            if imu_data is None:
                time.sleep(0.001)
                continue
            for pkt in imu_data.packets:
                accel = pkt.acceleroMeter
                gyro  = pkt.gyroscope

                accel_ts_ms = accel.getTimestampDevice().total_seconds() * 1000
                gyro_ts_s   = gyro.getTimestampDevice().total_seconds()

                entry = {
                    "ts_ms": accel_ts_ms,
                    "accel": {"x": float(accel.x), "y": float(accel.y), "z": float(accel.z)},
                    "gyro":  {"x": float(gyro.x),  "y": float(gyro.y),  "z": float(gyro.z)},
                }

                with imu_state.lock:
                    prev_ts = imu_state._last_gyro_ts_s
                    if prev_ts is not None:
                        dt = gyro_ts_s - prev_ts
                        if 0 < dt < 0.1:    # sanity-guard: skip stale / out-of-order
                            dx = math.degrees(gyro.x * dt)
                            dy = math.degrees(gyro.y * dt)
                            dz = math.degrees(gyro.z * dt)
                            imu_state.gyro_accum_deg["x"]  += dx
                            imu_state.gyro_accum_deg["y"]  += dy
                            imu_state.gyro_accum_deg["z"]  += dz
                            imu_state.turn_accum_deg["x"]  += dx
                            imu_state.turn_accum_deg["y"]  += dy
                            imu_state.turn_accum_deg["z"]  += dz
                            imu_state.uturn_accum_deg["x"] += dx
                            imu_state.uturn_accum_deg["y"] += dy
                            imu_state.uturn_accum_deg["z"] += dz
                    imu_state._last_gyro_ts_s = gyro_ts_s
                    imu_state.buffer.append(entry)

        except Exception as e:
            print(f"[imu] WARNING: {e}", file=sys.stderr)


# ── Stereo intrinsics ─────────────────────────────────────────────────────────
def save_stereo_intrinsics(pipeline, exp_dir: Path, depth_w: int, depth_h: int):
    """Read OAK-D left-mono calibration and save stereo_intrinsics.json.

    Reuses the same depthai v3 API as read_intrinsics.py but inside the
    already-running pipeline so no second device connection is needed.
    Resolution is taken from the actual depth frame shape so it always
    matches depth_stereo.npy exactly.
    """
    try:
        calib = pipeline.getDefaultDevice().readCalibration()
        M = calib.getCameraIntrinsics(dai.CameraBoardSocket.CAM_B, depth_w, depth_h)
        data = {
            "camera": "CAM_B (left mono, rectified)",
            "fx": M[0][0], "fy": M[1][1],
            "cx": M[0][2], "cy": M[1][2],
            "width": depth_w, "height": depth_h,
        }
        out_path = exp_dir / "stereo_intrinsics.json"
        with open(out_path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"[capture] stereo_intrinsics.json saved  "
              f"fx={data['fx']:.1f} fy={data['fy']:.1f} "
              f"cx={data['cx']:.1f} cy={data['cy']:.1f}  {depth_w}×{depth_h}")
    except Exception as e:
        print(f"[capture] WARNING: could not save stereo_intrinsics.json: {e}",
              file=sys.stderr)


# ── OAK-D Lite pipeline ────────────────────────────────────────────────────────
def build_pipeline(fps: int):
    pipeline = dai.Pipeline()
    rgb_cam    = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_A)
    mono_left  = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_B)
    mono_right = pipeline.create(dai.node.Camera).build(dai.CameraBoardSocket.CAM_C)

    # Stereo depth — MyriadX VPU
    stereo = pipeline.create(dai.node.StereoDepth)
    stereo.setDefaultProfilePreset(dai.node.StereoDepth.PresetMode.DENSITY)
    stereo.setLeftRightCheck(True)
    stereo.setExtendedDisparity(False)
    stereo.setSubpixel(True)

    # postProcessing object spatialFilter
    stereo.initialConfig.postProcessing.spatialFilter.enable = True
    stereo.initialConfig.postProcessing.spatialFilter.holeFillingRadius = 2
    stereo.initialConfig.postProcessing.spatialFilter.alpha = 0.5
    stereo.initialConfig.postProcessing.spatialFilter.delta = 20


    mono_left.requestFullResolutionOutput(fps=fps).link(stereo.left)
    mono_right.requestFullResolutionOutput(fps=fps).link(stereo.right)

    rgb_queue   = rgb_cam.requestOutput(size=(1920, 1080), fps=fps).createOutputQueue()
    left_queue  = stereo.rectifiedLeft.createOutputQueue()
    right_queue = stereo.rectifiedRight.createOutputQueue()
    depth_queue = stereo.depth.createOutputQueue()

    # IMU node
    imu = pipeline.create(dai.node.IMU)
    imu.enableIMUSensor(dai.IMUSensor.ACCELEROMETER_RAW, 480)
    imu.enableIMUSensor(dai.IMUSensor.GYROSCOPE_RAW, 400)
    imu.setBatchReportThreshold(1)
    imu.setMaxBatchReports(10)
    imu_queue = imu.out.createOutputQueue(maxSize=100, blocking=False)

    return pipeline, rgb_queue, left_queue, right_queue, depth_queue, imu_queue


# ── Experiment directory setup ─────────────────────────────────────────────────
def create_exp_dir(base: Path, args) -> Path:
    ts = datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_dir = base / f"exp_{ts}"
    (exp_dir / "frames").mkdir(parents=True, exist_ok=True)

    with open(exp_dir / "config.txt", "w") as f:
        f.write(f"input_source       : oakd\n")
        f.write(f"capture_fps        : {args.fps}\n")
        f.write(f"extract_fps        : {args.save_fps}\n")
        f.write(f"extract_max_frames : {args.max_frames}\n")
        f.write(f"depth_source       : stereo\n")
        f.write(f"scene_type         : \n")
        f.write(f"lighting           : \n")
        f.write(f"da3_model          : DA3-LARGE\n")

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
        "motion_trigger",
        "queue_size",
    ])

    pipeline, q_rgb, q_left, q_right, q_depth, q_imu = build_pipeline(args.fps)
    pipeline.start()

    imu_state = ImuState()
    imu_thread = threading.Thread(
        target=imu_reader_thread,
        args=(q_imu, imu_state),
        daemon=True,
        name="imu-reader",
    )
    imu_thread.start()

    max_gap_sec              = 1.0 / args.save_fps
    gyro_thresh_deg          = args.gyro_threshold
    uturn_thresh_deg         = args.uturn_threshold
    last_saved_wall          = -max_gap_sec   # ensures first eligible frame is saved
    saved_count              = 0
    dropped_count            = 0
    t_start                  = None
    stereo_intrinsics_saved  = False

    countdown(args.delay)

    print(
        f"[capture] Capturing at {args.fps} FPS, "
        f"max gap {max_gap_sec:.2f}s ({args.save_fps} fps), "
        f"gyro threshold {gyro_thresh_deg:.1f} deg, "
        f"max {args.max_frames} frames.  Ctrl+C to stop early."
    )

    try:
        t_start = time.monotonic()

        while not _stop_event.is_set():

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

            # Save stereo intrinsics once using actual depth frame resolution
            if not stereo_intrinsics_saved:
                dh, dw = in_depth.getFrame().shape[:2]
                save_stereo_intrinsics(pipeline, exp_dir, dw, dh)
                stereo_intrinsics_saved = True

            now = time.monotonic() - t_start

            # ── Adaptive save decision ────────────────────────────────────────
            time_elapsed   = (now - last_saved_wall) >= max_gap_sec
            gyro_exceeded  = imu_state.max_accum_deg() >= gyro_thresh_deg

            if not time_elapsed and not gyro_exceeded:
                continue

            motion_trigger = "gyro" if gyro_exceeded else "time"
            last_saved_wall = now

            # ── Timestamps (device clock, ms) ─────────────────────────────────
            rgb_ts   = in_rgb.getTimestampDevice().total_seconds()   * 1000
            left_ts  = in_left.getTimestampDevice().total_seconds()  * 1000
            right_ts = in_right.getTimestampDevice().total_seconds() * 1000
            depth_ts = in_depth.getTimestampDevice().total_seconds() * 1000
            left_depth_delta = abs(left_ts - depth_ts)

            # ── Collect IMU snapshot before resetting integrators ─────────────
            turn_event  = imu_state.max_turn_deg()  >= TURN_THRESHOLD_DEG
            uturn_event = imu_state.max_uturn_deg() >= uturn_thresh_deg
            accel, gyro, gyro_accum, turn_accum, uturn_accum = imu_state.snapshot(rgb_ts)
            imu_state.reset_integrator()
            if turn_event:
                imu_state.reset_turn()
            if uturn_event:
                imu_state.reset_uturn()
                print(f"[capture] U-TURN detected at frame_{saved_count:06d}  "
                      f"net_rot={max(abs(v) for v in uturn_accum.values()):.1f} deg")

            null_vec = {"x": None, "y": None, "z": None}
            imu_payload = {
                "frame_timestamp_ms":    round(rgb_ts, 3),
                "accel":                 accel if accel is not None else null_vec,
                "gyro":                  gyro  if gyro  is not None else null_vec,
                "gyro_integrated_deg":   {k: round(v, 6) for k, v in gyro_accum.items()},
                "turn_accum_deg":        {k: round(v, 3) for k, v in turn_accum.items()},
                "uturn_accum_deg":       {k: round(v, 3) for k, v in uturn_accum.items()},
                "motion_trigger":        motion_trigger,
                "turn_event":            turn_event,
                "uturn_event":           uturn_event,
            }

            # ── Frame directory: frame_NNNNNN/ ────────────────────────────────
            frame_dir = exp_dir / "frames" / f"frame_{saved_count:06d}"

            files = [
                ("jpg",  frame_dir / "rgb.jpg",          in_rgb.getCvFrame()),
                ("jpg",  frame_dir / "mono_left.jpg",    in_left.getCvFrame()),
                ("jpg",  frame_dir / "mono_right.jpg",   in_right.getCvFrame()),
                ("npy",  frame_dir / "depth_stereo.npy", in_depth.getFrame()),
                ("json", frame_dir / "imu.json",         imu_payload),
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
                motion_trigger,
                write_queue.qsize(),
            ])

            saved_count += 1
            print(
                f"[capture] saved frame_{saved_count-1:06d}  "
                f"({saved_count}/{args.max_frames})  "
                f"trigger={motion_trigger}  "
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
        help=f"Max frames saved to disk per second (default: {DEFAULT_SAVE_FPS})"
    )
    parser.add_argument(
        "--max_frames", type=int, default=DEFAULT_MAX_FRAMES,
        help=f"Stop after N saved frames (default: {DEFAULT_MAX_FRAMES})"
    )
    parser.add_argument(
        "--delay", type=int, default=DEFAULT_DELAY,
        help=f"Countdown seconds before capture starts (default: {DEFAULT_DELAY})"
    )
    parser.add_argument(
        "--gyro_threshold", type=float, default=DEFAULT_GYRO_THRESHOLD,
        help=f"Rotation threshold in degrees that triggers an early save (default: {DEFAULT_GYRO_THRESHOLD})"
    )
    parser.add_argument(
        "--uturn_threshold", type=float, default=DEFAULT_UTURN_THRESHOLD,
        help=f"Net rotation in degrees that flags a U-turn event in imu.json (default: {DEFAULT_UTURN_THRESHOLD})"
    )
    args = parser.parse_args()

    if args.save_fps > args.fps:
        print(f"[capture] ERROR: --save_fps ({args.save_fps}) cannot exceed --fps ({args.fps})")
        raise SystemExit(1)

    run(args)
