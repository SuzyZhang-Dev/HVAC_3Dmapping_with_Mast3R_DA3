#!/usr/bin/env python3
"""
Epic 3 - Camera Data Capture & Storage

Directory layout (pipeline.md compatible):
    <OUTPUT_DIR>/
        exp_<YYYYMMDD_HHMMSS>/
            config.txt                  ← capture parameters
            frames/
                frame_000000/
                    rgb.jpg             ← BGR, uint8
                    mono_left.jpg       ← grayscale, uint8
                    mono_right.jpg      ← grayscale, uint8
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
    --max_frames      Stop after N saved frames (default: 500)
    --delay           Countdown before capture  (default: 0)
    --gyro_threshold  Rotation threshold in deg (default: 5.0)
    --uturn_threshold Window-sum threshold for U-turn detection (default: 110°)

IMU events written to each frame's imu.json:
    turn_event       — net rotation since last fire crossed TURN_THRESHOLD_DEG (45°)
    uturn_event      — one of two paths fired:
                         "window"      : trailing-UTURN_WINDOW_S sum ≥ uturn_threshold
                         "dense_turns" : ≥DENSE_TURN_FIRE_COUNT turn_events in window
                         "window+dense": both paths fired simultaneously
                       segment_oakd.py reads uturn_event to force a segment cut (MASt3R can't track a 180° rotation through one segment).
    static_block     — operator-driven static checkpoint (used by align_gravity)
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
from datetime import datetime,timedelta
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
# DEFAULT_UTURN_THRESHOLD lowered 150 → 110 (2026-05-19): real-world U-turns integrated through the 5s window typically peak around 130°, not 180°
# (operator can't pivot infinitely fast; window sometimes slides past part of the turn). Threshold of 110° catches actual U-turns down to ~120° physical rotation while still rejecting normal corridor turns (90° L-turns).
DEFAULT_UTURN_THRESHOLD = 110.0  # net rotation that flags a U-turn event
TURN_THRESHOLD_DEG      = 45.0   # net rotation that flags a regular turn (not a CLI arg)
WRITER_QUEUE_SIZE       = 60     # buffer depth (~30s at save_fps=2)
IMU_BUFFER_MAXLEN       = 500    # rolling IMU packet history
UTURN_WINDOW_S          = 10.0    # sliding-window length for U-turn detection, only count for total rotation in sliding window, no matter how quick it turns


# Dense-turn fallback (2026-05-19): even if the windowed yaw sum doesn't
# reach DEFAULT_UTURN_THRESHOLD (e.g. the turn was wobbly so the running sum
# self-cancels somewhat, but the operator clearly turned around), the burst
# of turn_event firings is itself a strong U-turn signal. Each turn_event
# = ≥45° (TURN_THRESHOLD_DEG) of rotation since the last event. DENSE_TURN
# events within UTURN_WINDOW_S = ≥3*45° = 135° of rotation → also fire
# uturn_event. This catches U-turns that the window-sum heuristic misses.
DENSE_TURN_FIRE_COUNT   = 3      # ≥ this many turn_event firings in UTURN_WINDOW_S → U-turn
RGB_SIZE                = (1920, 1080)   # CAM_A output
MONO_SIZE               = (640,  480)    # CAM_B / CAM_C native (OV7251)

# ── Static-block detection ─────────────────────────────────────────────────────
# Operator-driven static checkpoints: once the IMU is observed to be still for
# STABILIZE_WINDOW_S seconds, the capture briefly switches to a higher save
# rate and tags those frames with `static_block_id` so downstream gravity
# alignment can prefer them. State machine:
#   MOVING --(static)-->  STABILIZING --(2s elapsed)--> CAPTURING
#                ^                                          |
#                |                                  (1.5s elapsed)
#                +-----<-- STATIC_OK <-----(motion resumed)-+
STATIC_GYRO_THRESHOLD_DPS  = 2.0    # per-axis gyro magnitude below this = static candidate
STATIC_ACCEL_STD_THRESHOLD = 0.10   # accel-norm std (m/s²) over ACCEL_STD_WINDOW_S
ACCEL_STD_WINDOW_S         = 0.25   # rolling window length for accel-norm std
STABILIZE_WINDOW_S         = 2.0    # observation length required before CAPTURING
STATIC_BLOCK_DURATION_S    = 1.5    # how long the high-rate capture lasts
STATIC_BLOCK_SAVE_FPS      = 10.0   # save FPS during the static block (overrides --save_fps)
MOTION_EMIT_MIN_INTERVAL_S = 0.20   # rate-limit STABILIZING progress emissions to stdout
# Small tolerance applied to the CAPTURING → STATIC_OK boundary so that a
# motion sample arriving on the exact final tick — or floating-point drift in
# the IMU device timestamp — doesn't abort an effectively-complete block.
BLOCK_COMPLETE_TOLERANCE_S = 0.010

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
        # Sliding window of (ts_s, dx, dy, dz) gyro integrations within
        # UTURN_WINDOW_S — used to detect a *fast* U-turn while staying immune
        # to slow accumulation across multiple L-turns (e.g. loop-shaped runs).
        self.uturn_window: collections.deque = collections.deque()
        self._last_gyro_ts_s: float | None = None
        # Timestamps (seconds) of recent turn_event firings, kept trimmed to
        # the UTURN_WINDOW_S sliding window. Used by the dense-turn fallback
        # path to flag U-turns whose net rotation slipped past the window-sum
        # threshold but still produced a burst of turn_events.
        self.turn_event_times: collections.deque = collections.deque()

    def reset_integrator(self):
        with self.lock:
            self.gyro_accum_deg = {"x": 0.0, "y": 0.0, "z": 0.0}

    def reset_turn(self):
        with self.lock:
            self.turn_accum_deg = {"x": 0.0, "y": 0.0, "z": 0.0}

    def record_turn_event(self, ts_s: float):
        """Log a turn_event firing at ts_s and trim the window."""
        with self.lock:
            self.turn_event_times.append(ts_s)
            cutoff = ts_s - UTURN_WINDOW_S
            while self.turn_event_times and self.turn_event_times[0] < cutoff:
                self.turn_event_times.popleft()

    def dense_turn_count(self, ts_s: float) -> int:
        """Number of turn_events within the trailing UTURN_WINDOW_S seconds."""
        with self.lock:
            cutoff = ts_s - UTURN_WINDOW_S
            while self.turn_event_times and self.turn_event_times[0] < cutoff:
                self.turn_event_times.popleft()
            return len(self.turn_event_times)

    def _uturn_window_sum(self) -> dict:
        return {
            "x": sum(e[1] for e in self.uturn_window),
            "y": sum(e[2] for e in self.uturn_window),
            "z": sum(e[3] for e in self.uturn_window),
        }

    def snapshot(self, frame_ts_ms: float):
        """
        Return (accel, gyro, gyro_integrated_deg, turn_accum_deg, uturn_window_deg).
        uturn_window_deg is the net rotation in the trailing UTURN_WINDOW_S seconds.
        All values are plain dicts safe for json.dump.
        Returns None sensor values if buffer is empty.
        """
        with self.lock:
            accum        = {k: v for k, v in self.gyro_accum_deg.items()}
            turn_accum   = {k: v for k, v in self.turn_accum_deg.items()}
            uturn_window = self._uturn_window_sum()
            if not self.buffer:
                return None, None, accum, turn_accum, uturn_window
            best = min(self.buffer, key=lambda p: abs(p["ts_ms"] - frame_ts_ms))
            return (
                {k: best["accel"][k] for k in "xyz"},
                {k: best["gyro"][k]  for k in "xyz"},
                accum,
                turn_accum,
                uturn_window,
            )

    def max_accum_deg(self) -> float:
        with self.lock:
            return max(abs(v) for v in self.gyro_accum_deg.values())

    def max_turn_deg(self) -> float:
        with self.lock:
            return max(abs(v) for v in self.turn_accum_deg.values())

    def max_uturn_deg(self) -> float:
        with self.lock:
            s = self._uturn_window_sum()
            return max(abs(s["x"]), abs(s["y"]), abs(s["z"]))


# ── Motion classification state ───────────────────────────────────────────────
class MotionState:
    """
    Drives the static-block lifecycle from raw IMU samples.

    Single update() entry point called by the IMU reader on every packet.
    Emits one-line `[motion] state=... key=value ...` records to stdout when
    state changes or when STABILIZING progress crosses an emit-rate boundary,
    so the FastAPI parent process can surface motion status to the UI.
    """

    MOVING      = "MOVING"
    STABILIZING = "STABILIZING"
    CAPTURING   = "CAPTURING"
    STATIC_OK   = "STATIC_OK"

    def __init__(self):
        self.lock = threading.Lock()
        self.state              = self.MOVING
        self.stabilize_start_ts = None     # ts_s when STABILIZING began
        self.capture_start_ts   = None     # ts_s when CAPTURING began
        self.current_block_id   = None     # int while in CAPTURING; else None
        self.blocks_captured    = 0
        self._next_block_id     = 0
        # Rolling buffer of recent accel norms for std computation.
        self._accel_norm_window: collections.deque = collections.deque()  # (ts_s, norm)
        # Rate-limit STABILIZING progress emissions. Tracks the IMU device
        # timestamp (ts_s) of the last emit, not wall-clock, so it stays
        # consistent with the values driving the state machine.
        self._last_emit_ts      = 0.0

        # Per-block frame-index records, populated as frames are saved during
        # CAPTURING. Aborted blocks (CAPTURING → MOVING) are discarded; only
        # blocks that reach STATIC_OK are committed to `completed_blocks`.
        self.completed_blocks: list[dict] = []
        self._current_block_record: dict | None = None

        # Emit an initial state so the UI starts in a known state.
        self._emit_locked(0.0, self.MOVING)

    def update(self, ts_s: float, gyro_rad_s: tuple, accel_m_s2: tuple):
        """Called once per IMU packet from the reader thread.

        ts_s         : device timestamp in seconds
        gyro_rad_s   : (gx, gy, gz) in rad/s
        accel_m_s2   : (ax, ay, az) in m/s²
        """
        gyro_max_dps = math.degrees(max(abs(g) for g in gyro_rad_s))
        accel_norm   = math.sqrt(sum(a * a for a in accel_m_s2))

        with self.lock:
            # Maintain the rolling accel-norm window.
            self._accel_norm_window.append((ts_s, accel_norm))
            cutoff = ts_s - ACCEL_STD_WINDOW_S
            while self._accel_norm_window and self._accel_norm_window[0][0] < cutoff:
                self._accel_norm_window.popleft()

            # Compute accel-norm std once we have enough samples in the window.
            if len(self._accel_norm_window) >= 10:
                norms = [n for _, n in self._accel_norm_window]
                mean  = sum(norms) / len(norms)
                var   = sum((n - mean) ** 2 for n in norms) / len(norms)
                accel_std = math.sqrt(var)
            else:
                accel_std = float("inf")

            is_static = (gyro_max_dps < STATIC_GYRO_THRESHOLD_DPS
                         and accel_std < STATIC_ACCEL_STD_THRESHOLD)

            if self.state == self.MOVING:
                if is_static:
                    self.state = self.STABILIZING
                    self.stabilize_start_ts = ts_s
                    self._emit_locked(ts_s, self.STABILIZING, progress=0.0)

            elif self.state == self.STABILIZING:
                if not is_static:
                    self.state = self.MOVING
                    self.stabilize_start_ts = None
                    self._emit_locked(ts_s, self.MOVING)
                else:
                    elapsed = ts_s - self.stabilize_start_ts
                    if elapsed >= STABILIZE_WINDOW_S:
                        self.current_block_id = self._next_block_id
                        self._next_block_id += 1
                        self.state = self.CAPTURING
                        self.capture_start_ts = ts_s
                        self._emit_locked(ts_s, self.CAPTURING,
                                          block_id=self.current_block_id)
                    elif (ts_s - self._last_emit_ts) >= MOTION_EMIT_MIN_INTERVAL_S:
                        # Progress tick for the UI progress bar.
                        self._emit_locked(ts_s, self.STABILIZING,
                                          progress=elapsed / STABILIZE_WINDOW_S)

            elif self.state == self.CAPTURING:
                elapsed = ts_s - self.capture_start_ts
                if elapsed >= STATIC_BLOCK_DURATION_S - BLOCK_COMPLETE_TOLERANCE_S:
                    # Block completed — commit regardless of the current
                    # sample's is_static. A motion sample arriving on the
                    # very last tick must not abort an effectively-complete
                    # block (off-by-one on the boundary).
                    self.blocks_captured += 1
                    self.state = self.STATIC_OK
                    # Commit the block record only if at least one frame
                    # was actually saved during CAPTURING. A 0-frame block
                    # would mean save_fps was so low the window passed
                    # without producing a save — log nothing.
                    if self._current_block_record is not None:
                        self.completed_blocks.append(self._current_block_record)
                        self._current_block_record = None
                    self._emit_locked(ts_s, self.STATIC_OK,
                                      block_id=self.current_block_id,
                                      blocks_captured=self.blocks_captured)
                elif not is_static:
                    # Operator moved before the block finished; abort it.
                    # The block_id stays consumed (we don't recycle ids) and
                    # the partial frame record is discarded.
                    self.state = self.MOVING
                    self.capture_start_ts = None
                    aborted_id = self.current_block_id
                    self.current_block_id = None
                    self._current_block_record = None
                    self._emit_locked(ts_s, self.MOVING,
                                      aborted_block_id=aborted_id)

            elif self.state == self.STATIC_OK:
                if not is_static:
                    self.state = self.MOVING
                    self.capture_start_ts = None
                    self.current_block_id = None
                    self._emit_locked(ts_s, self.MOVING)

    def is_capturing(self) -> bool:
        """True while in the high-rate static-block capture window."""
        with self.lock:
            return self.state == self.CAPTURING

    def snapshot_for_frame(self) -> tuple:
        """Returns (state, current_block_id) for tagging an outgoing frame."""
        with self.lock:
            return self.state, self.current_block_id

    def record_saved_frame(self, frame_idx: int):
        """Notify the state machine that frame `frame_idx` was just saved.

        Called by the main capture loop right before `saved_count += 1`.
        Only frames written while state==CAPTURING extend the active block
        record; frames in other states are ignored here (their tagging lives
        in per-frame imu.json).
        """
        with self.lock:
            if self.state != self.CAPTURING:
                return
            if self._current_block_record is None:
                self._current_block_record = {
                    "id":          self.current_block_id,
                    "first_frame": frame_idx,
                    "last_frame":  frame_idx,
                    "n_frames":    1,
                }
            else:
                self._current_block_record["last_frame"] = frame_idx
                self._current_block_record["n_frames"]   = (
                    frame_idx - self._current_block_record["first_frame"] + 1
                )

    def get_static_blocks_manifest(self) -> dict:
        """Return the cumulative static-block manifest for end-of-session save."""
        with self.lock:
            return {
                "n_static_blocks": len(self.completed_blocks),
                "static_blocks":   [dict(b) for b in self.completed_blocks],
            }

    def _emit_locked(self, ts_s: float, new_state: str, **fields):
        """Print a `[motion] ...` line to stdout. Caller must hold self.lock.

        ts_s is the IMU device timestamp of the triggering sample (or 0.0 for
        the synthetic init emit). We record it as `_last_emit_ts` so the
        rate-limit check stays on the same clock the state machine uses.
        """
        self._last_emit_ts = ts_s
        parts = [f"state={new_state}"]
        for k, v in fields.items():
            if isinstance(v, float):
                parts.append(f"{k}={v:.3f}")
            else:
                parts.append(f"{k}={v}")
        print(f"[motion] {' '.join(parts)}", flush=True)


# ── IMU reader thread ──────────────────────────────────────────────────────────
def imu_reader_thread(imu_queue, imu_state: ImuState, motion_state: MotionState):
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
                            imu_state.gyro_accum_deg["x"] += dx
                            imu_state.gyro_accum_deg["y"] += dy
                            imu_state.gyro_accum_deg["z"] += dz
                            imu_state.turn_accum_deg["x"] += dx
                            imu_state.turn_accum_deg["y"] += dy
                            imu_state.turn_accum_deg["z"] += dz
                            imu_state.uturn_window.append((gyro_ts_s, dx, dy, dz))
                            cutoff = gyro_ts_s - UTURN_WINDOW_S
                            while imu_state.uturn_window and imu_state.uturn_window[0][0] < cutoff:
                                imu_state.uturn_window.popleft()
                    imu_state._last_gyro_ts_s = gyro_ts_s
                    imu_state.buffer.append(entry)

                # Drive the static-block detector on the same packet. Kept
                # outside imu_state.lock to avoid holding two locks at once.
                motion_state.update(
                    gyro_ts_s,
                    (gyro.x, gyro.y, gyro.z),
                    (accel.x, accel.y, accel.z),
                )

        except Exception as e:
            print(f"[imu] WARNING: {e}", file=sys.stderr)


# ── Static-block manifest writer ──────────────────────────────────────────────
def write_static_blocks_manifest(exp_dir: Path, motion_state: MotionState):
    """Write static_blocks.json to the experiment dir.

    Idempotent — safe to call from both the normal-shutdown path and the
    `finally` block guarding Ctrl+C. The downstream segment_oakd.py reads
    this manifest to place cuts so adjacent segments fully share each static
    block.
    """
    manifest = motion_state.get_static_blocks_manifest()
    manifest["session_end"] = datetime.now().isoformat(timespec="seconds")
    out_path = exp_dir / "static_blocks.json"
    try:
        with open(out_path, "w") as f:
            json.dump(manifest, f, indent=2)
        print(f"[capture] static_blocks.json saved  "
              f"({manifest['n_static_blocks']} block(s))")
    except Exception as e:
        print(f"[capture] WARNING: could not write static_blocks.json: {e}",
              file=sys.stderr)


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
    stereo.initialConfig.postProcessing.spatialFilter.enable = False
    # stereo.initialConfig.postProcessing.spatialFilter.holeFillingRadius = 2
    # stereo.initialConfig.postProcessing.spatialFilter.alpha = 0.5
    # stereo.initialConfig.postProcessing.spatialFilter.delta = 20
    mono_left.requestFullResolutionOutput(fps=fps).link(stereo.left)
    mono_right.requestFullResolutionOutput(fps=fps).link(stereo.right)

    sync = pipeline.create(dai.node.Sync)
    sync.setSyncThreshold(timedelta(milliseconds=10))
    #(default) then the node will only send a message if successfully synchronized
    sync.setSyncAttempts(-1)

    rgb_cam.requestOutput(size=(1920, 1080), fps=fps).link(sync.inputs["rgb"])
    stereo.rectifiedLeft.link(sync.inputs["left"])
    stereo.rectifiedRight.link(sync.inputs["right"])
    stereo.depth.link(sync.inputs["depth"])

    sync_queue = sync.out.createOutputQueue(maxSize=8, blocking=False)

    # IMU node
    imu = pipeline.create(dai.node.IMU)
    imu.enableIMUSensor(dai.IMUSensor.ACCELEROMETER_RAW, 480)
    imu.enableIMUSensor(dai.IMUSensor.GYROSCOPE_RAW, 400)
    imu.setBatchReportThreshold(1)
    imu.setMaxBatchReports(10)
    imu_queue = imu.out.createOutputQueue(maxSize=100, blocking=False)

    return pipeline, sync_queue, imu_queue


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
        # Default depth_source flipped 2026-05-20: stereo → fused.
        # Stereo alone is noisy / hole-y on metal HVAC surfaces; DA3 alone
        # has per-segment scale drift. "fused" runs fuse_stereo_da3.py to
        # per-frame affine-fit DA3 → stereo, producing depth_fused.npy with
        # DA3 coverage + stereo metric calibration. Pipeline order:
        #   capture → extract_poses_mast3r → fuse_stereo_da3 → back_projection
        # Override at processing time by editing config.txt before
        # back_projection.py if you want raw stereo / DA3 instead.
        f.write(f"depth_source       : fused\n")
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

    pipeline, q_sync, q_imu = build_pipeline(args.fps)
    pipeline.start()

    imu_state    = ImuState()
    motion_state = MotionState()
    imu_thread = threading.Thread(
        target=imu_reader_thread,
        args=(q_imu, imu_state, motion_state),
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

            try:
                grp = q_sync.get()
            except RuntimeError:
                continue
            in_rgb = grp["rgb"]
            in_left = grp["left"]
            in_right = grp["right"]
            in_depth = grp["depth"]

            # Save stereo intrinsics once using actual depth frame resolution
            if not stereo_intrinsics_saved:
                dh, dw = in_depth.getFrame().shape[:2]
                save_stereo_intrinsics(pipeline, exp_dir, dw, dh)
                stereo_intrinsics_saved = True

            now = time.monotonic() - t_start

            # ── Adaptive save decision ────────────────────────────────────────
            # During a static-block CAPTURING window the effective save gap
            # shrinks so we densely sample the still moment (e.g. 10 FPS for
            # ~1.5s → ~15 static frames per block). Outside that window the
            # configured save_fps applies.
            in_static_capture = motion_state.is_capturing()
            eff_gap_sec       = ((1.0 / STATIC_BLOCK_SAVE_FPS)
                                 if in_static_capture else max_gap_sec)

            time_elapsed   = (now - last_saved_wall) >= eff_gap_sec
            gyro_exceeded  = imu_state.max_accum_deg() >= gyro_thresh_deg

            if not time_elapsed and not gyro_exceeded:
                continue

            if in_static_capture:
                motion_trigger = "static_block"
            elif gyro_exceeded:
                motion_trigger = "gyro"
            else:
                motion_trigger = "time"
            last_saved_wall = now

            # ── Timestamps (device clock, ms) ─────────────────────────────────
            rgb_ts   = in_rgb.getTimestampDevice().total_seconds()   * 1000
            left_ts  = in_left.getTimestampDevice().total_seconds()  * 1000
            right_ts = in_right.getTimestampDevice().total_seconds() * 1000
            depth_ts = in_depth.getTimestampDevice().total_seconds() * 1000
            left_depth_delta = abs(left_ts - depth_ts)
            left_rgb_delta = abs(left_ts - rgb_ts)

            # ── Collect IMU snapshot before resetting integrators ─────────────
            turn_event  = imu_state.max_turn_deg()  >= TURN_THRESHOLD_DEG

            # U-turn detection: TWO independent triggers, either fires uturn_event.
            #
            # Path 1 — window-sum: net rotation in the trailing UTURN_WINDOW_S
            #   crosses uturn_thresh_deg (110° default). Catches sharp, sustained
            #   180°-ish turns.
            # Path 2 — dense turn_events: ≥DENSE_TURN_FIRE_COUNT regular turn_events
            #   fired within the same window. Each turn_event = ≥45° of rotation,
            #   so 3 in a row = ≥135° regardless of how the running sum aggregates.
            #   Catches wobbly U-turns where the window-sum partially cancels itself
            #   but the operator clearly turned around.
            #
            # Before 2026-05-19 only Path 1 existed with a 150° threshold, which
            # missed ~130° real-world U-turns and left U-turn segments stuck in
            # one MASt3R block — causing irreparable 7-8m pose jumps downstream.
            ts_s = left_ts / 1000.0
            if turn_event:
                imu_state.record_turn_event(ts_s)
            dense_turns = imu_state.dense_turn_count(ts_s)

            window_uturn = imu_state.max_uturn_deg() >= uturn_thresh_deg
            dense_uturn  = dense_turns >= DENSE_TURN_FIRE_COUNT
            uturn_event  = window_uturn or dense_uturn
            uturn_trigger = (
                "window+dense" if (window_uturn and dense_uturn) else
                "window"       if window_uturn else
                "dense_turns"  if dense_uturn else
                None
            )

            accel, gyro, gyro_accum, turn_accum, uturn_window = imu_state.snapshot(left_ts)
            imu_state.reset_integrator()
            if turn_event:
                imu_state.reset_turn()
            if uturn_event:
                print(f"[capture] U-TURN detected at frame_{saved_count:06d}  "
                      f"trigger={uturn_trigger}  "
                      f"window_rot={max(abs(v) for v in uturn_window.values()):.1f}° "
                      f"dense_turns={dense_turns}/{DENSE_TURN_FIRE_COUNT}  "
                      f"over {UTURN_WINDOW_S:.1f}s")

            # Capture motion-state at the moment of save for frame-level tagging.
            motion_label, static_block_id = motion_state.snapshot_for_frame()
            is_static_block = (motion_label == MotionState.CAPTURING)

            null_vec = {"x": None, "y": None, "z": None}
            imu_payload = {
                "frame_timestamp_ms":    round(rgb_ts, 3),
                "accel":                 accel if accel is not None else null_vec,
                "gyro":                  gyro  if gyro  is not None else null_vec,
                "gyro_integrated_deg":   {k: round(v, 6) for k, v in gyro_accum.items()},
                "turn_accum_deg":        {k: round(v, 3) for k, v in turn_accum.items()},
                "uturn_window_deg":      {k: round(v, 3) for k, v in uturn_window.items()},
                "uturn_window_sec":      UTURN_WINDOW_S,
                "motion_trigger":        motion_trigger,
                "turn_event":            turn_event,
                "uturn_event":           uturn_event,
                # Diagnostic detail for downstream segment_oakd / debugging:
                # which detector fired (window-sum, dense-turn-count, or both)
                # and how many turn_events are currently in the dense window.
                "uturn_trigger":         uturn_trigger,
                "dense_turn_count":      dense_turns,
                "dense_turn_fire_count": DENSE_TURN_FIRE_COUNT,
                "motion_state":          motion_label,
                "static_block":          is_static_block,
                "static_block_id":       static_block_id if is_static_block else None,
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

            # Tell the motion state machine which frame index this save used,
            # so it can extend the active static-block record. Called BEFORE
            # the counter increment so frame_idx matches the on-disk name.
            motion_state.record_saved_frame(saved_count)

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
        # Persist static-block manifest even if we exited via Ctrl+C, so the
        # partial session is still segmentable by downstream tools.
        write_static_blocks_manifest(exp_dir, motion_state)
        pipeline.stop()


def _validate_timestamps(csv_path: Path):
    ld_deltas, lr_deltas = [], []
    with open(csv_path) as f:
        for row in csv.DictReader(f):
            ld_deltas.append(float(row["left_depth_delta_ms"]))
            lr_deltas.append(float(row["left_rgb_delta_ms"]))
    if not ld_deltas:
        return
    ld_max = max(ld_deltas); lr_max = max(lr_deltas)
    print(f"\n  Timestamp validation:")
    print(f"    Max left↔depth : {ld_max:.3f}ms  [{'OK' if ld_max<1.0 else 'FAIL'}]")
    print(f"    Max left↔rgb   : {lr_max:.3f}ms  [{'OK' if lr_max<10.0 else 'FAIL'}]")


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
        help=(f"Window-sum threshold (degrees) that flags a U-turn event in "
              f"imu.json. Real-world U-turns typically integrate to ~120-150° "
              f"in the trailing UTURN_WINDOW_S=8s window; default {DEFAULT_UTURN_THRESHOLD}° "
              f"catches them while still rejecting 90° L-turns. The dense-"
              f"turn fallback ({DENSE_TURN_FIRE_COUNT}+ turn_events in the same "
              f"window) provides a second trigger for wobbly turns whose "
              f"window-sum partially cancels itself.")
    )
    args = parser.parse_args()

    if args.save_fps > args.fps:
        print(f"[capture] ERROR: --save_fps ({args.save_fps}) cannot exceed --fps ({args.fps})")
        raise SystemExit(1)

    run(args)
