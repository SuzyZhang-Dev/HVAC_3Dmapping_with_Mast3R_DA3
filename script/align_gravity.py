#!/usr/bin/env python3
"""
align_gravity.py
----------------
Align MASt3R reconstruction to world gravity using IMU accelerometer data.
Inputs  (read from <exp_dir>/mast3r_output/ and <exp_dir>/frames/*/imu.json):
  - poses.npy
  - sparse_pointcloud.ply
  - per-frame imu.json  (accel + gyro_integrated_deg)

Outputs (written to <exp_dir>/mast3r_output/):
  - poses_aligned.npy
  - sparse_pointcloud_aligned.ply
  - gravity_alignment.json   (metadata: g_world, R_align, static frames)

Usage:
  python script/align_gravity.py --exp_dir data/experiments/exp_001
"""

import argparse
import json
import sys
import numpy as np
import open3d as o3d
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import get_paths, list_frame_dirs


# ── IMU → Camera rotation ────────────────────────────────────────────────────
# Camera convention: X right, Y down, Z forward.(left handed)
#
# Resolution order for R_imu_to_cam:
#   1. --board_config <path>        explicit board JSON
#   2. --imu_to_cam "9 numbers"     explicit 3x3 matrix
#   3. DEFAULT_BOARD_CONFIG_PATH    auto-loaded if it exists (OAK-D Lite default)
#   4. identity                      fallback if no source available
#
# Step 3 was added so the OAK-D Lite case "just works" without having to
# remember --board_config on every run. Set DEFAULT_BOARD_CONFIG_PATH to a
# different file if you swap to other hardware.
DEFAULT_R_IMU_TO_CAM     = np.eye(3)
DEFAULT_BOARD_CONFIG_PATH = (
    Path(__file__).resolve().parent / "jetson" / "OAK-D-LITE.json"
)
DEFAULT_IMU_SENSOR_KEY   = "BMI"


def euler_rpy_to_matrix(roll_deg, pitch_deg, yaw_deg):
    """Convert roll/pitch/yaw (degrees, X-Y-Z order) to 3x3 rotation matrix."""
    r, p, y = np.deg2rad([roll_deg, pitch_deg, yaw_deg])
    cx, sx = np.cos(r), np.sin(r)
    cy, sy = np.cos(p), np.sin(p)
    cz, sz = np.cos(y), np.sin(y)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def load_imu_to_cam_from_board(board_config_path, sensor_key="BMI"):
    """Read R_imu_to_cam from an OAK-D board config JSON (e.g. OAK-D-LITE.json)."""
    data = json.loads(Path(board_config_path).read_text())
    sensors = data["board_config"]["imuExtrinsics"]["sensors"]
    if sensor_key not in sensors:
        raise KeyError(f"{sensor_key} not in board config imuExtrinsics.sensors")
    ext = sensors[sensor_key]["extrinsics"]
    rpy = ext["rotation"]
    R = euler_rpy_to_matrix(rpy["r"], rpy["p"], rpy["y"])
    to_cam = ext.get("to_cam", "CAM_B")
    return R, to_cam


def parse_imu_json(imu_path):
    """Return (accel_xyz np.array or None, gyro_accum_xyz np.array or None)."""
    data = json.loads(Path(imu_path).read_text())
    accel = data.get("accel")
    accum = data.get("gyro_integrated_deg") or data.get("turn_accum_deg")
    if accel is None or accum is None:
        return None, None
    if accel.get("x") is None:
        return None, None
    a = np.array([accel["x"], accel["y"], accel["z"]], dtype=np.float64)
    g = np.array([accum["x"], accum["y"], accum["z"]], dtype=np.float64)
    return a, g


def detect_static_block_frames(frame_dirs):
    """Frames flagged `static_block: true` in their imu.json (plan J).

    Written during capture by the MotionState detector, which requires BOTH
    gyro magnitude below threshold AND acceleration-norm std below threshold
    sustained for ≥2 s. That is, these are truly stationary samples, free of
    the linear-motion contamination that pollutes the gyro-only heuristic
    when the operator is walking smoothly.

    Returns an empty list for legacy captures that don't have the field.
    """
    static = []
    for i, d in enumerate(frame_dirs):
        imu_path = d / "imu.json"
        if not imu_path.exists():
            continue
        try:
            data = json.loads(imu_path.read_text())
        except Exception:
            continue
        if data.get("static_block") is True:
            static.append(i)
    return static


def detect_static_frames_gyro(frame_dirs, motion_thr_deg):
    """Legacy: frames whose per-frame gyro angular delta is below threshold.

    `gyro_integrated_deg` in imu.json is cumulative since capture start, so
    raw values grow unboundedly. We use the delta between consecutive frames
    as the instantaneous motion estimate. Frame 0 is excluded (no baseline).

    Catches frames where the operator wasn't ROTATING, but happily includes
    smoothly-walking frames whose linear accel pollutes the gravity median.
    Used as the fallback when static_block:true frames aren't available.
    """
    static = []
    prev_accum = None
    for i, d in enumerate(frame_dirs):
        imu_path = d / "imu.json"
        if not imu_path.exists():
            prev_accum = None
            continue
        _, accum = parse_imu_json(imu_path)
        if accum is None:
            prev_accum = None
            continue
        if prev_accum is not None:
            delta_max = float(np.max(np.abs(accum - prev_accum)))
            if delta_max < motion_thr_deg:
                static.append(i)
        prev_accum = accum
    return static


def detect_static_frames(frame_dirs, motion_thr_deg, prefer_static_blocks=True):
    """Pick the highest-quality static frame set available for gravity fit.

    Priority:
      1. static_block:true frames (plan J) — gyro + accel-std verified during
         capture; cleanest IMU samples.
      2. Gyro-only fallback — for legacy captures or when too few static-block
         frames exist (<3).

    Prints a one-line diagnostic comparing the two pools so the operator can
    see how many gyro-only samples would have been "polluted" walking frames.
    """
    block_frames = detect_static_block_frames(frame_dirs)
    gyro_frames  = detect_static_frames_gyro(frame_dirs, motion_thr_deg)

    n_block, n_gyro = len(block_frames), len(gyro_frames)
    print(f"  Static-frame candidates:  static_block:true={n_block}  "
          f"gyro<{motion_thr_deg}°={n_gyro}  "
          f"Δ={n_gyro - n_block} extra gyro-only frames "
          f"(potentially polluted by walking-induced linear accel)")

    if prefer_static_blocks and n_block >= 3:
        print(f"  → Using {n_block} static_block frames (plan J).")
        return block_frames

    if prefer_static_blocks and n_block > 0:
        print(f"  → Only {n_block} static_block frames (need ≥3); "
              f"falling back to gyro-only.")
    elif prefer_static_blocks:
        print(f"  → No static_block frames available; "
              f"falling back to gyro-only (legacy capture).")
    else:
        print(f"  → --no_static_blocks: forced to gyro-only mode.")

    return gyro_frames


def estimate_gravity_world(frame_dirs, poses, static_indices, R_imu_to_cam):
    """Average accel across static frames, transform each to world frame."""
    samples = []
    for i in static_indices:
        a, _ = parse_imu_json(frame_dirs[i] / "imu.json")
        if a is None:
            continue
        g_cam_i   = R_imu_to_cam @ a
        g_world_i = poses[i][:3, :3] @ g_cam_i
        samples.append(g_world_i)
    if not samples:
        raise RuntimeError("No usable accel samples in static frames")
    samples = np.stack(samples, axis=0)
    g_world = np.median(samples, axis=0)
    norm    = np.linalg.norm(g_world)
    print(f"  static samples: {len(samples)}")
    print(f"  sample |a| range: [{np.linalg.norm(samples, axis=1).min():.2f}, "
          f"{np.linalg.norm(samples, axis=1).max():.2f}]  (expect ~9.81)")
    print(f"  median |a|      : {norm:.3f} m/s²")
    print(f"  g_world (raw)   : [{g_world[0]:+.3f}, {g_world[1]:+.3f}, {g_world[2]:+.3f}]")
    if abs(norm - 9.81) > 1.5:
        print(f"  [WARN] gravity magnitude off by {abs(norm-9.81):.2f} m/s² — "
              f"IMU bias significant or motion not truly static")
    return g_world / norm


def rotation_align_vectors(a, b):
    """Smallest rotation taking unit vector a to unit vector b (Rodrigues)."""
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    v = np.cross(a, b)
    s = np.linalg.norm(v)
    c = float(np.dot(a, b))
    if s < 1e-8:
        if c > 0:
            return np.eye(3)
        orth = np.eye(3)[int(np.argmin(np.abs(a)))]
        axis = orth - a * np.dot(orth, a)
        axis /= np.linalg.norm(axis)
        K = np.array([[0, -axis[2], axis[1]],
                      [axis[2], 0, -axis[0]],
                      [-axis[1], axis[0], 0]])
        return np.eye(3) + 2 * K @ K
    K = np.array([[0, -v[2], v[1]],
                  [v[2], 0, -v[0]],
                  [-v[1], v[0], 0]])
    return np.eye(3) + K + K @ K * ((1 - c) / (s * s))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    parser.add_argument("--motion_threshold_deg", type=float, default=1.0,
                        help="Per-frame gyro integrated rotation below this "
                             "counts as static (default 1.0°)")
    parser.add_argument("--imu_to_cam", type=str, default=None,
                        help="9 comma-separated numbers, row-major 3x3. "
                             "Default: identity.")
    parser.add_argument("--board_config", type=str, default=None,
                        help="Path to OAK-D board config JSON "
                             "(e.g. OAK-D-LITE.json). Overrides --imu_to_cam.")
    parser.add_argument("--imu_sensor", type=str, default="BMI",
                        help="Sensor key in board_config imuExtrinsics "
                             "(BMI or BNO). OAK-D Lite uses BMI270.")
    parser.add_argument("--z_up", action="store_true", default=True,
                        help="Align world so Z points up (default). "
                             "Gravity aligned to (0,0,-1).")
    parser.add_argument("--no_static_blocks", action="store_true",
                        help="Disable plan-J preference for `static_block: "
                             "true` frames. Falls back to gyro-only static "
                             "detection (the legacy behaviour). Useful for "
                             "old captures or for A/B testing.")
    args = parser.parse_args()

    paths = get_paths(args.exp_dir)
    mast3r_dir = paths["mast3r_dir"]

    # IMU → camera rotation. See DEFAULT_BOARD_CONFIG_PATH at top of file
    # for resolution order. Auto-loading from the project's checked-in
    # OAK-D Lite board JSON means new captures get correct IMU extrinsics
    # without remembering --board_config every time.
    if args.board_config:
        R_imu_to_cam, to_cam = load_imu_to_cam_from_board(
            args.board_config, args.imu_sensor)
        print(f"IMU→Cam: loaded from {args.board_config}  "
              f"({args.imu_sensor} → {to_cam})\n{R_imu_to_cam}")
    elif args.imu_to_cam:
        vals = [float(x) for x in args.imu_to_cam.split(",")]
        if len(vals) != 9:
            print("[ERROR] --imu_to_cam must be 9 comma-separated numbers")
            sys.exit(1)
        R_imu_to_cam = np.array(vals).reshape(3, 3)
        print(f"IMU→Cam: user-supplied\n{R_imu_to_cam}")
    elif DEFAULT_BOARD_CONFIG_PATH.exists():
        R_imu_to_cam, to_cam = load_imu_to_cam_from_board(
            DEFAULT_BOARD_CONFIG_PATH, args.imu_sensor or DEFAULT_IMU_SENSOR_KEY)
        print(f"IMU→Cam: auto-loaded from "
              f"{DEFAULT_BOARD_CONFIG_PATH}  "
              f"({args.imu_sensor or DEFAULT_IMU_SENSOR_KEY} → {to_cam})\n"
              f"{R_imu_to_cam}")
    else:
        R_imu_to_cam = DEFAULT_R_IMU_TO_CAM
        print(f"IMU→Cam: identity (default — "
              f"{DEFAULT_BOARD_CONFIG_PATH} not found)")

    # Poses
    poses_path = mast3r_dir / "poses.npy"
    if not poses_path.exists():
        print(f"[ERROR] {poses_path} missing — run extract_poses_mast3r.py first")
        sys.exit(1)
    poses = np.load(poses_path)
    print(f"Loaded {len(poses)} poses")

    # Static frames
    frame_dirs = list_frame_dirs(args.exp_dir)
    if len(frame_dirs) < len(poses):
        print(f"[WARN] {len(frame_dirs)} frame dirs vs {len(poses)} poses")
    frame_dirs = frame_dirs[:len(poses)]

    static = detect_static_frames(frame_dirs, args.motion_threshold_deg,
                                   prefer_static_blocks=not args.no_static_blocks)
    print(f"Static frames selected: "
          f"{len(static)} / {len(frame_dirs)} — indices: {static}")
    if len(static) < 3:
        print(f"[ERROR] Need ≥3 static frames. Relax --motion_threshold_deg "
              f"or re-record with a static opener.")
        sys.exit(1)

    # Gravity estimate
    print("Estimating gravity in world frame...")
    accel_world_unit = estimate_gravity_world(
        frame_dirs, poses, static, R_imu_to_cam)

    # Accel points UP (opposite to gravity). To align world so Z is up,
    # rotate accel direction to (0, 0, +1).
    target_up = np.array([0.0, 0.0, 1.0])
    R_align   = rotation_align_vectors(accel_world_unit, target_up)
    gravity_world_after = R_align @ (-accel_world_unit * 9.81)
    print(f"R_align =\n{R_align}")
    print(f"Gravity after alignment: "
          f"[{gravity_world_after[0]:+.2f}, {gravity_world_after[1]:+.2f}, "
          f"{gravity_world_after[2]:+.2f}]  (expect ≈ [0, 0, -9.81])")

    # Apply to poses (c2w: rotate the world)
    T_align = np.eye(4)
    T_align[:3, :3] = R_align
    poses_aligned = np.einsum("ij,njk->nik", T_align, poses)
    np.save(mast3r_dir / "poses_aligned.npy", poses_aligned)
    print(f"Saved → {mast3r_dir / 'poses_aligned.npy'}")

    # Apply to sparse cloud
    sparse_ply = mast3r_dir / "sparse_pointcloud.ply"
    if sparse_ply.exists():
        pcd = o3d.io.read_point_cloud(str(sparse_ply))
        pts = np.asarray(pcd.points)
        pts_aligned = (R_align @ pts.T).T
        pcd.points = o3d.utility.Vector3dVector(pts_aligned)
        out_ply = mast3r_dir / "sparse_pointcloud_aligned.ply"
        o3d.io.write_point_cloud(str(out_ply), pcd)
        print(f"Saved → {out_ply}")
    else:
        print(f"[WARN] {sparse_ply} not found — skipping sparse cloud alignment")

    # Metadata
    meta = {
        "gravity_world_unit_before": (-accel_world_unit).tolist(),
        "gravity_world_after":       gravity_world_after.tolist(),
        "R_align":                   R_align.tolist(),
        "static_frames":             static,
        "motion_threshold_deg":      args.motion_threshold_deg,
        "imu_to_cam":                R_imu_to_cam.tolist(),
        "num_samples":               len(static),
    }
    with open(mast3r_dir / "gravity_alignment.json", "w") as f:
        json.dump(meta, f, indent=2)
    print(f"Saved → {mast3r_dir / 'gravity_alignment.json'}")

    print("\nNext: update back_projection.py to optionally load "
          "poses_aligned.npy and sparse_pointcloud_aligned.ply")


if __name__ == "__main__":
    main()
