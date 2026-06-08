#!/usr/bin/env python3
"""
my_imu.py -- IMU rotation prior for MASt3R's sparse global alignment (Path-3 hook).
=================================================================================
MASt3R's `sparse_ga.py` has 3 tiny guarded hooks that call into this module:
  - top:           `try: import my_imu except: my_imu=None`
  - after init:    `if my_imu and my_imu.ENABLED: my_imu.init_quats(quats, mst)`
  - in loss loop:  `if my_imu and my_imu.ENABLED: loss += my_imu.rot_prior(quats, mst)`

WHY: at a duct turn, consecutive frames lose co-visibility (textureless grazing
walls) -> visual matching fails -> MASt3R over-rotates (we measured 90deg turn
reconstructed as 307deg). The IMU gyro measures that rotation accurately. This
module feeds the IMU relative rotation into the optimizer:
  (A) init_quats : initialize each MST-edge relative rotation from the IMU
  (B) rot_prior  : a soft penalty keeping relative rotations near the IMU value

MASt3R parameterizes poses as per-MST-edge RELATIVE rotations (`quats[j]` =
rotation of cam_j w.r.t. its MST parent cam_i). The IMU gives relative rotations
directly, so the mapping is 1:1 -- no "inverse kinematic chain" needed.

ENABLE (no code edits to the pipeline needed -- pure env vars):
  MY_IMU=1  MY_IMU_EXP=/path/to/seg_000/exp_YYYYMMDD_HHMMSS  MY_IMU_W=5 \
  [MY_IMU_RIC=/path/to/R_ic.npy] [MY_IMU_INIT_ONLY=1] [MY_IMU_TRANSPOSE=1] \
      python script/extract_poses_mast3r.py --exp_dir <same exp_dir>

YOU MUST PROVIDE  R_IC  (IMU-body -> camera rotation, 3x3). Identity is a
placeholder and will give WRONG results. Get it from the OAK-D factory calib
(depthai getCameraExtrinsics IMU<->CAM_B) and save as a 3x3 .npy, point
MY_IMU_RIC at it (or edit R_IC below).

VALIDATE FIRST on a CLEAN segment (e.g. 104217 turn) with MY_IMU_INIT_ONLY=1:
the result should still reproduce (~ -90deg, not break). Use validate() to check
the IMU-vs-pose convention; if inverted, set MY_IMU_TRANSPOSE=1.
"""
import os
import json
import glob
import numpy as np
import torch
import roma

# ----- config (env-overridable) ------------------------------------------------
ENABLED       = bool(os.environ.get("MY_IMU"))
IMU_W         = float(os.environ.get("MY_IMU_W", 5.0))     # prior weight in loss (TUNE)
INIT_ONLY     = bool(os.environ.get("MY_IMU_INIT_ONLY"))   # A only, skip B
REL_TRANSPOSE = bool(os.environ.get("MY_IMU_TRANSPOSE"))   # flip if convention inverted
R_IC          = np.eye(3)                                   # PLACEHOLDER -- replace!
if os.environ.get("MY_IMU_RIC"):
    R_IC = np.load(os.environ["MY_IMU_RIC"]).astype(float)

# ----- internal state ----------------------------------------------------------
_R_WC = None        # list[np 3x3] camera-to-world orientation per frame (index = frame)
_TARGET = {}        # cache: edge (i,j) -> target relative rotmat tensor


def _rodrigues(rotvec):
    a = float(np.linalg.norm(rotvec))
    if a < 1e-9:
        return np.eye(3)
    k = rotvec / a
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * (K @ K)


def _build_orientations(exp_dir):
    """Integrate gyro -> per-frame camera-to-world orientation (R_wi @ R_ic)."""
    fr = sorted(glob.glob(os.path.join(exp_dir, "frames", "frame_*")))
    ts, gyro = [], []
    for fd in fr:
        d = json.load(open(os.path.join(fd, "imu.json")))
        ts.append(d["frame_timestamp_ms"] / 1000.0)
        g = d["gyro"]
        gyro.append([g["x"], g["y"], g["z"]])
    ts = np.asarray(ts)
    gyro = np.asarray(gyro)
    Rwi = np.eye(3)
    out = [Rwi.copy()]
    for k in range(1, len(fr)):
        dt = ts[k] - ts[k - 1]
        w = 0.5 * (gyro[k] + gyro[k - 1])     # trapezoidal angular velocity
        Rwi = Rwi @ _rodrigues(w * dt)        # body-frame increment (right-multiply)
        out.append(Rwi.copy())
    return [R @ R_IC for R in out]            # camera-to-world


def setup(exp_dir, R_ic=None, imu_w=None, rel_transpose=None, enable=True):
    """Load & integrate IMU for one segment. Called lazily from the hooks via
    MY_IMU_EXP, or explicitly from your own code."""
    global _R_WC, _TARGET, ENABLED, IMU_W, R_IC, REL_TRANSPOSE
    if R_ic is not None:
        R_IC = np.asarray(R_ic, float)
    if imu_w is not None:
        IMU_W = float(imu_w)
    if rel_transpose is not None:
        REL_TRANSPOSE = bool(rel_transpose)
    _R_WC = _build_orientations(exp_dir)
    _TARGET = {}
    ENABLED = enable
    placeholder = np.allclose(R_IC, np.eye(3))
    print(f"[my_imu] loaded {len(_R_WC)} frames | IMU_W={IMU_W} | INIT_ONLY={INIT_ONLY} | "
          f"TRANSPOSE={REL_TRANSPOSE} | R_IC={'IDENTITY (PLACEHOLDER!)' if placeholder else 'set'}")
    if placeholder:
        print("[my_imu] WARNING: R_IC is identity -- set the real IMU->camera extrinsic "
              "(MY_IMU_RIC=path.npy) or results will be wrong.")
    return _R_WC


def _ensure_loaded():
    if _R_WC is None and os.environ.get("MY_IMU_EXP"):
        setup(os.environ["MY_IMU_EXP"], enable=ENABLED)


def _rel(i, j):
    R = _R_WC[i].T @ _R_WC[j]                 # cam_i -> cam_j (matches MASt3R rel_cam2cam)
    return R.T if REL_TRANSPOSE else R


# ----- hook A: initialize relative-pose quats from IMU --------------------------
def init_quats(quats, mst):
    _ensure_loaded()
    if _R_WC is None:
        print("[my_imu] init_quats skipped: no IMU loaded (set MY_IMU_EXP or call setup())")
        return
    if len(quats) != len(_R_WC):
        print(f"[my_imu] init_quats SKIPPED: #quats {len(quats)} != #frames {len(_R_WC)} "
              f"(image order must match frame order)")
        return
    dev, dt = quats[0].device, quats[0].dtype
    for i, j in mst[1]:
        R = torch.tensor(_rel(i, j), device=dev, dtype=dt)
        quats[j].data[:] = roma.rotmat_to_unitquat(R)
    print(f"[my_imu] init_quats: seeded {len(mst[1])} edge rotations from IMU")


# ----- hook B: soft IMU relative-rotation prior (differentiable) ----------------
def rot_prior(quats, mst):
    _ensure_loaded()
    if _R_WC is None or INIT_ONLY or len(quats) != len(_R_WC):
        return quats[0].new_zeros(())
    dev, dt = quats[0].device, quats[0].dtype
    Rc = roma.unitquat_to_rotmat(torch.nn.functional.normalize(torch.stack(quats), dim=1))
    loss = quats[0].new_zeros(())
    for i, j in mst[1]:
        key = (i, j)
        if key not in _TARGET:
            _TARGET[key] = torch.tensor(_rel(i, j), device=dev, dtype=dt)
        Rd = Rc[j].transpose(-1, -2) @ _TARGET[key]
        cos = ((Rd[0, 0] + Rd[1, 1] + Rd[2, 2]) - 1.0) * 0.5
        ang = torch.arccos(cos.clamp(-1 + 1e-6, 1 - 1e-6))   # geodesic angle (rad)
        loss = loss + ang ** 2
    return IMU_W * loss / max(1, len(mst[1]))


# ----- offline convention check (run before enabling) --------------------------
def validate(exp_dir, poses_npy):
    """Compare net IMU yaw to a reference poses.npy heading; reports if you should
    set MY_IMU_TRANSPOSE. Run on a CLEAN segment that already reconstructed OK."""
    Rwc = _build_orientations(exp_dir)
    P = np.load(poses_npy)
    R = P[:, :3, :3]
    def ang(A, B):
        c = (np.trace(A.T @ B) - 1) / 2
        return np.degrees(np.arccos(np.clip(c, -1, 1)))
    imu_net = ang(Rwc[0], Rwc[-1])
    pose_net = ang(R[0], R[-1])
    print(f"[my_imu.validate] IMU net rotation {imu_net:.0f} deg | pose net {pose_net:.0f} deg "
          f"(R_IC={'identity' if np.allclose(R_IC, np.eye(3)) else 'set'})")
    print("  if these are close -> convention OK; if very different -> check R_IC / try MY_IMU_TRANSPOSE")


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3:
        validate(sys.argv[1], sys.argv[2])
    else:
        print("usage: python my_imu.py <exp_dir> <poses.npy>   # convention check")
