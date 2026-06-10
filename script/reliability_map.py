#!/usr/bin/env python3
"""
reliability_map.py  -- first prototype of "self-diagnosing reconstruction".
==========================================================================
For a few frames of a segment, fuse THREE independent trust signals into a
per-pixel reliability map, so the reconstruction can FLAG its own untrustworthy
regions instead of failing silently:

  S1  DA3 confidence            (conf_da3.npy)                  -- per pixel
  S2  stereo vs DA3 disagreement |depth_stereo - depth_da3|     -- per pixel
  S3  IMU vs pose rotation residual (gyro rel-rot vs pose rel)  -- per FRAME

Idea: walls (textureless/grazing) show HIGH stereo-DA3 disagreement + LOW conf
-> flagged low-trust. Turn/blow-up frames show HIGH S3 -> flagged at frame level.
The point: the system marks WHERE not to trust the geometry (useful for a robot).

Usage: python reliability_map.py --exp_dir <seg>/exp_*  [--frames 8,30,60]
"""
import argparse, os, glob, json
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def load_stereo_m(path):
    d = np.load(path).astype(np.float32)
    d[(d == 0) | (d >= 65535)] = np.nan          # 0 / saturated = no return
    return d / 1000.0                             # mm -> m


def imu_pose_residual(exp_dir):
    """Per-edge geodesic angle (deg) between gyro relative rotation and MASt3R
    pose relative rotation. Returns array length n_frames (residual[i] = edge i-1->i)."""
    frs = sorted(glob.glob(os.path.join(exp_dir, "frames", "frame_*")))
    pp = os.path.join(exp_dir, "mast3r_output", "poses.npy")
    if not os.path.exists(pp):
        return np.full(len(frs), np.nan)           # no poses (raw frame) -> S3 N/A
    P = np.load(pp)
    R = P[:, :3, :3]
    ts, gy = [], []
    for fd in frs:
        d = json.load(open(os.path.join(fd, "imu.json")))
        ts.append(d["frame_timestamp_ms"] / 1000.0)
        g = d["gyro"]; gy.append([g["x"], g["y"], g["z"]])
    ts = np.asarray(ts); gy = np.asarray(gy)

    def rodr(v):
        a = np.linalg.norm(v)
        if a < 1e-9: return np.eye(3)
        k = v / a
        K = np.array([[0,-k[2],k[1]],[k[2],0,-k[0]],[-k[1],k[0],0]])
        return np.eye(3) + np.sin(a)*K + (1-np.cos(a))*(K@K)

    def geo(A, B):
        c = (np.trace(A.T @ B) - 1) / 2
        return np.degrees(np.arccos(np.clip(c, -1, 1)))

    res = np.zeros(len(frs))
    for i in range(1, len(frs)):
        dt = ts[i] - ts[i-1]
        w = 0.5 * (gy[i] + gy[i-1])
        R_imu = rodr(w * dt)                       # gyro relative rotation i-1->i
        R_pose = R[i-1].T @ R[i]                    # pose relative rotation i-1->i
        res[i] = geo(R_imu, R_pose)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", default=None, help="single-session mode")
    ap.add_argument("--frames", default=None, help="comma list (single-session)")
    ap.add_argument("--pick", default=None,
                    help="cross-session: 'exp_dir@frame,exp_dir@frame,...' "
                         "(each row from its OWN session)")
    ap.add_argument("--disagree_thresh", type=float, default=0.30)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    # Build a list of (exp_dir, frame_index) rows, plus per-exp residual cache.
    rows = []
    _rescache = {}
    if args.pick:
        for piece in args.pick.split(","):
            ed, fi = piece.rsplit("@", 1)
            rows.append((ed.strip(), int(fi)))
    else:
        n = len(sorted(glob.glob(os.path.join(args.exp_dir, "frames", "frame_*"))))
        idxs = ([int(x) for x in args.frames.split(",")] if args.frames
                else [max(1, n // 8), n // 2, n - 5])
        rows = [(args.exp_dir, fi) for fi in idxs]

    fig, axs = plt.subplots(len(rows), 4, figsize=(16, 4 * len(rows)))
    if len(rows) == 1:
        axs = axs[None, :]
    for r, (exp_dir, fi) in enumerate(rows):
        if exp_dir not in _rescache:
            _rescache[exp_dir] = imu_pose_residual(exp_dir)
        res = _rescache[exp_dir]
        frame_dirs = sorted(glob.glob(os.path.join(exp_dir, "frames", "frame_*")))
        fd = frame_dirs[fi]
        sess = os.path.basename(os.path.dirname(os.path.dirname(exp_dir)))
        rgb = plt.imread(os.path.join(fd, "rgb.jpg"))
        st = load_stereo_m(os.path.join(fd, "depth_stereo.npy"))
        da = np.load(os.path.join(fd, "depth_da3.npy")).astype(np.float32)
        cf = np.load(os.path.join(fd, "conf_da3.npy")).astype(np.float32)

        # S2: STEREO SUPPORT -- did hardware stereo return a metric value here?
        #   stereo returns on textured floor/ceiling; textureless walls = NO return
        #   -> pixels with no stereo rely purely on DA3's mono guess (low trust).
        support = np.isfinite(st).astype(np.float32)
        # S1: normalize DA3 confidence to [0,1]
        c01 = np.clip((cf - 1.0) / (np.nanpercentile(cf, 95) - 1.0 + 1e-6), 0, 1)
        # combined per-pixel trust:
        #   anchored by stereo  -> full weight (metric ground truth)
        #   DA3-only (no stereo)-> capped at 0.45, further scaled by DA3 confidence
        trust = np.where(support > 0, 0.55 + 0.45 * c01, 0.45 * c01)

        stereo_pct = 100.0 * support.mean()
        axs[r, 0].imshow(rgb); axs[r, 0].set_title(f"{sess}\nframe {fi}  RGB", fontsize=8)
        im1 = axs[r, 1].imshow(support, cmap="Greens", vmin=0, vmax=1)
        axs[r, 1].set_title(f"S2: stereo support ({stereo_pct:.0f}% anchored)")
        plt.colorbar(im1, ax=axs[r, 1], fraction=0.046)
        im2 = axs[r, 2].imshow(c01, cmap="viridis", vmin=0, vmax=1)
        axs[r, 2].set_title("S1: DA3 confidence (norm)")
        plt.colorbar(im2, ax=axs[r, 2], fraction=0.046)
        im3 = axs[r, 3].imshow(trust, cmap="RdYlGn", vmin=0, vmax=1)
        s3 = "N/A" if not np.isfinite(res[fi]) else f"{res[fi]:.0f}deg"
        axs[r, 3].set_title(f"RELIABILITY (S1+S2)  |  frame S3={s3}")
        plt.colorbar(im3, ax=axs[r, 3], fraction=0.046)
        for a in axs[r]:
            a.axis("off")

    fig.suptitle("Self-diagnosing reconstruction prototype  "
                 "(green=trust geometry, red=do NOT trust)", fontsize=13)
    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "figures", "reliability_map_demo.png")
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    fig.savefig(out, dpi=110)
    print(f"saved -> {out}  ({len(rows)} frames)")


if __name__ == "__main__":
    main()
