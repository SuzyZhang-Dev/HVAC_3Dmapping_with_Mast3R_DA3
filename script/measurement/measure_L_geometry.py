#!/usr/bin/env python3
"""
measure_L_geometry.py
=====================
Validate a reconstructed L-turn duct against ground truth:
  - cross-section WIDTH  (true 0.80 m) and HEIGHT (true 0.30 m), per leg
  - LEG LENGTH           (true ~3.5 m each)
  - TURN ANGLE between the two legs (true ~90 deg)

Method (robust, per-frame perpendicular cross-section):
  1. Load metric camera path C = poses_metric[:, :3, 3] and the dense cloud.
  2. Split the path into LEG-1 / LEG-2 by the yaw turn: find the camera index
     where the cumulative heading change crosses 50% of the net turn.
  3. Fit each leg's horizontal direction by PCA on its camera positions ->
     unit tangent t (in the X-Y horizontal plane) and perpendicular n.
  4. For each leg, take cloud points whose projection onto t lies within the
     leg's [start,end] extent, then per thin slab (along t) measure:
        width  = p90 - p10 of the perpendicular coordinate (n . xy)
        height = p90 - p10 of Z
     Report the MEDIAN slab width/height (robust to slab outliers).
  5. Leg length = path length of cameras assigned to that leg.
  6. Turn angle = angle between leg-1 and leg-2 tangents.

Up axis: poses are gravity-aligned, so Z is vertical (height), X-Y horizontal.

Usage:
  python measure_L_geometry.py --exp_dir <seg>/exp_*  [--out fig.png]
"""
import argparse, os, json
import numpy as np

TRUE_W, TRUE_H, TRUE_LEG, TRUE_TURN = 0.80, 0.30, 3.5, 90.0


def load_ply_xyz(path):
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii", "replace")
    n, props = 0, []
    for line in header.splitlines():
        if line.startswith("element vertex"):
            n = int(line.split()[-1])
        elif line.startswith("property") and "list" not in line:
            props.append((line.split()[1], line.split()[2]))
    npmap = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1",
             "uint8": "u1", "int": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}
    dt = np.dtype([(nm, npmap[t]) for t, nm in props])
    arr = np.frombuffer(data[end:], dtype=dt, count=n)
    return np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)


def split_legs_imu(exp_dir, n_cam):
    """Split into two legs at the IMU yaw turn (robust). Returns (k, net_deg)
    where cameras [0:k] = leg1, [k:] = leg2. Falls back to mid-split if no IMU."""
    import glob
    frs = sorted(glob.glob(os.path.join(exp_dir, "frames", "frame_*")))
    if not frs:
        return n_cam // 2, float("nan")
    ts, gy = [], []
    for fd in frs:
        d = json.load(open(os.path.join(fd, "imu.json")))
        ts.append(d["frame_timestamp_ms"] / 1000.0)
        gy.append(d["gyro"]["y"])
    ts = np.asarray(ts); gy = np.asarray(gy)
    cum = np.concatenate([[0], np.cumsum(0.5 * (gy[1:] + gy[:-1]) * np.diff(ts))])
    cum = np.degrees(cum)
    net = cum[-1]
    k = int(np.argmin(np.abs(cum - net / 2.0)))
    # frame index maps 1:1 to camera index (image order == frame order)
    k = max(2, min(k, n_cam - 2))
    return k, net


def leg_frame(Cleg):
    """PCA horizontal tangent (unit) + perpendicular for one leg's cameras."""
    P = Cleg[:, :2] - Cleg[:, :2].mean(0)
    u, s, vt = np.linalg.svd(P, full_matrices=False)
    t = vt[0]
    t = t / np.linalg.norm(t)
    # orient along travel
    if np.dot(Cleg[-1, :2] - Cleg[0, :2], t) < 0:
        t = -t
    n = np.array([-t[1], t[0]])
    return t, n


def measure_leg(xyz, Cleg, t, n, slab=0.15, margin=0.3):
    """Per-slab width/height for points near this leg."""
    o = Cleg[:, :2].mean(0)
    s_cam = (Cleg[:, :2] - o) @ t
    s0, s1 = s_cam.min() - margin, s_cam.max() + margin
    s_pts = (xyz[:, :2] - o) @ t
    perp = (xyz[:, :2] - o) @ n
    # restrict to points whose perpendicular dist is plausibly inside a duct
    # (<1.5 m off the camera line) and within leg extent
    sel = (s_pts >= s0) & (s_pts <= s1) & (np.abs(perp) < 1.5)
    s_pts, perp, z = s_pts[sel], perp[sel], xyz[sel, 2]
    widths, heights = [], []
    edges = np.arange(s0, s1 + slab, slab)
    for a, b in zip(edges[:-1], edges[1:]):
        m = (s_pts >= a) & (s_pts < b)
        if m.sum() < 30:
            continue
        widths.append(np.percentile(perp[m], 90) - np.percentile(perp[m], 10))
        heights.append(np.percentile(z[m], 90) - np.percentile(z[m], 10))
    return (np.array(widths), np.array(heights), int(sel.sum()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--poses", default="poses_metric.npy")
    ap.add_argument("--cloud", default="final_output/dense_pointcloud.ply")
    ap.add_argument("--slab", type=float, default=0.15)
    args = ap.parse_args()

    P = np.load(os.path.join(args.exp_dir, "mast3r_output", args.poses))
    C = P[:, :3, 3]
    xyz = load_ply_xyz(os.path.join(args.exp_dir, args.cloud))

    k, net_turn = split_legs_imu(args.exp_dir, len(C))
    path = float(np.sum(np.linalg.norm(np.diff(C, axis=0), axis=1)))
    g = 3  # guard band: drop a few frames around the turn for clean PCA tangents
    legs = {"LEG-1": C[:max(2, k - g)], "LEG-2": C[min(len(C) - 2, k + g):]}
    tangents = {}
    print(f"\n=== {os.path.basename(os.path.dirname(args.exp_dir))} : "
          f"{os.path.basename(args.exp_dir)} ===")
    print(f"cloud {len(xyz):,} pts | total path {path:.2f} m | net heading turn {net_turn:.0f} deg")
    print(f"split at camera {k}/{len(C)}")
    print(f"{'leg':7s} {'len(m)':>7s} {'W med(m)':>9s} {'W p25-75':>14s} "
          f"{'H med(m)':>9s} {'#slabs':>7s} {'#pts':>8s}")
    rows = {}
    for name, Cleg in legs.items():
        t, n = leg_frame(Cleg)
        tangents[name] = t
        leglen = float(np.sum(np.linalg.norm(np.diff(Cleg, axis=0), axis=1)))
        w, h, npts = measure_leg(xyz, Cleg, t, n, slab=args.slab)
        if len(w) == 0:
            print(f"{name:7s} {leglen:7.2f}   (no populated slabs)")
            continue
        wmed = np.median(w); hmed = np.median(h)
        w25, w75 = np.percentile(w, 25), np.percentile(w, 75)
        rows[name] = dict(len=leglen, w=wmed, h=hmed)
        print(f"{name:7s} {leglen:7.2f} {wmed:9.2f}  [{w25:.2f},{w75:.2f}]  "
              f"{hmed:9.2f} {len(w):7d} {npts:8d}")

    ang = np.degrees(np.arccos(np.clip(
        np.dot(tangents['LEG-1'], tangents['LEG-2']), -1, 1)))
    print(f"\nturn angle between legs (PCA) = {ang:.0f} deg   (true ~{TRUE_TURN:.0f})")
    print(f"GROUND TRUTH: width {TRUE_W} m | height {TRUE_H} m | leg ~{TRUE_LEG} m")
    print("error vs truth:")
    for name, r in rows.items():
        print(f"  {name}: W {r['w']:.2f} ({(r['w']-TRUE_W)/TRUE_W*100:+.0f}%)  "
              f"H {r['h']:.2f} ({(r['h']-TRUE_H)/TRUE_H*100:+.0f}%)  "
              f"len {r['len']:.2f} ({(r['len']-TRUE_LEG)/TRUE_LEG*100:+.0f}%)")


if __name__ == "__main__":
    main()
