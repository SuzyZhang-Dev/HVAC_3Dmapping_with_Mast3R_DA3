#!/usr/bin/env python3
"""
seam_markers.py -- bake "stitch seam" markers into a segment's cloud for MANUAL
================================================================================
stitching (no machine alignment). For one segment it adds, as colored points:
  - ENTRANCE seam (GREEN): a duct cross-section PLANE at the FIRST camera pose,
    plus a viewing frustum showing the camera's forward direction.
  - EXIT seam (RED): same at the LAST camera pose.

Stitch workflow (CloudCompare/Blender): load segment A and segment B together,
drag B so A's RED exit plane meets B's GREEN entrance plane, frustums pointing the
same way. Poses are gravity-aligned (Z up), so you only adjust yaw + translation.

The seam plane is the DUCT CROSS-SECTION (normal = local travel direction; spans
horizontal width x vertical height). It is centred at the boundary camera, which is
the most reliable point of the cloud (the camera was physically there), NOT the
extrapolated cloud front.

Usage:
  python seam_markers.py --exp_dir <seg>/exp_*  [--width 0.8 --height 0.3]
"""
import argparse, os
import numpy as np

UP = np.array([0.0, 0.0, 1.0])          # poses are gravity-aligned -> Z is vertical


def load_ply(path, max_pts=200000):
    with open(path, "rb") as f:
        data = f.read()
    end = data.index(b"end_header\n") + len(b"end_header\n")
    header = data[:end].decode("ascii", "replace")
    n, props = 0, []
    for line in header.splitlines():
        if line.startswith("element vertex"):
            n = int(line.split()[-1])
        elif line.startswith("property") and "list" not in line:
            props.append((line.split()[2], line.split()[1]))   # (name, type)
    npmap = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1",
             "uint8": "u1", "int": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}
    dt = np.dtype([(nm, npmap[t]) for nm, t in props])
    arr = np.frombuffer(data[end:], dtype=dt, count=n)
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)
    if all(c in arr.dtype.names for c in ("red", "green", "blue")):
        rgb = np.stack([arr["red"], arr["green"], arr["blue"]], 1).astype(np.uint8)
    else:
        rgb = np.full((len(xyz), 3), 180, np.uint8)
    if len(xyz) > max_pts:
        sel = np.random.choice(len(xyz), max_pts, replace=False)
        xyz, rgb = xyz[sel], rgb[sel]
    return xyz, rgb


def write_ply(path, xyz, rgb):
    xyz = xyz.astype(np.float32); rgb = rgb.astype(np.uint8)
    dt = np.dtype([("x", "f4"), ("y", "f4"), ("z", "f4"),
                   ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    arr = np.empty(len(xyz), dt)
    arr["x"], arr["y"], arr["z"] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
    arr["red"], arr["green"], arr["blue"] = rgb[:, 0], rgb[:, 1], rgb[:, 2]
    header = (f"ply\nformat binary_little_endian 1.0\n"
              f"element vertex {len(xyz)}\n"
              f"property float x\nproperty float y\nproperty float z\n"
              f"property uchar red\nproperty uchar green\nproperty uchar blue\n"
              f"end_header\n").encode("ascii")
    with open(path, "wb") as f:
        f.write(header); f.write(arr.tobytes())


def local_forward(C, idx, tail, sign):
    """Horizontal travel direction at boundary, averaged over `tail` frames.
    sign=+1 for exit (last), -1 for entrance (first)."""
    if sign > 0:
        seg = C[max(0, idx - tail):idx + 1]
    else:
        seg = C[idx:idx + tail + 1]
    d = seg[-1] - seg[0]
    d[2] = 0.0                                  # project to horizontal (duct axis)
    nrm = np.linalg.norm(d)
    if nrm < 1e-6:
        d = np.array([1.0, 0.0, 0.0])
    else:
        d = d / nrm
    return d


def make_seam(center, fwd, w, h, color, flen):
    """Return (Nx3 points, Nx3 colors) for a cross-section plane + frustum."""
    lateral = np.cross(UP, fwd); lateral /= np.linalg.norm(lateral)   # width dir
    up = UP
    pts = []
    # filled plane (cross-section): dense width x height grid
    for u in np.linspace(-w / 2, w / 2, 110):
        for v in np.linspace(-h / 2, h / 2, 42):
            pts.append(center + u * lateral + v * up)
    # frustum: apex(center) -> far rectangle at flen along fwd (4 thick edges)
    far_c = center + flen * fwd
    corners = [far_c + sx * (w / 2) * lateral + sy * (h / 2) * up
               for sx in (-1, 1) for sy in (-1, 1)]
    for corner in corners:
        for t in np.linspace(0, 1, 90):
            base = center + t * (corner - center)
            for o in np.linspace(-0.01, 0.01, 3):       # thicken the line
                pts.append(base + o * up)
    # bold central forward axis (the "viewing direction")
    for t in np.linspace(0, 1, 120):
        pts.append(center + t * flen * fwd)
    pts = np.array(pts)
    cols = np.tile(np.array(color, np.uint8), (len(pts), 1))
    return pts, cols


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp_dir", required=True)
    ap.add_argument("--poses", default="poses_metric.npy")
    ap.add_argument("--cloud", default="final_output/dense_pointcloud.ply")
    ap.add_argument("--width", type=float, default=0.80)
    ap.add_argument("--height", type=float, default=0.30)
    ap.add_argument("--tail", type=int, default=4, help="frames to average for direction")
    ap.add_argument("--frustum_len", type=float, default=0.6)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    P = np.load(os.path.join(args.exp_dir, "mast3r_output", args.poses))
    C = P[:, :3, 3]
    xyz, rgb = load_ply(os.path.join(args.exp_dir, args.cloud))

    fwd_in  = local_forward(C, 0, args.tail, sign=-1)          # entrance direction
    fwd_out = local_forward(C, len(C) - 1, args.tail, sign=+1)  # exit direction

    p_in, c_in = make_seam(C[0],  fwd_in,  args.width, args.height,
                           (0, 255, 0), args.frustum_len)         # GREEN entrance (pure)
    p_out, c_out = make_seam(C[-1], fwd_out, args.width, args.height,
                             (255, 0, 0), args.frustum_len)        # RED exit (pure)

    out_xyz = np.vstack([xyz, p_in, p_out])
    out_rgb = np.vstack([rgb, c_in, c_out])

    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        "figures", f"{os.path.basename(args.exp_dir)}_seam.ply")
    write_ply(out, out_xyz, out_rgb)
    print(f"saved -> {out}")
    print(f"  cloud {len(xyz):,} pts + GREEN entrance @ {np.round(C[0],2)} "
          f"+ RED exit @ {np.round(C[-1],2)}")
    print(f"  entrance fwd {np.round(fwd_in,2)} | exit fwd {np.round(fwd_out,2)}")
    print("  -> load in CloudCompare; for stitching, snap A's RED plane to B's GREEN plane.")


if __name__ == "__main__":
    main()
