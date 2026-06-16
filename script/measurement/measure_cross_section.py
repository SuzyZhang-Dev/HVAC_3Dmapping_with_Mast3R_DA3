#!/usr/bin/env python3
"""
measure_cross_section.py
========================
Robustly measure the cross-section (width x height) of a duct-like point cloud,
sliced along its travel axis. Designed for the HVAC 3D-mapping pipeline output
(`dense_pointcloud.ply` / `dense_pointcloud_tsdf.ply`), which is in the
gravity-aligned world frame (Z up).

WHY THIS EXISTS
---------------
Eyeballing wall points in a viewer always overshoots: the OAK-D stereo baseline
is HORIZONTAL, so when the robot looks straight down the duct the side walls are
viewed at grazing angle and their depth is over-estimated, increasingly with
distance ("flare"). This pushes side-wall points OUTWARD and leaves a sparse
fan-shaped tail. Floor/ceiling (horizontal planes) are matched fine by the
horizontal baseline, so HEIGHT is reliable; WIDTH is biased high.

This script:
  * isolates each forward slab,
  * measures HEIGHT from the dense floor/ceiling (reliable),
  * measures WIDTH with estimators that reject the sparse flare tail
    (density-peak and p5-95), and reports the known grazing bias instead of
    pretending the raw number is the truth.

VALIDITY NOTE
-------------
The optional --corr factor (default 0.88) was calibrated on
session_20260601_141432 (true 300x800 mm duct, camera looking down the axis).
It is ONLY meaningful for similar "look-down-the-axis" captures with the same
sensor. For captures that face the walls frontally the flare disappears and the
raw width is already correct -- do not apply --corr there.

USAGE
-----
  python measure_cross_section.py --ply path/to/dense_pointcloud.ply
  python measure_cross_section.py --ply ... --slab 0.3 --forward auto
  python measure_cross_section.py --ply ... --up z --forward y --width x
"""
import argparse
import struct
import numpy as np


# ─── PLY loader (numpy-only, no open3d dependency) ───────────────────────────
def load_ply_xyz(path):
    with open(path, "rb") as f:
        data = f.read()
    marker = b"end_header\n"
    end = data.index(marker) + len(marker)
    header = data[:end].decode("ascii", errors="replace")
    n = 0
    props = []
    fmt_ascii = "ascii" in header
    for line in header.splitlines():
        if line.startswith("element vertex"):
            n = int(line.split()[-1])
        elif line.startswith("property") and "list" not in line:
            props.append((line.split()[1], line.split()[2]))
    if fmt_ascii:
        rows = data[end:].decode("ascii", "replace").split("\n")
        names = [nm for _, nm in props]
        ix, iy, iz = names.index("x"), names.index("y"), names.index("z")
        out = []
        for r in rows[:n]:
            p = r.split()
            if len(p) <= iz:
                continue
            out.append((float(p[ix]), float(p[iy]), float(p[iz])))
        return np.asarray(out, dtype=np.float64)
    npmap = {"float": "f4", "float32": "f4", "double": "f8", "uchar": "u1",
             "uint8": "u1", "int": "i4", "uint": "u4", "short": "i2", "ushort": "u2"}
    dt = np.dtype([(nm, npmap[t]) for t, nm in props])
    arr = np.frombuffer(data[end:], dtype=dt, count=n)
    return np.stack([arr["x"], arr["y"], arr["z"]], 1).astype(np.float64)


# ─── width estimators (flare-tail rejecting) ─────────────────────────────────
def width_density_peak(x, bin_m=0.01, frac=0.2):
    """Outermost bins whose count exceeds `frac` of the densest bin -> walls.
    Ignores the sparse flare tail beyond the dense wall band."""
    lo, hi = np.percentile(x, 0.5), np.percentile(x, 99.5)
    if hi - lo < bin_m * 3:
        return np.nan
    bins = np.arange(lo, hi + bin_m, bin_m)
    h, edges = np.histogram(x, bins=bins)
    if h.max() == 0:
        return np.nan
    idx = np.where(h > frac * h.max())[0]
    if idx.size < 2:
        return np.nan
    return edges[idx[-1] + 1] - edges[idx[0]]


def width_percentile(x, lo=5, hi=95):
    return np.percentile(x, hi) - np.percentile(x, lo)


# ─── axis auto-detection ─────────────────────────────────────────────────────
def auto_axes(xyz):
    """In the gravity-aligned frame: forward axis has the largest span,
    height (up) the smallest, width the middle one."""
    span = np.percentile(xyz, 98, axis=0) - np.percentile(xyz, 2, axis=0)
    order = np.argsort(span)  # ascending: [up, width, forward]
    up, width, forward = order[0], order[1], order[2]
    return forward, width, up, span


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ply", required=True, help="dense_pointcloud.ply path")
    ap.add_argument("--slab", type=float, default=0.3,
                    help="forward slab thickness (m), default 0.3")
    ap.add_argument("--forward", default="auto", choices=["auto", "x", "y", "z"])
    ap.add_argument("--width", default="auto", choices=["auto", "x", "y", "z"])
    ap.add_argument("--up", default="auto", choices=["auto", "x", "y", "z"])
    ap.add_argument("--min_pts", type=int, default=200,
                    help="skip slabs with fewer points")
    ap.add_argument("--corr", type=float, default=0.88,
                    help="grazing correction factor for width (look-down-axis "
                         "captures only); calibrated on session_20260601_141432")
    ap.add_argument("--true_w", type=float, default=None,
                    help="optional ground-truth width (m) to print error")
    ap.add_argument("--true_h", type=float, default=None,
                    help="optional ground-truth height (m) to print error")
    args = ap.parse_args()

    xyz = load_ply_xyz(args.ply)
    print(f"Loaded {len(xyz):,} points from {args.ply}")

    fA, wA, uA, span = auto_axes(xyz)
    ax = {"x": 0, "y": 1, "z": 2}
    forward = ax[args.forward] if args.forward != "auto" else fA
    width = ax[args.width] if args.width != "auto" else wA
    up = ax[args.up] if args.up != "auto" else uA
    names = "XYZ"
    print(f"axes: forward={names[forward]} (span {span[forward]:.2f}m)  "
          f"width={names[width]} (span {span[width]:.2f}m)  "
          f"up={names[up]} (span {span[up]:.2f}m)")
    if len({forward, width, up}) != 3:
        print("  WARNING: axis assignment is degenerate; pass --forward/--width/--up "
              "explicitly.")

    F, W, U = xyz[:, forward], xyz[:, width], xyz[:, up]
    f0, f1 = np.percentile(F, 2), np.percentile(F, 98)

    wp_peak, wp_p595, hts = [], [], []
    print(f"\n{'forward slab':>16} {'N':>6} {'w_peak':>8} {'w_p5-95':>8} {'height':>8}")
    a = f0
    while a < f1:
        m = (F >= a) & (F < a + args.slab)
        if m.sum() >= args.min_pts:
            wp = width_density_peak(W[m])
            p5 = width_percentile(W[m], 5, 95)
            ht = width_density_peak(U[m])          # robust: dense floor/ceiling band
            if np.isfinite(wp):
                wp_peak.append(wp)
            wp_p595.append(p5)
            if np.isfinite(ht):
                hts.append(ht)
            print(f"{a:7.2f}..{a + args.slab:5.2f} {m.sum():6d} "
                  f"{wp:8.3f} {p5:8.3f} {ht:8.3f}")
        a += args.slab

    if not hts:
        print("\nNo valid slabs. Check axes / --min_pts.")
        return

    W_peak = float(np.median(wp_peak)) if wp_peak else float("nan")
    W_p595 = float(np.median(wp_p595))
    H = float(np.median(hts))

    print("\n" + "=" * 56)
    print("RESULT  (median over slabs)")
    print(f"  HEIGHT                : {H:.3f} m   [reliable]")
    print(f"  WIDTH  density-peak   : {W_peak:.3f} m")
    print(f"  WIDTH  p5-95          : {W_p595:.3f} m")
    print(f"  WIDTH  grazing-corr   : {W_peak * args.corr:.3f} m   "
          f"(x{args.corr}; look-down-axis captures only)")
    print("  NOTE: width is biased HIGH by horizontal-baseline grazing flare on")
    print("        the side walls; height (floor/ceiling) is unaffected.")
    if args.true_w:
        print(f"\n  true width {args.true_w:.3f} -> peak err "
              f"{(W_peak / args.true_w - 1) * 100:+.0f}%, "
              f"corr err {(W_peak * args.corr / args.true_w - 1) * 100:+.0f}%")
    if args.true_h:
        print(f"  true height {args.true_h:.3f} -> err "
              f"{(H / args.true_h - 1) * 100:+.0f}%")
    print("=" * 56)


if __name__ == "__main__":
    main()
