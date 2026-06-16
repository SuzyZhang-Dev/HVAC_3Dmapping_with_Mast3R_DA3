#!/usr/bin/env python3
"""
verify_width_mechanism.py
=========================
Diagnose duct-WIDTH reconstruction for an OAK-D (horizontal-baseline stereo)
+ DepthAnything-3 (monocular) fusion segment, and test the mechanism we
established empirically:

  * Raw horizontal-baseline STEREO systematically OVER-READS duct width
    (~+20-25%) because the smooth, textureless side walls are viewed at a
    grazing angle to the horizontal baseline -> stereo can't match them
    (low coverage) and over-reads where it does. HEIGHT (floor/ceiling, which
    are "horizontally fronto-parallel" -> well conditioned) is reliable.

  * DA3 monocular FUSION can pull a wall back to its true position, but ONLY
    when the camera is laterally OFFSET toward that wall (a close, well-
    conditioned visual anchor). A CENTERED traversal (both walls far, symmetric,
    feature-poor) gives DA3 no anchor -> width stays over-read.

So: width is recovered only for OFF-CENTER passes; height is always reliable.

WHAT IT MEASURES (for one exp_dir = .../seg_000/exp_YYYYMMDD_HHMMSS)
  1. per-frame STEREO vs FUSED left/right wall, camera-centre offset, width
     (lateral percentiles of points in a forward depth band)
  2. DA3 correction  = fused_wall - stereo_wall   (per wall; the key signature:
     ~0 when centered, large pull-in of the NEAR wall when offset)
  3. dense-cloud per-slab wall-to-wall WIDTH (mode-to-mode) + HEIGHT
  4. STEREO valid coverage by region: floor / ceiling / left wall / right wall
  5. depth-free IMAGE offset (dark-opening centroid in mono_left) -> independent
     proxy for which way the camera is offset (no depth used)

USAGE
  python verify_width_mechanism.py --exp_dir .../seg_000/exp_20260603_134529
  python verify_width_mechanism.py --exp_dir A --exp_dir B --exp_dir C   # pooled
        (with >=2 exp_dirs it also reports corr(|image offset|, fused width)
         across all pooled frames -- the non-circular test)

NOTES
  * depth_stereo.npy is uint16 millimetres (raw OAK-D); depth_fused.npy is
    float32 metres. Intrinsics are read from <exp_dir>/stereo_intrinsics.json
    (falls back to the OAK-D Lite rectified-left defaults).
  * "left/right wall" here = lateral extreme (p2/p98) of band points, NOT a
    true 3-D wall segmentation -- read it as "lateral point spread", which for
    the DA3-filled fused depth is a fair proxy for the duct boundary.
"""
import argparse
import glob
import json
import os
import numpy as np

# OAK-D Lite rectified left-mono defaults (used if stereo_intrinsics.json absent)
DEF_FX, DEF_FY, DEF_CX, DEF_CY = 454.274, 454.166, 323.467, 248.226
IMG_W, IMG_H = 640, 480


# -- intrinsics ---------------------------------------------------------------
def load_intrinsics(exp_dir):
    p = os.path.join(exp_dir, "stereo_intrinsics.json")
    if os.path.isfile(p):
        d = json.load(open(p))
        return d["fx"], d["fy"], d["cx"], d["cy"]
    return DEF_FX, DEF_FY, DEF_CX, DEF_CY


# -- PLY loader (numpy only) --------------------------------------------------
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


def mode(a, bins=30):
    if len(a) < 30:
        return np.nan
    h, e = np.histogram(a, bins=bins)
    c = 0.5 * (e[:-1] + e[1:])
    return c[h.argmax()]


# -- per-frame measurements ---------------------------------------------------
def load_depth(path, kind):
    d = np.load(path).astype(np.float64)
    if kind == "stereo":
        d[d >= 60000] = 0          # drop saturated/invalid
        d /= 1000.0                # mm -> m
    return d


def band_walls(depth, UU, VV, fx, cx, zlo, zhi):
    """Left/right lateral extreme (p2/p98) of points in a forward depth band."""
    m = (depth > zlo) & (depth < zhi)
    if m.sum() < 800:
        return None
    X = (UU[m] - cx) * depth[m] / fx
    return np.percentile(X, 2), np.percentile(X, 98)


def stereo_coverage(depth_stereo, UU, VV):
    val = (depth_stereo > 0.3) & (depth_stereo < 2.0)
    regs = {
        "floor":  VV > 360,
        "ceil":   VV < 120,
        "Lwall": (UU < 130) & (VV > 150) & (VV < 330),
        "Rwall": (UU > 510) & (VV > 150) & (VV < 330),
    }
    return {k: 100 * (val & r).sum() / r.sum() for k, r in regs.items()}


def image_offset(mono_path, cx):
    """Depth-free: horizontal centroid of the darkest 15% (far opening) minus cx.
    >0 => opening shifted right => camera offset LEFT."""
    try:
        import cv2
    except ImportError:
        return np.nan
    g = cv2.imread(mono_path, cv2.IMREAD_GRAYSCALE)
    if g is None:
        return np.nan
    blur = cv2.GaussianBlur(g, (0, 0), 3)
    dark = (blur < np.percentile(blur, 15)).astype(float)
    col = dark.sum(0)
    if col.sum() == 0:
        return np.nan
    return float((np.arange(IMG_W) * col).sum() / col.sum() - cx)


# -- dense-cloud cross-section ------------------------------------------------
def dense_cross_section(ply_path, n_slabs=6):
    """Per-slab cross-section width & height of the dense cloud.

    Width uses p10-p90 of the lateral coordinate per forward slab: it is stable
    and tracks the true wall-to-wall (matches manual picks). The mode-to-mode
    'wall peak' estimator was found to be FRAGILE -- on some clouds the per-half
    histogram peak lands inside the duct, swinging the per-slab value 0.4-0.85
    and dragging the median down spuriously -- so it is NOT used for the headline
    number (it is the same class of density-peak artifact that misled us early).
    """
    xyz = load_ply_xyz(ply_path)
    sp = np.percentile(xyz, 98, 0) - np.percentile(xyz, 2, 0)
    up, wid, fwd = np.argsort(sp)            # ascending span: up, width, forward
    F, Wd, Up = xyz[:, fwd], xyz[:, wid], xyz[:, up]
    f0, f1 = np.percentile(F, 5), np.percentile(F, 95)
    edges = np.linspace(f0, f1, n_slabs + 1)
    wm, hm = [], []
    for i in range(n_slabs):
        m = (F >= edges[i]) & (F < edges[i + 1])
        if m.sum() < 200:
            continue
        w = Wd[m]
        wm.append(np.percentile(w, 90) - np.percentile(w, 10))    # robust width
        hm.append(np.percentile(Up[m], 90) - np.percentile(Up[m], 10))
    return len(xyz), float(np.nanmedian(wm)), float(np.nanmedian(hm))


# -- per-exp analysis ---------------------------------------------------------
def analyze_exp(exp_dir, zlo, zhi, true_w, true_h, verbose=True):
    fx, fy, cx, cy = load_intrinsics(exp_dir)
    UU, VV = np.meshgrid(np.arange(IMG_W), np.arange(IMG_H))
    frame_dirs = sorted(glob.glob(os.path.join(exp_dir, "frames", "frame_*")))

    SL, SR, FL, FR, IMG, COV = [], [], [], [], [], {"floor": [], "ceil": [], "Lwall": [], "Rwall": []}
    img_off_for_pool, fused_w_for_pool = [], []
    for fd in frame_dirs:
        sp = os.path.join(fd, "depth_stereo.npy")
        fp = os.path.join(fd, "depth_fused.npy")
        mp = os.path.join(fd, "mono_left.jpg")
        s = g = None
        if os.path.isfile(sp):
            ds = load_depth(sp, "stereo")
            s = band_walls(ds, UU, VV, fx, cx, zlo, zhi)
            for k, v in stereo_coverage(ds, UU, VV).items():
                COV[k].append(v)
        if os.path.isfile(fp):
            dg = load_depth(fp, "fused")
            g = band_walls(dg, UU, VV, fx, cx, zlo, zhi)
        io = image_offset(mp, cx) if os.path.isfile(mp) else np.nan
        if s:
            SL.append(s[0]); SR.append(s[1])
        if g:
            FL.append(g[0]); FR.append(g[1])
        if np.isfinite(io):
            IMG.append(io)
        if g and np.isfinite(io):
            img_off_for_pool.append(abs(io)); fused_w_for_pool.append(g[1] - g[0])

    res = {"exp_dir": exp_dir, "n_frames": len(frame_dirs),
           "img_off_pool": img_off_for_pool, "fused_w_pool": fused_w_for_pool}

    def med(x):
        return float(np.median(x)) if len(x) else float("nan")

    res["image_offset_px"] = med(IMG)
    res["stereo_L"], res["stereo_R"] = med(SL), med(SR)
    res["fused_L"], res["fused_R"] = med(FL), med(FR)
    res["stereo_width"] = res["stereo_R"] - res["stereo_L"]
    res["fused_width"] = res["fused_R"] - res["fused_L"]
    res["coverage"] = {k: med(v) for k, v in COV.items()}

    ply = os.path.join(exp_dir, "final_output", "dense_pointcloud.ply")
    if os.path.isfile(ply):
        res["cloud_npts"], res["cloud_width"], res["cloud_height"] = dense_cross_section(ply)
    else:
        res["cloud_npts"] = res["cloud_width"] = res["cloud_height"] = None

    if verbose:
        print_report(res, true_w, true_h)
    return res


def print_report(r, true_w, true_h):
    name = os.path.basename(os.path.dirname(os.path.dirname(r["exp_dir"]))) or r["exp_dir"]
    print(f"\n{'='*64}\n{name}   ({r['n_frames']} frames)   true W={true_w}  H={true_h}\n{'='*64}")
    print(f"IMAGE offset (depth-free): {r['image_offset_px']:+.0f} px   "
          f"(>0 => opening right => camera offset LEFT)")
    print("\nSTEREO -> FUSED (band, lateral percentiles):")
    print(f"  LEFT  wall : {r['stereo_L']:+.3f} -> {r['fused_L']:+.3f}   "
          f"DA3 corr {r['fused_L']-r['stereo_L']:+.3f}")
    print(f"  RIGHT wall : {r['stereo_R']:+.3f} -> {r['fused_R']:+.3f}   "
          f"DA3 corr {r['fused_R']-r['stereo_R']:+.3f}")
    print(f"  WIDTH      : {r['stereo_width']:.3f} -> {r['fused_width']:.3f}   "
          f"(true {true_w})")
    c = r["coverage"]
    print(f"\nSTEREO coverage %: floor {c['floor']:.0f}  ceil {c['ceil']:.0f}  "
          f"Lwall {c['Lwall']:.0f}  Rwall {c['Rwall']:.0f}")
    if r["cloud_width"] is not None:
        print(f"\nDENSE CLOUD ({r['cloud_npts']:,} pts): "
              f"wall-to-wall width {r['cloud_width']:.3f} m   "
              f"height {r['cloud_height']:.3f} m   (both p10-90, robust)")
    verdict = "WIDTH RECOVERED OK" if abs(r["fused_width"] - true_w) < 0.08 else "WIDTH OVER-READ X"
    print(f"\nVERDICT: {verdict}   (fused width {r['fused_width']:.3f} vs true {true_w})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp_dir", action="append", required=True,
                    help="seg_000/exp_... dir (repeatable for pooled correlation)")
    ap.add_argument("--band", type=float, nargs=2, default=[0.7, 0.9],
                    metavar=("ZLO", "ZHI"), help="forward depth band (m)")
    ap.add_argument("--true_w", type=float, default=0.80)
    ap.add_argument("--true_h", type=float, default=0.30)
    args = ap.parse_args()

    all_off, all_w, rows = [], [], []
    for ed in args.exp_dir:
        r = analyze_exp(ed, args.band[0], args.band[1], args.true_w, args.true_h)
        all_off += r["img_off_pool"]; all_w += r["fused_w_pool"]; rows.append(r)

    # consolidated summary table (incl. stereo L/R walls vs fused L/R walls)
    if len(rows) >= 1:
        print(f"\n{'='*94}\nSUMMARY  (band {args.band[0]}-{args.band[1]}m, true W={args.true_w})  "
              f"-- stereo reads ~+/-0.5 regardless of offset; fused reveals it\n{'='*94}")
        print(f"{'capture':22s} {'imgOff':>7} {'stereo L/R':>15} {'fused L/R':>15} "
              f"{'fusedW':>7} {'cloudW':>7} {'verdict':>10}")
        for r in rows:
            nm = os.path.basename(os.path.dirname(os.path.dirname(r["exp_dir"])))[:22]
            cw = f"{r['cloud_width']:.3f}" if r["cloud_width"] is not None else "  n/a"
            ok = "RECOVER" if abs(r["fused_width"] - args.true_w) < 0.08 else "OVER-READ"
            print(f"{nm:22s} {r['image_offset_px']:+7.0f} "
                  f"{r['stereo_L']:+6.2f}/{r['stereo_R']:+5.2f} "
                  f"{r['fused_L']:+6.2f}/{r['fused_R']:+5.2f} "
                  f"{r['fused_width']:7.3f} {cw:>7} {ok:>10}")

    if len(args.exp_dir) >= 2 and len(all_w) > 5:
        off = np.abs(np.array(all_off)); w = np.array(all_w)
        print(f"\n{'='*64}\nPOOLED ({len(w)} frames, {len(args.exp_dir)} captures) "
              f"-- non-circular test\n{'='*64}")
        print(f"  corr(|image offset (depth-free)| , fused width) = "
              f"{np.corrcoef(off, w)[0, 1]:+.2f}")
        for lo, hi in [(0, 80), (80, 120), (120, 400)]:
            mm = (off >= lo) & (off < hi)
            if mm.sum() > 3:
                print(f"    image offset {lo:3d}-{hi:3d}px : "
                      f"mean fused width {w[mm].mean():.3f}  (n={mm.sum()})")


if __name__ == "__main__":
    main()
