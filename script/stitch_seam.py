#!/usr/bin/env python3
"""
stitch_seam.py -- snap segment B's ENTRANCE pose onto segment A's EXIT pose.
============================================================================
Computes the gravity-constrained rigid transform (yaw about Z + translation; no
pitch/roll, no scale) that places B's FIRST camera (position + heading) onto A's
LAST camera (position + heading), then writes a single merged.ply. This is a
STARTING POINT for manual stitching -- nudge it afterwards if needed.

A and B must be adjacent segments (B's first frame = A's last frame + 1), each
gravity-aligned & metric.

Usage:
  python stitch_seam.py --a <segA>/exp_* --b <segB>/exp_* [--out merged.ply]
"""
import argparse, os
import numpy as np
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from seam_markers import load_ply, write_ply, local_forward, make_seam


def Rz(theta):
    c, s = np.cos(theta), np.sin(theta)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="segment A exp_dir (its EXIT is the seam)")
    ap.add_argument("--b", required=True, help="segment B exp_dir (its ENTRANCE snaps to A)")
    ap.add_argument("--poses", default="poses_metric.npy")
    ap.add_argument("--cloud", default="final_output/dense_pointcloud.ply")
    ap.add_argument("--tail", type=int, default=4)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()

    PA = np.load(os.path.join(args.a, "mast3r_output", args.poses)); CA = PA[:, :3, 3]
    PB = np.load(os.path.join(args.b, "mast3r_output", args.poses)); CB = PB[:, :3, 3]

    exit_c  = CA[-1]; exit_f = local_forward(CA, len(CA) - 1, args.tail, sign=+1)   # A exit
    ent_c   = CB[0];  ent_f  = local_forward(CB, 0, args.tail, sign=-1)              # B entrance

    # yaw that rotates B's entrance heading onto A's exit heading (both horizontal)
    theta = np.arctan2(exit_f[1], exit_f[0]) - np.arctan2(ent_f[1], ent_f[0])
    R = Rz(theta)
    t = exit_c - R @ ent_c                      # snap B entrance position onto A exit
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t

    xyzA, rgbA = load_ply(os.path.join(args.a, args.cloud), max_pts=250000)
    xyzB, rgbB = load_ply(os.path.join(args.b, args.cloud), max_pts=250000)
    xyzB = (R @ xyzB.T).T + t                    # apply transform to B

    # subtle tint so the two pieces are distinguishable at the join
    def tint(rgb, col, w=0.45):
        return (rgb * (1 - w) + np.array(col) * w).astype(np.uint8)
    rgbA = tint(rgbA, (90, 140, 255))            # A cool/blue
    rgbB = tint(rgbB, (255, 150, 70))            # B warm/orange

    # seam markers in merged frame (A red exit + B green entrance, should coincide)
    pr, cr = make_seam(exit_c, exit_f, 0.8, 0.3, (255, 0, 0), 0.6)        # A red exit
    pg, cg = make_seam(R @ ent_c + t, R @ ent_f, 0.8, 0.3, (0, 255, 0), 0.6)  # B green ent (xformed)

    out_xyz = np.vstack([xyzA, xyzB, pr, pg])
    out_rgb = np.vstack([rgbA, rgbB, cr, cg])
    out = args.out or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "figures", "merged_seam.ply")
    write_ply(out, out_xyz, out_rgb)

    print(f"yaw applied = {np.degrees(theta):+.1f} deg | translation = {np.round(t,2)}")
    print(f"A exit @ {np.round(exit_c,2)}  fwd {np.round(exit_f,2)}")
    print(f"B entrance (xformed) @ {np.round(R@ent_c+t,2)}  fwd {np.round(R@ent_f,2)}")
    print(f"saved -> {out}  (A={len(xyzA):,} blue + B={len(xyzB):,} orange)")
    np.save(out.replace(".ply", "_T_BtoA.npy"), T)
    print(f"transform saved -> {out.replace('.ply','_T_BtoA.npy')}")


if __name__ == "__main__":
    main()
