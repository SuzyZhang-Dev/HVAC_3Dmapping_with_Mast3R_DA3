#!/usr/bin/env python3
"""
evaluate_quality.py
-------------------
Quality checks for the MASt3R → DA3 pipeline.

Two checks:
  1. Pose alignment  — are consecutive camera poses physically plausible?
  2. Depth scale     — does DA3 relative depth correlate with MASt3R sparse points?

Results are written back to config.txt automatically.

Usage:
    python script/evaluate_quality.py --exp_dir data/experiments/exp_001
"""

import argparse
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, cfg_str, update_config, print_config)


# ── Thresholds ───────────────────────────────────────────────────────────────
MAX_STEP_M       = 0.5
MAX_ROT_DEG      = 45.0
MIN_PEARSON_R    = 0.7
MIN_SPARSE_PTS   = 10
DEPTH_PERCENTILE = (2, 98)


# ── Geometry helpers ─────────────────────────────────────────────────────────

def rotation_angle_deg(R):
    cos_val = np.clip((np.trace(R) - 1.0) / 2.0, -1.0, 1.0)
    return np.degrees(np.arccos(cos_val))


def project_sparse_to_depth(pts3d_world, pose_c2w, focal, cx, cy, H, W):
    pose_w2c = np.linalg.inv(pose_c2w)
    ones     = np.ones((pts3d_world.shape[0], 1))
    pts_cam  = (pose_w2c @ np.hstack([pts3d_world, ones]).T)[:3].T
    valid_z  = pts_cam[:, 2] > 0
    pts_cam  = pts_cam[valid_z]
    u = pts_cam[:, 0] / pts_cam[:, 2] * focal + cx
    v = pts_cam[:, 1] / pts_cam[:, 2] * focal + cy
    in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return np.stack([u[in_bounds], v[in_bounds]], axis=1), pts_cam[in_bounds, 2]


def scale_shift_align(depth_rel, z_sparse, u, v):
    H, W = depth_rel.shape
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)

    # 1. give any pixel an unique index
    pixel_idx = vi * W + ui

    # 2. sort the sparse points from nearest to furthest
    sort_mask = np.argsort(z_sparse)
    pixel_idx_sorted = pixel_idx[sort_mask]
    z_sparse_sorted = z_sparse[sort_mask]

    # 3. only keep the nearest point
    _, unique_first_idx = np.unique(pixel_idx_sorted, return_index=True)

    ui_clean = ui[sort_mask][unique_first_idx]
    vi_clean = vi[sort_mask][unique_first_idx]
    z_sparse_clean = z_sparse_sorted[unique_first_idx]

    d_vals = depth_rel[vi_clean, ui_clean].astype(float)
    lo, hi = np.percentile(d_vals, DEPTH_PERCENTILE)
    ok = (d_vals >= lo) & (d_vals <= hi) & (z_sparse_clean > 0)

    if ok.sum() < 4:
        return None, None, None, None

    d_ok, z_ok = d_vals[ok], z_sparse_clean[ok]

    A = np.stack([d_ok, np.ones_like(d_ok)], axis=1)
    s, t = np.linalg.lstsq(A, z_ok, rcond=None)[0]  # [cite: 13]
    z_pred = s * d_ok + t
    r = np.corrcoef(z_ok, z_pred)[0, 1]  # [cite: 13]

    return s, t, r, (d_ok, z_ok, z_pred)


# ── Checks ───────────────────────────────────────────────────────────────────

def check_poses(poses):
    results = []
    for i in range(len(poses) - 1):
        t_i, t_j   = poses[i][:3, 3], poses[i+1][:3, 3]
        step_m     = float(np.linalg.norm(t_j - t_i))
        R_rel      = poses[i+1][:3, :3].T @ poses[i][:3, :3]
        rot_deg    = rotation_angle_deg(R_rel)
        if step_m > MAX_STEP_M:
            status = "FAIL (large step)"
        elif rot_deg > MAX_ROT_DEG:
            status = "FAIL (large rotation)"
        elif step_m < 1e-6:
            status = "WARN (no motion)"
        else:
            status = "PASS"
        results.append(dict(frame_i=i, frame_j=i+1,
                            step_m=step_m, rot_deg=rot_deg, status=status))
    return results


def check_depth_scale(poses, focals, pp, frame_dirs, depth_source, sparse_pts):
    results = []
    depth_filename = {
        "da3"    : "depth_da3.npy",
        "stereo" : "depth_stereo.npy",
        "fused"  : "depth_fused.npy",
    }.get(depth_source, "depth_da3.npy")

    for i, bundle_dir in enumerate(frame_dirs):
        depth_path = bundle_dir / depth_filename
        if not depth_path.exists():
            results.append(dict(frame=i, n_pts=0, s=None, t=None,
                                pearson_r=None,
                                status=f"WARN ({depth_filename} missing)"))
            continue

        depth  = np.load(str(depth_path))
        H, W   = depth.shape
        fx     = float(focals[i])
        cx, cy = float(pp[i, 0]), float(pp[i, 1])

        uv, z_sparse = project_sparse_to_depth(
            sparse_pts, poses[i], fx, cx, cy, H, W)
        n = len(z_sparse)

        if n < MIN_SPARSE_PTS:
            results.append(dict(frame=i, n_pts=n, s=None, t=None,
                                pearson_r=None,
                                status=f"WARN (only {n} sparse pts)"))
            continue

        s, t, r, fit_data = scale_shift_align(depth, z_sparse,
                                               uv[:, 0], uv[:, 1])
        if r is None:
            results.append(dict(frame=i, n_pts=n, s=None, t=None,
                                pearson_r=None, status="WARN (fit failed)"))
            continue

        status = f"PASS (r={r:.3f})" if r >= MIN_PEARSON_R else f"FAIL (r={r:.3f})"
        results.append(dict(frame=i, n_pts=n, s=s, t=t,
                            pearson_r=r, fit_data=fit_data, status=status))
    return results


# ── Plots ─────────────────────────────────────────────────────────────────────

def plot_trajectory(poses, pose_results, out_path):
    positions = poses[:, :3, 3]
    fig = plt.figure(figsize=(10, 4))

    ax = fig.add_subplot(121, projection='3d')
    ax.plot(positions[:, 0], positions[:, 1], positions[:, 2],
            'b-o', markersize=4, linewidth=1)
    ax.scatter(*positions[0],  color='green', s=80, label='start', zorder=5)
    ax.scatter(*positions[-1], color='red',   s=80, label='end',   zorder=5)
    for r in pose_results:
        if "FAIL" in r['status']:
            seg = positions[[r['frame_i'], r['frame_j']]]
            ax.plot(seg[:, 0], seg[:, 1], seg[:, 2], 'r-', linewidth=3)
    ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
    ax.legend(fontsize=7)
    ax.set_title('Camera trajectory\n(red = pose jump)')

    ax2 = fig.add_subplot(122)
    steps  = [r['step_m'] for r in pose_results]
    colors = ['red' if 'FAIL' in r['status'] else
              'orange' if 'WARN' in r['status'] else 'steelblue'
              for r in pose_results]
    ax2.bar(range(len(steps)), steps, color=colors)
    ax2.axhline(MAX_STEP_M, color='red', linestyle='--', label=f'max={MAX_STEP_M}m')
    ax2.set_xlabel('Frame pair'); ax2.set_ylabel('Translation (m)')
    ax2.set_title('Step size between frames')
    ax2.legend(fontsize=7)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved → {out_path}")


def plot_depth_scale(depth_results, out_path):
    valid = [r for r in depth_results if r.get('fit_data') is not None]
    if not valid:
        print("  [skip] No valid depth scale fits to plot.")
        return
    cols = min(4, len(valid))
    rows = (len(valid) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 3, rows * 3))
    axes = np.array(axes).reshape(-1)
    for ax, r in zip(axes, valid):
        d_ok, z_ok, z_pred = r['fit_data']
        ax.scatter(d_ok, z_ok,   s=5, alpha=0.4, color='steelblue')
        ax.plot(d_ok, z_pred, 'r-', linewidth=1)
        color = 'green' if 'PASS' in r['status'] else 'red'
        ax.set_title(f"frame_{r['frame']:06d}\n{r['status']}", fontsize=7, color=color)
        ax.set_xlabel('DA3 depth (rel)', fontsize=6)
        ax.set_ylabel('MASt3R depth (m)', fontsize=6)
        ax.tick_params(labelsize=6)
    for ax in axes[len(valid):]:
        ax.set_visible(False)
    plt.suptitle('Depth scale alignment', fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()
    print(f"  Saved → {out_path}")


# ── Report ────────────────────────────────────────────────────────────────────

def write_report(pose_results, depth_results, out_path, poses, focals):
    lines = []
    lines.append("=" * 60)
    lines.append("  PIPELINE QUALITY REPORT")
    lines.append("=" * 60)

    lines.append("\n── CHECK 1: Pose Continuity ──")
    n_fail = sum(1 for r in pose_results if "FAIL" in r['status'])
    n_warn = sum(1 for r in pose_results if "WARN" in r['status'])
    lines.append(f"  Pairs : {len(pose_results)}  |  PASS: {len(pose_results)-n_fail-n_warn}  |  WARN: {n_warn}  |  FAIL: {n_fail}")
    for r in pose_results:
        lines.append(f"  [{r['status']:28s}]  "
                     f"frame_{r['frame_i']:06d}→{r['frame_j']:06d}  "
                     f"step={r['step_m']:.4f}m  rot={r['rot_deg']:.1f}°")

    lines.append("\n── CHECK 2: Depth Scale Alignment ──")
    n_fail_d = sum(1 for r in depth_results if "FAIL" in r['status'])
    n_warn_d = sum(1 for r in depth_results if "WARN" in r['status'])
    lines.append(f"  Frames: {len(depth_results)}  |  PASS: {len(depth_results)-n_fail_d-n_warn_d}  |  WARN: {n_warn_d}  |  FAIL: {n_fail_d}")
    for r in depth_results:
        r_str = f"r={r['pearson_r']:.3f}" if r['pearson_r'] is not None else "r=N/A"
        lines.append(f"  [{r['status']:28s}]  frame_{r['frame']:06d}  pts={r['n_pts']:4d}  {r_str}")

    lines.append("\n── OVERALL VERDICT ──")
    if n_fail == 0 and n_fail_d == 0:
        verdict = "GOOD"
        symbol  = "✅  PIPELINE LOOKS GOOD — proceed to back-projection"
    elif n_fail + n_fail_d <= 2:
        verdict = "WARN"
        symbol  = "⚠️   A FEW ISSUES — check flagged frames"
    else:
        verdict = "FAIL"
        symbol  = "❌  SIGNIFICANT ISSUES — review poses and re-run MASt3R"
    lines.append(f"  {symbol}")

    lines.append("\n── Camera Intrinsics ──")
    f_flat = focals.flatten()
    lines.append(f"  focal range: {f_flat.min():.1f} – {f_flat.max():.1f} px  |  std: {f_flat.std():.2f} px")
    if f_flat.std() > f_flat.mean() * 0.05:
        lines.append("  ⚠️  focal std > 5% — consider mast3r_shared_intrinsics=true")

    lines.append("\n" + "=" * 60)
    report_text = "\n".join(lines)
    print(report_text)

    with open(out_path, "w") as f:
        f.write(report_text)
    print(f"\n  Report → {out_path}")

    return verdict, n_fail, n_fail_d


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "eval")
    print_config(cfg)

    depth_source = cfg_str(cfg, "depth_source")
    eval_dir     = paths["eval_dir"]
    eval_dir.mkdir(exist_ok=True)

    # ── Load MASt3R outputs ──────────────────────────────────────────────────
    print("[1/4] Loading MASt3R outputs...")
    for f in ["poses.npy", "focals.npy", "principal_points.npy"]:
        if not (paths["mast3r_dir"] / f).exists():
            print(f"[ERROR] Missing {f} — run extract_poses_mast3r.py first.")
            sys.exit(1)

    poses  = np.load(str(paths["poses_npy"]))
    focals = np.load(str(paths["focals_npy"])).flatten()
    pp     = np.load(str(paths["pp_npy"]))
    print(f"   {poses.shape[0]} frames")

    # ── Load sparse point cloud ──────────────────────────────────────────────
    print("[2/4] Loading sparse point cloud...")
    sparse_pts = None
    if paths["sparse_ply"].exists():
        import struct, re
        with open(str(paths["sparse_ply"]), 'rb') as f:
            raw = f.read()
        header_end = raw.find(b'end_header\n') + len(b'end_header\n')
        header     = raw[:header_end].decode('ascii', errors='ignore')
        num_verts  = int(re.search(r'element vertex (\d+)', header).group(1))
        if 'format ascii' in header:
            lines      = raw[header_end:].decode('ascii').strip().split('\n')
            sparse_pts = np.array([[float(x) for x in l.split()[:3]]
                                   for l in lines[:num_verts]])
        else:
            props   = re.findall(r'property (\S+) (\S+)', header)
            fmt_map = {'float':'f','uchar':'B','double':'d','int':'i','uint':'I','short':'h'}
            fmt     = '<' + ''.join(fmt_map.get(p[0], 'f') for p in props)
            sz      = struct.calcsize(fmt)
            pts_raw = [struct.unpack_from(fmt, raw, header_end + i * sz)
                       for i in range(num_verts)]
            sparse_pts = np.array(pts_raw)[:, :3].astype(float)
        print(f"   {len(sparse_pts):,} sparse points")
    else:
        print("   sparse_pointcloud.ply not found — depth scale check skipped")

    # ── Collect frame bundles ────────────────────────────────────────────────
    frame_dirs = list_frame_dirs(args.exp_dir)
    print(f"   {len(frame_dirs)} frame bundles found")

    N = min(poses.shape[0], len(frame_dirs))
    poses  = poses[:N]
    focals = focals[:N]
    pp     = pp[:N]
    frame_dirs = frame_dirs[:N]

    # ── Check 1: Pose continuity ─────────────────────────────────────────────
    print("\n[3/4] Checking pose continuity...")
    pose_results = check_poses(poses)

    # ── Check 2: Depth scale ─────────────────────────────────────────────────
    depth_results = []
    if sparse_pts is not None:
        print("[3/4] Checking depth scale alignment...")
        depth_results = check_depth_scale(
            poses, focals, pp, frame_dirs, depth_source, sparse_pts)

    # ── Plots & report ───────────────────────────────────────────────────────
    print("\n[4/4] Generating plots and report...")
    plot_trajectory(poses, pose_results,
                    str(eval_dir / "pose_trajectory.png"))
    if depth_results:
        plot_depth_scale(depth_results,
                         str(eval_dir / "depth_scale_fit.png"))

    verdict, n_fail, n_fail_d = write_report(
        pose_results, depth_results,
        str(eval_dir / "quality_report.txt"),
        poses, focals)

    # ── Write results back to config.txt ────────────────────────────────────
    pose_summary  = "FAIL" if n_fail > 0 else "PASS"
    depth_summary = "FAIL" if n_fail_d > 0 else ("PASS" if depth_results else "skipped")
    update_config(args.exp_dir, {
        "pose_check_result"  : pose_summary,
        "depth_scale_result" : depth_summary,
        "overall_verdict"    : verdict,
    })
    print(f"\n  config.txt updated with results ✅")
    print(f"\nDone. Results in {eval_dir}/")


if __name__ == "__main__":
    main()