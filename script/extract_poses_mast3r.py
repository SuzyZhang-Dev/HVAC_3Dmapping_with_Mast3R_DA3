#!/usr/bin/env python3
"""
extract_poses_mast3r.py
-----------------------
Run MASt3R sparse global alignment, extract camera poses and intrinsics.
Reads frame images from FrameBundle structure: frames/frame_000000/rgb.jpg

Usage:
    conda activate mast3r
    python script/extract_poses_mast3r.py --exp_dir data/experiments/exp_001
"""

import argparse
import os
import sys
import numpy as np
import torch
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from exp_config import (load_config, get_paths, validate_config,
                        list_frame_dirs, cfg_int, cfg_float, cfg_bool,
                        cfg_str, print_config, update_config)

MAST3R_ROOT = os.environ.get(
    "MAST3R_ROOT",
    str(Path(__file__).resolve().parent.parent.parent / "third_party" / "mast3r")
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp_dir", required=True)
    parser.add_argument("--loop_closure", action="store_true",
                        help="Inject loop-closure pairs between head/tail frames "
                             "(use when capture path returns to start orientation).")
    parser.add_argument("--loop_window", type=int, default=3,
                        help="Number of head and tail frames to cross-pair when "
                             "--loop_closure is set (default: 3).")
    parser.add_argument("--loop_pairs", type=str, default=None,
                        help="Explicit loop-closure pairs, comma-separated 'a-b' "
                             "frame indices (overrides --loop_window).")
    args = parser.parse_args()

    cfg   = load_config(args.exp_dir)
    paths = get_paths(args.exp_dir)
    validate_config(cfg, "mast3r")
    print_config(cfg)

    IMAGE_SIZE        = cfg_int(cfg,   "mast3r_image_size")
    LR1               = cfg_float(cfg, "mast3r_lr1")
    NITER1            = cfg_int(cfg,   "mast3r_niter1")
    LR2               = cfg_float(cfg, "mast3r_lr2")
    NITER2            = cfg_int(cfg,   "mast3r_niter2")
    MIN_CONF_THR      = cfg_float(cfg, "mast3r_min_conf_thr")
    OPTIM_LEVEL       = cfg_str(cfg,   "mast3r_optim_level")
    SCENEGRAPH_TYPE   = cfg_str(cfg,   "mast3r_scenegraph")
    SHARED_INTRINSICS = cfg_bool(cfg,  "mast3r_shared_intrinsics")
    input_source      = cfg_str(cfg,   "input_source")
    image_name        = "rgb.jpg" if input_source == "video" else "mono_left.jpg"

    OUTPUT_DIR = str(paths["mast3r_dir"])
    CACHE_DIR  = os.path.join(OUTPUT_DIR, "cache")
    MODEL_PATH = os.path.join(MAST3R_ROOT, "checkpoints",
                              "MASt3R_ViTLarge_BaseDecoder_512_catmlpdpt_metric.pth")

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    os.makedirs(CACHE_DIR,  exist_ok=True)

    # ── Collect images from FrameBundles ─────────────────────────────────────
    frame_dirs = list_frame_dirs(args.exp_dir)
    if not frame_dirs:
        print(f"[ERROR] No frame bundles found — run extract_frames first.")
        sys.exit(1)

    filelist = []
    for d in frame_dirs:
        img = d / image_name
        if not img.exists():
            print(f"[ERROR] Missing {image_name} in {d}")
            sys.exit(1)
        filelist.append(str(img))

    print(f"Found {len(filelist)} images  (input_source={input_source})")

    if not Path(MODEL_PATH).exists():
        print(f"[ERROR] MASt3R checkpoint not found: {MODEL_PATH}")
        print(f"        Set MAST3R_ROOT env var or edit this script.")
        sys.exit(1)

    # ── MASt3R ───────────────────────────────────────────────────────────────
    sys.path.insert(0, MAST3R_ROOT)
    import mast3r.utils.path_to_dust3r  # noqa
    from mast3r.model import AsymmetricMASt3R
    from mast3r.cloud_opt.sparse_ga import sparse_global_alignment
    from mast3r.image_pairs import make_pairs
    from dust3r.utils.image import load_images
    from dust3r.utils.device import to_numpy

    DEVICE = ("cuda" if torch.cuda.is_available() else
              "mps"  if torch.backends.mps.is_available() else "cpu")
    print(f"Device: {DEVICE}")

    print("Loading MASt3R model...")
    model = AsymmetricMASt3R.from_pretrained(MODEL_PATH).to(DEVICE)
    model.eval()

    imgs  = load_images(filelist, size=IMAGE_SIZE, verbose=True)

    pairs = make_pairs(imgs, scene_graph=SCENEGRAPH_TYPE, prefilter=None, symmetrize=True)

    # ── U-turn loop closure pairs (OAK-D / stereo source only) ───────────────
    if input_source == "oakd":
        import json
        uturn_indices = []
        for i, d in enumerate(frame_dirs):
            imu_file = d / "imu.json"
            if imu_file.exists():
                data = json.loads(imu_file.read_text())
                if data.get("uturn_event"):
                    uturn_indices.append(i)

        if uturn_indices:
            print(f"[uturn] Found {len(uturn_indices)} U-turn frame(s): {uturn_indices}")
            WINDOW = 4
            existing = {(id(a), id(b)) for a, b in pairs}
            extra = []
            for idx in uturn_indices:
                before = range(max(0, idx - WINDOW), idx)
                after = range(idx + 1, min(len(imgs), idx + WINDOW + 1))
                for b in before:
                    for a in after:
                        if (id(imgs[b]), id(imgs[a])) not in existing:
                            extra.append((imgs[b], imgs[a]))
                            extra.append((imgs[a], imgs[b]))
            pairs = pairs + extra
            print(f"[uturn] Added {len(extra)} extra loop-closure pairs")

    # ── Manual loop closure (path returns to start) ──────────────────────────
    if args.loop_closure:
        existing = {(id(a), id(b)) for a, b in pairs}
        loop_extra = []

        if args.loop_pairs:
            requested = []
            for tok in args.loop_pairs.split(","):
                a, b = tok.strip().split("-")
                requested.append((int(a), int(b)))
        else:
            W = max(1, args.loop_window)
            if 2 * W > len(imgs):
                print(f"[loop] WARN loop_window={W} too large for {len(imgs)} "
                      f"frames; clamping.")
                W = len(imgs) // 2
            heads = range(W)
            tails = range(len(imgs) - W, len(imgs))
            requested = [(h, t) for h in heads for t in tails]

        for a, b in requested:
            if not (0 <= a < len(imgs) and 0 <= b < len(imgs)) or a == b:
                print(f"[loop] WARN skipping invalid pair ({a}, {b})")
                continue
            if (id(imgs[a]), id(imgs[b])) not in existing:
                loop_extra.append((imgs[a], imgs[b]))
                loop_extra.append((imgs[b], imgs[a]))
                existing.add((id(imgs[a]), id(imgs[b])))
                existing.add((id(imgs[b]), id(imgs[a])))

        pairs = pairs + loop_extra
        mode = "manual" if args.loop_pairs else f"auto W={args.loop_window}"
        print(f"[loop] Added {len(loop_extra)} loop-closure pairs ({mode})")

    print(f"Total pairs: {len(pairs)}")

    print("Running sparse_global_alignment...")
    t0 = time.time()
    scene = sparse_global_alignment(
        filelist, pairs, CACHE_DIR, model,
        lr1=LR1, niter1=NITER1, lr2=LR2, niter2=NITER2,
        device=DEVICE,
        opt_depth=('depth' in OPTIM_LEVEL),
        shared_intrinsics=SHARED_INTRINSICS,
        matching_conf_thr=cfg_float(cfg, "mast3r_matching_conf_thr")
    )
    pose_time = time.time() - t0
    print(f"sparse_global_alignment done in {pose_time:.1f}s")

    poses_np  = to_numpy(scene.get_im_poses().cpu())
    focals_np = to_numpy(scene.get_focals().cpu())
    pp_np     = to_numpy(scene.get_principal_points().cpu())

    update_config(args.exp_dir, {"mast3r_pose_time_sec": f"{pose_time:.1f}"})
    print(f"Pose time written to config.txt: {pose_time:.1f}s")

    # Save MASt3R internal image resolution (for intrinsics scaling in back_projection)
    mast3r_H, mast3r_W = imgs[0]['true_shape'][0].tolist()
    np.save(os.path.join(OUTPUT_DIR, "mast3r_img_shape.npy"),
            np.array([mast3r_H, mast3r_W], dtype=np.int32))
    print(f"MASt3R internal resolution: {mast3r_W}x{mast3r_H}")

    np.save(os.path.join(OUTPUT_DIR, "poses.npy"),            poses_np)
    np.save(os.path.join(OUTPUT_DIR, "focals.npy"),           focals_np)
    np.save(os.path.join(OUTPUT_DIR, "principal_points.npy"), pp_np)

    with open(os.path.join(OUTPUT_DIR, "poses_readable.txt"), "w") as f:
        for i, (pose, img_path) in enumerate(zip(poses_np, filelist)):
            f.write(f"# Frame {i:06d}: {Path(img_path).parent.name}\n")
            np.savetxt(f, pose, fmt="%.6f")
            f.write("\n")

    # Sanity check
    print("\n── Sanity check ──")
    all_ok = True
    for i, P in enumerate(poses_np):
        det    = np.linalg.det(P[:3, :3])
        status = "OK" if abs(det - 1.0) < 0.01 else "WARN det≠1"
        if status != "OK": all_ok = False
        print(f"  frame_{i:06d}  det(R)={det:.4f} [{status}]  t={P[:3,3].round(3)}")
    if all_ok:
        print("  All rotation matrices valid ✅")

    # Sparse point cloud
    try:
        pts3d, _, confs = to_numpy(scene.get_dense_pts3d(clean_depth=True))
        mask = [c > MIN_CONF_THR for c in confs]
        import trimesh
        pts = np.concatenate([p[m.ravel()] for p, m in zip(pts3d, mask)]).reshape(-1, 3)
        col = np.concatenate([
            (img[m] * 255).astype(np.uint8)
            for img, m in zip(scene.imgs, mask)
        ]).reshape(-1, 3)
        valid = np.isfinite(pts.sum(axis=1))
        trimesh.PointCloud(pts[valid], colors=col[valid]).export(
            os.path.join(OUTPUT_DIR, "sparse_pointcloud.ply"))
        print(f"\nSaved sparse_pointcloud.ply  ({valid.sum():,} points)")
    except Exception as e:
        print(f"\n[optional] Sparse point cloud skipped: {e}")

    print(f"\nNext step:")
    print(f"  conda activate da3")
    print(f"  KMP_DUPLICATE_LIB_OK=TRUE python script/generate_depth_da3.py --exp_dir {args.exp_dir}")


if __name__ == "__main__":
    main()