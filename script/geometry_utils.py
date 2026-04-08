#!/usr/bin/env python3
"""
geometry_utils.py
-----------------
Shared geometry helpers used by both back_projection.py and evaluate_quality.py.

Functions:
  project_sparse_to_depth  — project world-space sparse points into a camera frame
  scale_shift_align        — least-squares scale+shift alignment between two depth sources
"""

import numpy as np

DEPTH_PERCENTILE = (2, 98)


def project_sparse_to_depth(pts3d_world, pose_c2w, focal, cx, cy, H, W,
                            fy=None):
    """Project world-space 3D points into a camera frame.

        Parameters:
            focal — fx (horizontal focal length in pixels)
            fy    — fy (vertical focal length); defaults to focal if None (fx=fy)

        Returns:
            uv       — (M, 2) pixel coordinates of visible points
            z_sparse — (M,)   depth in camera space
        """
    if fy is None:
        fy = focal
    pose_w2c = np.linalg.inv(pose_c2w)
    ones     = np.ones((pts3d_world.shape[0], 1))
    pts_cam  = (pose_w2c @ np.hstack([pts3d_world, ones]).T)[:3].T
    valid_z  = pts_cam[:, 2] > 0
    pts_cam  = pts_cam[valid_z]
    u = pts_cam[:, 0] / pts_cam[:, 2] * focal + cx
    v = pts_cam[:, 1] / pts_cam[:, 2] * fy + cy  # fy defaults to focal (fx=fy) if not provided
    in_bounds = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    return np.stack([u[in_bounds], v[in_bounds]], axis=1), pts_cam[in_bounds, 2]


def scale_shift_align(depth_map, z_sparse, u, v):
    """Least-squares fit: z_sparse = s * depth_map[v, u] + t.

    Returns:
        s, t      — scale and shift parameters (None if fit fails)
        r         — Pearson correlation coefficient (None if fit fails)
        fit_data  — (d_ok, z_ok, z_pred) tuple for plotting (None if fit fails)
    """
    H, W = depth_map.shape
    ui = np.clip(np.round(u).astype(int), 0, W - 1)
    vi = np.clip(np.round(v).astype(int), 0, H - 1)

    # 1. give each pixel a unique index
    pixel_idx = vi * W + ui

    # 2. sort sparse points from nearest to furthest
    sort_mask = np.argsort(z_sparse)
    pixel_idx_sorted = pixel_idx[sort_mask]
    z_sparse_sorted = z_sparse[sort_mask]

    # 3. only keep the nearest point per pixel
    _, unique_first_idx = np.unique(pixel_idx_sorted, return_index=True)

    ui_clean = ui[sort_mask][unique_first_idx]
    vi_clean = vi[sort_mask][unique_first_idx]
    z_sparse_clean = z_sparse_sorted[unique_first_idx]

    d_vals = depth_map[vi_clean, ui_clean].astype(float)
    lo, hi = np.percentile(d_vals, DEPTH_PERCENTILE)
    ok = (d_vals >= lo) & (d_vals <= hi) & (z_sparse_clean > 0)

    if ok.sum() < 4:
        return None, None, None, None

    d_ok, z_ok = d_vals[ok], z_sparse_clean[ok]

    A = np.stack([d_ok, np.ones_like(d_ok)], axis=1)
    s, t = np.linalg.lstsq(A, z_ok, rcond=None)[0]
    z_pred = s * d_ok + t
    r = np.corrcoef(z_ok, z_pred)[0, 1]

    return s, t, r, (d_ok, z_ok, z_pred)
