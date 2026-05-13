"""
measure.py — measurement math + persistence (no GUI dependencies).

Two measurement modes:
  - free  : straight Euclidean distance between two picked points.
  - plane : fit a local plane around the two pick points, project both
            onto that plane, then measure the in-plane distance. Treats
            the common failure of one pick landing on the wall and the
            other on the ceiling/floor.

Measurements are persisted as a JSON file next to the source PLY.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, asdict, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import open3d as o3d


# ── Snap-to-plane ────────────────────────────────────────────────────────────

def fit_local_plane(
    pcd: o3d.geometry.PointCloud,
    center: np.ndarray,
    radius: float = 0.35,
    distance_threshold: float = 0.02,
    ransac_n: int = 3,
    num_iterations: int = 200,
) -> Optional[tuple[np.ndarray, float, int]]:
    """
    Fit a plane to the subset of `pcd` within `radius` metres of `center`.

    Returns (normal, offset, n_inliers) or None if not enough points.
    Plane equation: normal · x + offset = 0, with ||normal|| = 1.
    """
    pts = np.asarray(pcd.points)
    if pts.shape[0] == 0:
        return None

    # KD-tree radius search
    tree = o3d.geometry.KDTreeFlann(pcd)
    k, idx, _ = tree.search_radius_vector_3d(center, radius)
    if k < 30:
        # Too few neighbours; widen once.
        k, idx, _ = tree.search_radius_vector_3d(center, radius * 2.0)
        if k < 30:
            return None

    local = pcd.select_by_index(list(idx))
    plane_model, inliers = local.segment_plane(
        distance_threshold=distance_threshold,
        ransac_n=ransac_n,
        num_iterations=num_iterations,
    )
    a, b, c, d = plane_model
    normal = np.array([a, b, c], dtype=float)
    norm = np.linalg.norm(normal)
    if norm < 1e-9:
        return None
    normal = normal / norm
    offset = float(d) / norm
    return normal, offset, len(inliers)


def project_point_to_plane(
    p: np.ndarray, normal: np.ndarray, offset: float
) -> np.ndarray:
    """Project point p onto plane (normal · x + offset = 0)."""
    signed_dist = float(np.dot(normal, p) + offset)
    return p - signed_dist * normal


def plane_measure(
    pcd: o3d.geometry.PointCloud,
    p_a: np.ndarray,
    p_b: np.ndarray,
    radius: float = 0.35,
) -> dict:
    """
    Fit a plane around the midpoint of (p_a, p_b), project both, return
    a dict with: distance, projected points, plane params, residuals.

    On failure, falls back to free distance and signals via 'fallback'.
    """
    midpoint = (p_a + p_b) / 2.0
    fit = fit_local_plane(pcd, midpoint, radius=radius)
    if fit is None:
        return {
            "distance": float(np.linalg.norm(p_a - p_b)),
            "p_a_proj": p_a.tolist(),
            "p_b_proj": p_b.tolist(),
            "plane_normal": None,
            "plane_offset": None,
            "residual_a": 0.0,
            "residual_b": 0.0,
            "fallback": "plane_fit_failed",
        }

    normal, offset, n_inliers = fit
    p_a_proj = project_point_to_plane(p_a, normal, offset)
    p_b_proj = project_point_to_plane(p_b, normal, offset)
    return {
        "distance": float(np.linalg.norm(p_a_proj - p_b_proj)),
        "p_a_proj": p_a_proj.tolist(),
        "p_b_proj": p_b_proj.tolist(),
        "plane_normal": normal.tolist(),
        "plane_offset": offset,
        "residual_a": float(abs(np.dot(normal, p_a) + offset)),
        "residual_b": float(abs(np.dot(normal, p_b) + offset)),
        "n_inliers": int(n_inliers),
        "fallback": None,
    }


# ── Measurement record + JSON persistence ────────────────────────────────────

@dataclass
class Measurement:
    id: int
    mode: str                        # "free" | "plane"
    point_a: list                    # [x, y, z]
    point_b: list                    # [x, y, z]
    distance: float                  # metres
    timestamp: str
    label: str = ""
    # plane-mode extras
    plane_normal: Optional[list] = None
    plane_offset: Optional[float] = None
    point_a_proj: Optional[list] = None
    point_b_proj: Optional[list] = None
    residual_a: Optional[float] = None
    residual_b: Optional[float] = None
    fallback: Optional[str] = None


@dataclass
class MeasurementSet:
    ply_path: str
    measurements: list = field(default_factory=list)

    def add(self, m: Measurement):
        self.measurements.append(m)

    def remove(self, mid: int):
        self.measurements = [m for m in self.measurements if m.id != mid]

    def next_id(self) -> int:
        return (max((m.id for m in self.measurements), default=-1)) + 1

    def to_dict(self) -> dict:
        return {
            "ply_path": self.ply_path,
            "saved_at": datetime.now().isoformat(timespec="seconds"),
            "n_measurements": len(self.measurements),
            "measurements": [asdict(m) for m in self.measurements],
        }

    def save(self, json_path: Path):
        json_path.write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, json_path: Path, ply_path: str) -> "MeasurementSet":
        if not json_path.exists():
            return cls(ply_path=ply_path)
        data = json.loads(json_path.read_text())
        s = cls(ply_path=data.get("ply_path", ply_path))
        for md in data.get("measurements", []):
            s.measurements.append(Measurement(**md))
        return s
