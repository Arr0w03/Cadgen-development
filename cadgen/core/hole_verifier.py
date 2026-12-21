"""
hole_verifier.py
====================================================================
Rigorous Ray-Probed Hole Verification Engine.

Never infer a HoleFeature solely from a circular 2D outline. A circle can be:
  - A true through-hole (void passing completely through the solid)
  - A blind pocket / recess (void terminating at an interior floor)
  - A counterbore / stepped hole
  - An annular bore / cylindrical wall
  - The outer boundary of an upright cylindrical boss

Probes depth along surface normals using ray-intersection tests and
computes a 5-factor composite confidence score:
  0.25 * circle_fit + 0.25 * cylindrical_wall + 0.25 * depth_consistency
  + 0.15 * ray_validation + 0.10 * symmetry
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal
import numpy as np
import trimesh


@dataclass
class HoleClassification:
    category: Literal["through_hole", "pocket", "counterbore", "boss_boundary", "rejected"]
    confidence: float
    cx: float
    cy: float
    radius: float
    z_top: float
    z_bottom: float
    floor_z: float | None = None
    cbore_radius: float | None = None
    cbore_depth: float | None = None
    reason: str = ""


def verify_hole_candidate(
    mesh: trimesh.Trimesh,
    cx: float,
    cy: float,
    r: float,
    z_top: float,
    z_bottom: float | None = None,
    circle_fit_score: float = 1.0,
    axis_idx: int = 2
) -> HoleClassification:
    """Classify a suspected circular boundary via ray probing and cylindrical wall evidence."""
    if z_bottom is None:
        z_bottom = float(mesh.bounds[0][axis_idx])

    depth_total = max(z_top - z_bottom, 1e-3)
    if r <= 0.1 or depth_total <= 0.05:
        return HoleClassification(
            category="rejected", confidence=0.0,
            cx=cx, cy=cy, radius=r, z_top=z_top, z_bottom=z_bottom,
            reason="Degenerate radius or depth"
        )

    # 1. Ray Probing: Shoot vertical rays downwards from z_top + margin
    z_probe_start = z_top + 0.05 * depth_total
    ray_dir = np.array([0.0, 0.0, -1.0])

    # Sample points: center + 4 inner radial probes at 0.5 * r
    probe_xy = [
        (cx, cy),
        (cx + 0.5 * r, cy),
        (cx - 0.5 * r, cy),
        (cx, cy + 0.5 * r),
        (cx, cy - 0.5 * r),
    ]

    ray_origins = np.array([[px, py, z_probe_start] for px, py in probe_xy])
    ray_dirs = np.tile(ray_dir, (len(probe_xy), 1))

    try:
        locations, index_ray, index_tri = mesh.ray.intersects_location(
            ray_origins=ray_origins,
            ray_directions=ray_dirs
        )
    except Exception:
        locations, index_ray = np.array([]), np.array([])

    # Group intersection Z-depths per probe ray
    hits_per_ray: dict[int, list[float]] = {i: [] for i in range(len(probe_xy))}
    if len(locations) > 0:
        for loc, r_idx in zip(locations, index_ray):
            hits_per_ray[r_idx].append(float(loc[2]))

    for r_idx in hits_per_ray:
        hits_per_ray[r_idx].sort(reverse=True)

    # 2. Analyze Ray Penetration
    center_hits = hits_per_ray.get(0, [])
    has_center_hit = len(center_hits) > 0
    center_first_z = center_hits[0] if has_center_hit else None

    # Check if first hit is right at the top (meaning solid material, not a void)
    if center_first_z is not None and abs(center_first_z - z_top) < 0.05 * depth_total:
        # Material exists at top surface: this is a solid boss or plateau, not a hole!
        return HoleClassification(
            category="boss_boundary",
            confidence=0.85,
            cx=cx, cy=cy, radius=r, z_top=z_top, z_bottom=z_bottom,
            reason="Solid material detected at top face: candidate is an outer boss boundary"
        )

    # 3. Check for Through-Hole vs Blind Pocket Floor
    floor_z = None
    is_through = False

    if not has_center_hit:
        # Center ray passes all the way through without hitting mesh face
        is_through = True
        ray_score = 1.0
    else:
        # Ray hits an interior floor: check depth
        first_hit_z = center_hits[0]
        if abs(first_hit_z - z_bottom) <= 0.05 * depth_total + 0.1:
            # Hit is at bottom face of part -> Through hole
            is_through = True
            ray_score = 0.95
        elif first_hit_z < z_top - 0.1:
            # Hit is between top and bottom -> Pocket floor
            floor_z = first_hit_z
            ray_score = 0.90
        else:
            ray_score = 0.30

    # 4. Check Cylindrical Wall Normals
    # Find mesh faces within cylinder boundary
    try:
        v_xy = mesh.vertices[:, :2] - np.array([cx, cy])
        v_r = np.hypot(v_xy[:, 0], v_xy[:, 1])
        near_wall_v = np.abs(v_r - r) < max(0.15 * r, 0.4)
        wall_faces_mask = near_wall_v[mesh.faces].sum(axis=1) >= 2
        wall_normals = mesh.face_normals[wall_faces_mask]

        if len(wall_normals) >= 4:
            # A hole wall has normals pointing inward toward the center (xy dot normal < 0)
            f_centers = mesh.triangles_center[wall_faces_mask]
            dx = f_centers[:, 0] - cx
            dy = f_centers[:, 1] - cy
            dist = np.hypot(dx, dy)
            dx_norm = np.divide(dx, dist, out=np.zeros_like(dx), where=dist > 1e-6)
            dy_norm = np.divide(dy, dist, out=np.zeros_like(dy), where=dist > 1e-6)

            radial_dot = wall_normals[:, 0] * dx_norm + wall_normals[:, 1] * dy_norm
            inward_ratio = float((radial_dot < -0.1).sum() / max(len(radial_dot), 1))
            cyl_score = min(1.0, inward_ratio * 1.2)
        else:
            cyl_score = 0.5
    except Exception:
        cyl_score = 0.5

    # 5. Multi-factor Confidence
    circle_fit = min(1.0, max(0.0, float(circle_fit_score)))
    depth_consistency = 0.95 if is_through or (floor_z is not None) else 0.4
    symmetry = 0.95 if abs(cx) < 0.1 and abs(cy) < 0.1 else 0.85

    hole_confidence = (
        0.25 * circle_fit +
        0.25 * cyl_score +
        0.25 * depth_consistency +
        0.15 * ray_score +
        0.10 * symmetry
    )

    # 6. Final Category Determination
    if hole_confidence < 0.65:
        return HoleClassification(
            category="rejected",
            confidence=round(hole_confidence, 4),
            cx=cx, cy=cy, radius=r, z_top=z_top, z_bottom=z_bottom,
            reason=f"Insufficient composite confidence ({hole_confidence:.3f} < 0.65)"
        )

    if is_through:
        return HoleClassification(
            category="through_hole",
            confidence=round(hole_confidence, 4),
            cx=cx, cy=cy, radius=r, z_top=z_top, z_bottom=z_bottom,
            reason=f"Verified through hole (ray passed clear to bottom, conf={hole_confidence:.3f})"
        )

    return HoleClassification(
        category="pocket",
        confidence=round(hole_confidence, 4),
        cx=cx, cy=cy, radius=r, z_top=z_top, z_bottom=floor_z or z_bottom,
        floor_z=floor_z,
        reason=f"Verified blind pocket / recess at floor Z={floor_z:.2f} mm"
    )
