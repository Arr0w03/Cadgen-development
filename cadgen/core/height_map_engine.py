"""
height_map_engine.py
====================================================================
Ground-truth 2.5D Height Map & Multi-Level Operational Layer Clustering.

Transforms raw STL mesh geometry into structured vertical layers:
  1. Principal Axis & Mode Analysis (2.5D_DETAIL vs HYBRID vs FULL_3D).
  2. 2D Height Map Construction (top_z, bottom_z, thickness).
  3. Operational Height Level Clustering (underside, base plateau,
     recess floors, raised ornaments, boss plateaus).
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Tuple
import numpy as np
import trimesh


def analyze_principal_axis(mesh: trimesh.Trimesh) -> Dict[str, Any]:
    """Detect dominant normal axis and 2.5D classification mode."""
    normals = mesh.face_normals
    areas = mesh.area_faces
    total_area = float(np.sum(areas)) if len(areas) > 0 else 1.0

    axis_areas = []
    for ax in range(3):
        pos_mask = normals[:, ax] > 0.85
        neg_mask = normals[:, ax] < -0.85
        pos_area = float(np.sum(areas[pos_mask]))
        neg_area = float(np.sum(areas[neg_mask]))
        axis_areas.append((pos_area + neg_area, pos_area, neg_area))

    best_ax = int(np.argmax([a[0] for a in axis_areas]))
    aligned_area = axis_areas[best_ax][0]
    flat_face_ratio = aligned_area / max(total_area, 1e-6)

    # Check parallel planar fraction
    parallel_ratio = (min(axis_areas[best_ax][1], axis_areas[best_ax][2]) * 2.0) / max(aligned_area, 1e-6)

    if flat_face_ratio >= 0.55 and parallel_ratio >= 0.60:
        mode = "2.5D_DETAIL"
    elif flat_face_ratio >= 0.35:
        mode = "HYBRID"
    else:
        mode = "FULL_3D"

    ax_name = "XYZ"[best_ax]
    return {
        "axis_idx": best_ax,
        "axis_name": ax_name,
        "mode": mode,
        "flat_face_ratio": round(flat_face_ratio, 3),
        "parallel_ratio": round(parallel_ratio, 3),
        "aligned_area": round(aligned_area, 2),
        "total_area": round(total_area, 2),
    }


def cluster_height_levels(
    mesh: trimesh.Trimesh,
    axis_idx: int = 2,
    tolerance: float | None = None,
    min_cluster_area: float = 1.0,
) -> List[Dict[str, Any]]:
    """Cluster planar face heights into distinct discrete operational levels."""
    fn = mesh.face_normals
    fa = mesh.area_faces
    fc = mesh.triangles_center

    bounds = mesh.bounds
    z_min = float(bounds[0][axis_idx])
    z_max = float(bounds[1][axis_idx])
    thickness_total = max(z_max - z_min, 1e-3)

    if tolerance is None:
        tolerance = max(0.015 * thickness_total, 0.15)  # 1.5% of part thickness or 0.15mm

    def _cluster_1d(centers: np.ndarray, areas: np.ndarray, tol: float) -> List[Tuple[float, float]]:
        if len(centers) == 0:
            return []
        order = np.argsort(centers)
        sorted_z = centers[order]
        sorted_a = areas[order]
        c_list = []
        curr_z = [sorted_z[0]]
        curr_a = [sorted_a[0]]
        for z, a in zip(sorted_z[1:], sorted_a[1:]):
            if abs(z - curr_z[-1]) <= tol:
                curr_z.append(z)
                curr_a.append(a)
            else:
                c_list.append((float(np.average(curr_z, weights=curr_a)), float(sum(curr_a))))
                curr_z = [z]
                curr_a = [a]
        if curr_z:
            c_list.append((float(np.average(curr_z, weights=curr_a)), float(sum(curr_a))))
        return c_list

    # Cluster all planar faces aligned with axis (both + and - normal)
    all_mask = np.abs(fn[:, axis_idx]) > 0.85
    all_clusters = _cluster_1d(fc[all_mask, axis_idx], fa[all_mask], tolerance)
    all_clusters = [c for c in all_clusters if c[1] >= min_cluster_area]

    if not all_clusters:
        return [
            {"z": round(z_min, 3), "type": "base_bottom", "area": 0.0, "relative_h": 0.0},
            {"z": round(z_max, 3), "type": "base_top", "area": 0.0, "relative_h": thickness_total},
        ]

    # Find dominant plateau by planar area
    dom_cluster = max(all_clusters, key=lambda c: c[1])
    dom_z = dom_cluster[0]

    levels = []
    for c_z, c_a in all_clusters:
        rel_h = c_z - z_min
        if abs(c_z - z_min) <= tolerance:
            ltype = "base_bottom"
        elif abs(c_z - z_max) <= tolerance:
            ltype = "boss" if (z_max - dom_z) > 0.3 * thickness_total else "base_top"
        elif abs(c_z - dom_z) <= tolerance:
            ltype = "base_top" if dom_z > (z_min + 0.3 * thickness_total) else "base_bottom"
        elif c_z < dom_z:
            ltype = "recess"
        else:
            ltype = "raised"
        levels.append({
            "z": round(c_z, 3),
            "type": ltype,
            "area": round(c_a, 2),
            "relative_h": round(rel_h, 3),
        })

    levels.sort(key=lambda lv: lv["z"])
    return levels

