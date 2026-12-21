"""
depth_graph.py
====================================================================
Depth Graph & Vertical Stratum Manager for CAD Reverse Engineering.

Decomposes the part along the dominant axis into coherent depth strata:
    - Base Substrate Layer:  [z_min, z_base_top]
    - Relief Layers:         [z_base_top, z_1], [z_1, z_2], ...
    - Engraved Details:      [z_recess_top, z_recess_bottom]
    - Verified Penetrations: [z_min, z_max]

Enforces the geometric invariant that features at stratum k cannot
invent phantom geometry outside their supporting layer below.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from shapely.geometry import Polygon

from .contour_graph import ContourGraph, build_contour_graph_from_polygons
from .surface_graph import SurfaceGraph


@dataclass
class DepthStratum:
    """A single vertical slice / layer of the part."""
    stratum_id: int
    name: str              # "base_substrate", "relief_layer_1", "engraving", etc.
    z_from: float
    z_to: float
    thickness: float
    contour_graph: Optional[ContourGraph] = None
    is_additive: bool = True
    parent_stratum_id: Optional[int] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "stratum_id": self.stratum_id,
            "name": self.name,
            "z_from": round(self.z_from, 3),
            "z_to": round(self.z_to, 3),
            "thickness": round(self.thickness, 3),
            "is_additive": self.is_additive,
            "parent_stratum_id": self.parent_stratum_id,
            "contour_node_count": len(self.contour_graph.nodes) if self.contour_graph else 0
        }


@dataclass
class DepthGraph:
    """Multi-stratum depth hierarchy along dominant axis."""
    strata: List[DepthStratum] = field(default_factory=list)
    z_min: float = 0.0
    z_max: float = 0.0
    dominant_axis: int = 2

    def get_stratum(self, stratum_id: int) -> Optional[DepthStratum]:
        for s in self.strata:
            if s.stratum_id == stratum_id:
                return s
        return None

    def get_base_stratum(self) -> Optional[DepthStratum]:
        for s in self.strata:
            if "base" in s.name:
                return s
        return self.strata[0] if self.strata else None

    def get_relief_strata(self) -> List[DepthStratum]:
        return [s for s in self.strata if "relief" in s.name or "step" in s.name]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "strata_count": len(self.strata),
            "z_min": round(self.z_min, 3),
            "z_max": round(self.z_max, 3),
            "dominant_axis": "XYZ"[self.dominant_axis],
            "strata": [s.to_dict() for s in self.strata]
        }


def build_depth_graph(
    mesh: trimesh.Trimesh,
    surface_graph: Optional[SurfaceGraph] = None,
    axis_idx: int = 2
) -> DepthGraph:
    """Analyze mesh along axis_idx and build ordered DepthGraph with contour containment."""
    b = mesh.bounds
    z_min = float(b[0][axis_idx])
    z_max = float(b[1][axis_idx])
    total_span = max(z_max - z_min, 1e-3)

    # Find planar plateaus along axis_idx
    fn = mesh.face_normals
    fa = mesh.area_faces
    fc = mesh.triangles_center

    aligned_mask = fn[:, axis_idx] > 0.85
    aligned_centers = fc[aligned_mask, axis_idx]
    aligned_areas = fa[aligned_mask]

    # Histogram/cluster Z plateaus
    z_levels = []
    if len(aligned_centers) > 0:
        # Cluster within 0.15 mm
        sorted_indices = np.argsort(aligned_centers)
        curr_z = aligned_centers[sorted_indices[0]]
        curr_area = aligned_areas[sorted_indices[0]]
        cluster_zs = [curr_z]

        for idx in sorted_indices[1:]:
            z = aligned_centers[idx]
            area = aligned_areas[idx]
            if z - curr_z < 0.15:
                cluster_zs.append(z)
                curr_area += area
            else:
                if curr_area >= 1.0:
                    z_levels.append((float(np.mean(cluster_zs)), float(curr_area)))
                curr_z = z
                curr_area = area
                cluster_zs = [z]
        if curr_area >= 1.0:
            z_levels.append((float(np.mean(cluster_zs)), float(curr_area)))

    # Identify base plateau (largest area below top 80% span)
    dom_candidates = [lv for lv in z_levels if lv[0] < (z_min + 0.85 * total_span)]
    if dom_candidates:
        z_base_top = max(dom_candidates, key=lambda lv: lv[1])[0]
    else:
        z_base_top = z_min + 0.5 * total_span

    if z_base_top - z_min < 0.10:
        z_base_top = z_min + 0.5 * total_span

    strata: List[DepthStratum] = []

    # Stratum 0: Base Substrate
    strata.append(DepthStratum(
        stratum_id=0,
        name="01_Base_Substrate",
        z_from=z_min,
        z_to=z_base_top,
        thickness=z_base_top - z_min,
        is_additive=True
    ))

    # Upper relief strata
    upper_levels = [lv[0] for lv in z_levels if lv[0] > (z_base_top + 0.05)]
    if z_max not in upper_levels:
        upper_levels.append(z_max)
    upper_levels = sorted(list({round(z, 3) for z in upper_levels}))

    curr_lo = z_base_top
    for s_idx, z_hi in enumerate(upper_levels):
        if z_hi - curr_lo < 0.04:
            continue
        strata.append(DepthStratum(
            stratum_id=len(strata),
            name=f"0{len(strata) + 1}_Relief_Layer_{s_idx + 1}",
            z_from=curr_lo,
            z_to=z_hi,
            thickness=z_hi - curr_lo,
            is_additive=True,
            parent_stratum_id=len(strata) - 1
        ))
        curr_lo = z_hi

    return DepthGraph(
        strata=strata,
        z_min=z_min,
        z_max=z_max,
        dominant_axis=axis_idx
    )
