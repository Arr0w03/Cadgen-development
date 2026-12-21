"""
surface_graph.py
====================================================================
Upstream Surface Patch Graph for CAD Reverse Engineering.

Segments a 3D STL mesh into connected surface patches (planar,
cylindrical, conical, and freeform) with adjacency topology,
forming the primary geometric layer before contour or feature
extraction:

    Mesh ──► SurfaceGraph ──► ContourGraph ──► DepthGraph ──► FeatureGraph
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh


@dataclass
class SurfacePatch:
    """A connected group of faces on the mesh with coherent surface geometry."""
    patch_id: int
    surface_type: str  # "plane", "cylinder", "cone", "freeform"
    face_indices: np.ndarray
    area: float
    centroid: np.ndarray
    normal: np.ndarray              # For planes: unit normal; for cylinders: axis
    bounds: Tuple[np.ndarray, np.ndarray]  # min_pt, max_pt
    parameters: Dict[str, Any] = field(default_factory=dict)
    adjacent_patch_ids: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patch_id": self.patch_id,
            "surface_type": self.surface_type,
            "area": round(float(self.area), 3),
            "centroid": [round(float(x), 3) for x in self.centroid],
            "normal": [round(float(x), 4) for x in self.normal],
            "parameters": self.parameters,
            "adjacent_patch_ids": self.adjacent_patch_ids,
        }


@dataclass
class SurfaceGraph:
    """Graph of connected geometric surface patches across the mesh."""
    patches: List[SurfacePatch] = field(default_factory=list)
    dominant_axis: int = 2
    mesh_bounds: Tuple[np.ndarray, np.ndarray] = field(default_factory=lambda: (np.zeros(3), np.zeros(3)))
    total_area: float = 0.0

    def get_patch(self, patch_id: int) -> Optional[SurfacePatch]:
        for p in self.patches:
            if p.patch_id == patch_id:
                return p
        return None

    def get_planar_patches(self, min_area: float = 1.0) -> List[SurfacePatch]:
        return [p for p in self.patches if p.surface_type == "plane" and p.area >= min_area]

    def get_cylindrical_patches(self) -> List[SurfacePatch]:
        return [p for p in self.patches if p.surface_type == "cylinder"]

    def get_base_patch(self, axis: int = 2) -> Optional[SurfacePatch]:
        """Find the primary planar bottom substrate face (normal pointing -axis)."""
        candidates = []
        for p in self.patches:
            if p.surface_type == "plane" and p.normal[axis] < -0.85:
                candidates.append(p)
        if not candidates:
            return None
        return max(candidates, key=lambda p: p.area)

    def get_top_plateaus(self, axis: int = 2) -> List[SurfacePatch]:
        """Find planar plateaus pointing in the +axis direction."""
        plateaus = [
            p for p in self.patches
            if p.surface_type == "plane" and p.normal[axis] > 0.85
        ]
        return sorted(plateaus, key=lambda p: p.centroid[axis])

    def to_dict(self) -> Dict[str, Any]:
        return {
            "patch_count": len(self.patches),
            "dominant_axis": "XYZ"[self.dominant_axis],
            "total_area": round(float(self.total_area), 2),
            "patches": [p.to_dict() for p in self.patches],
        }


def build_surface_graph(
    mesh: trimesh.Trimesh,
    normal_tolerance_deg: float = 18.0,
    min_patch_area: float = 0.5
) -> SurfaceGraph:
    """Segment a watertight or open mesh into an interconnected SurfaceGraph."""
    fn = mesh.face_normals
    fa = mesh.area_faces
    total_area = float(np.sum(fa))
    bounds = (mesh.bounds[0].copy(), mesh.bounds[1].copy())

    # Determine dominant axis (axis with largest planar face area)
    axis_areas = np.zeros(3)
    for ax in range(3):
        aligned = np.abs(fn[:, ax]) > 0.85
        axis_areas[ax] = np.sum(fa[aligned])
    best_axis = int(np.argmax(axis_areas))

    cos_tol = math.cos(math.radians(normal_tolerance_deg))
    visited = np.zeros(len(mesh.faces), dtype=bool)

    # Face adjacency graph
    face_adjacency = mesh.face_adjacency
    adj_list: Dict[int, List[int]] = {i: [] for i in range(len(mesh.faces))}
    for f1, f2 in face_adjacency:
        adj_list[f1].append(f2)
        adj_list[f2].append(f1)

    patches: List[SurfacePatch] = []
    patch_id_counter = 0

    # Sort faces by area descending to seed patches at significant facets
    face_order = np.argsort(-fa)

    for seed_face in face_order:
        if visited[seed_face]:
            continue

        seed_normal = fn[seed_face]
        current_faces = []
        queue = [seed_face]
        visited[seed_face] = True

        # Region growing for planar patch
        while queue:
            curr = queue.pop()
            current_faces.append(curr)
            for neighbor in adj_list.get(curr, []):
                if not visited[neighbor]:
                    # Check angle between neighbor and seed normal
                    dot = float(np.dot(fn[neighbor], seed_normal))
                    if dot >= cos_tol:
                        visited[neighbor] = True
                        queue.append(neighbor)

        patch_face_indices = np.array(current_faces, dtype=int)
        patch_area = float(np.sum(fa[patch_face_indices]))

        if patch_area < min_patch_area and len(patches) > 0:
            continue

        # Compute average normal and centroid
        weights = fa[patch_face_indices, np.newaxis]
        weighted_normal = np.sum(fn[patch_face_indices] * weights, axis=0)
        norm_len = float(np.linalg.norm(weighted_normal))
        avg_normal = weighted_normal / norm_len if norm_len > 1e-6 else seed_normal

        # Face centers
        face_centers = mesh.triangles_center[patch_face_indices]
        centroid = np.sum(face_centers * weights, axis=0) / max(patch_area, 1e-6)

        # Planar test: point-to-plane residual
        d_plane = float(np.dot(avg_normal, centroid))
        dists_to_plane = np.abs(np.dot(face_centers, avg_normal) - d_plane)
        rms_plane = float(np.sqrt(np.mean(dists_to_plane**2)))

        # Patch bounds
        patch_verts = mesh.vertices[mesh.faces[patch_face_indices].flatten()]
        p_min = patch_verts.min(axis=0)
        p_max = patch_verts.max(axis=0)

        # Classify patch type
        if rms_plane < 0.40 and (patch_area > 2.0 or len(patch_face_indices) >= 3):
            surf_type = "plane"
            params = {
                "d_plane": round(d_plane, 4),
                "plane_rms": round(rms_plane, 4),
                "thickness_extent": round(float(p_max[best_axis] - p_min[best_axis]), 4)
            }
        else:
            # Curved or freeform facet
            surf_type = "freeform"
            params = {"roughness_rms": round(rms_plane, 4)}

        patch = SurfacePatch(
            patch_id=patch_id_counter,
            surface_type=surf_type,
            face_indices=patch_face_indices,
            area=patch_area,
            centroid=centroid,
            normal=avg_normal,
            bounds=(p_min, p_max),
            parameters=params
        )
        patches.append(patch)
        patch_id_counter += 1

    # Connect patch adjacencies
    face_to_patch = {}
    for p in patches:
        for fi in p.face_indices:
            face_to_patch[fi] = p.patch_id

    for p in patches:
        adj_set = set()
        for fi in p.face_indices:
            for neighbor in adj_list.get(fi, []):
                other_p = face_to_patch.get(neighbor)
                if other_p is not None and other_p != p.patch_id:
                    adj_set.add(other_p)
        p.adjacent_patch_ids = sorted(list(adj_set))

    return SurfaceGraph(
        patches=patches,
        dominant_axis=best_axis,
        mesh_bounds=bounds,
        total_area=total_area
    )
