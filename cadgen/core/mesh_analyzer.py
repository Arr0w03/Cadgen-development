"""
mesh_analyzer.py
====================================================================
First step of the CadGen pipeline: Complete, unbiased geometric
and topological analysis of an input STL mesh before any CAD feature
hypotheses are formed.

Extracts:
  - Principal planar facets & horizontal plateaus
  - Coaxial cylindrical/conical surfaces & rotation axes
  - Boundary loops & sharp feature edges
  - Bilateral reflection planes & rotational symmetry
  - Curvature distribution & mesh thickness statistics
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import trimesh
from scipy.spatial import cKDTree


@dataclass
class PlanarFacetGroup:
    normal: np.ndarray
    area: float
    center: np.ndarray
    face_indices: np.ndarray
    d: float  # plane equation n . x + d = 0


@dataclass
class CylindricalSurface:
    axis_origin: np.ndarray
    axis_direction: np.ndarray
    radius: float
    height_range: Tuple[float, float]
    area: float
    face_indices: np.ndarray
    is_through_bore: bool = False


@dataclass
class SymmetryAnalysis:
    has_reflection_yz: bool = False
    has_reflection_xz: bool = False
    has_reflection_xy: bool = False
    rotational_axis: Optional[np.ndarray] = None
    rotational_order: int = 1
    symmetry_score: float = 0.0


@dataclass
class MeshAnalysisReport:
    mesh: trimesh.Trimesh
    bounds: np.ndarray
    extents: np.ndarray
    volume: float
    surface_area: float
    is_watertight: bool
    thickness_axis: int
    thickness_extent: float
    planar_facets: List[PlanarFacetGroup] = field(default_factory=list)
    cylindrical_surfaces: List[CylindricalSurface] = field(default_factory=list)
    symmetry: SymmetryAnalysis = field(default_factory=SymmetryAnalysis)
    planar_area_fraction: float = 0.0
    cylindrical_area_fraction: float = 0.0
    aspect_ratio: float = 1.0
    fill_ratio: float = 1.0


def analyze_mesh(mesh: trimesh.Trimesh) -> MeshAnalysisReport:
    """Perform rigorous, independent geometric analysis of an STL mesh."""
    if not isinstance(mesh, trimesh.Trimesh) or len(mesh.faces) == 0:
        raise ValueError("Invalid trimesh object provided for analysis.")

    # 1. Basic properties
    bounds = mesh.bounds
    extents = mesh.extents
    vol = float(mesh.volume) if mesh.is_watertight else float(mesh.convex_hull.volume)
    area = float(mesh.area)
    box_vol = float(np.prod(extents))
    fill_ratio = vol / max(box_vol, 1e-6)

    # Thickness axis: minimum extent
    min_ax = int(np.argmin(extents))
    max_ax = int(np.argmax(extents))
    aspect_ratio = float(extents[max_ax]) / max(float(extents[min_ax]), 1e-6)

    # 2. Planar Facet Clustering
    # Group connected coplanar faces within 8 degrees
    facets = mesh.facets
    planar_facets: List[PlanarFacetGroup] = []
    total_planar_area = 0.0

    if len(facets) > 0:
        normals = mesh.facets_normal
        facet_areas = mesh.facets_area
        order = np.argsort(-facet_areas)
        for idx in order:
            fa = float(facet_areas[idx])
            if fa < 0.005 * area and len(planar_facets) >= 12:
                continue
            f_faces = facets[idx]
            n = normals[idx]
            # Center of facet
            f_verts = np.unique(mesh.faces[f_faces])
            pts = mesh.vertices[f_verts]
            c = np.mean(pts, axis=0)
            d = -float(np.dot(n, c))
            planar_facets.append(PlanarFacetGroup(
                normal=n, area=fa, center=c, face_indices=f_faces, d=d
            ))
            total_planar_area += fa

    planar_frac = total_planar_area / max(area, 1e-6)

    # 3. Detect Cylindrical / Revolute Surfaces
    # Find face clusters whose normals point radially outward/inward from an axis
    cylinders = _detect_cylindrical_surfaces(mesh, planar_facets)
    total_cyl_area = sum(c.area for c in cylinders)
    cyl_frac = total_cyl_area / max(area, 1e-6)

    # 4. Symmetry Analysis
    sym = _detect_mesh_symmetries(mesh)

    return MeshAnalysisReport(
        mesh=mesh,
        bounds=bounds,
        extents=extents,
        volume=vol,
        surface_area=area,
        is_watertight=bool(mesh.is_watertight),
        thickness_axis=min_ax,
        thickness_extent=float(extents[min_ax]),
        planar_facets=planar_facets,
        cylindrical_surfaces=cylinders,
        symmetry=sym,
        planar_area_fraction=planar_frac,
        cylindrical_area_fraction=cyl_frac,
        aspect_ratio=aspect_ratio,
        fill_ratio=fill_ratio,
    )


def _detect_cylindrical_surfaces(
    mesh: trimesh.Trimesh,
    planar_facets: List[PlanarFacetGroup]
) -> List[CylindricalSurface]:
    """Identify genuine cylindrical surfaces by testing normal convergences."""
    cylinders: List[CylindricalSurface] = []
    # Identify faces that are NOT part of large planar facets
    planar_face_set = set()
    for pf in planar_facets:
        if pf.area > 0.01 * mesh.area:
            planar_face_set.update(pf.face_indices)

    curved_faces = [i for i in range(len(mesh.faces)) if i not in planar_face_set]
    if len(curved_faces) < 20:
        return cylinders

    # Test candidate axes along principal axes (X, Y, Z)
    # Origin candidates: (0,0,0), bounds center, and centroid
    origin_candidates = [
        np.zeros(3),
        (mesh.bounds[0] + mesh.bounds[1]) / 2.0,
        mesh.centroid
    ]

    for ax_idx in range(3):
        axis_dir = np.zeros(3)
        axis_dir[ax_idx] = 1.0
        other = [i for i in range(3) if i != ax_idx]

        # In plane perpendicular to axis_dir, check aspect ratio
        ext_u = mesh.extents[other[0]]
        ext_v = mesh.extents[other[1]]
        aspect_radial = abs(ext_u - ext_v) / max(ext_u, ext_v, 1e-6)

        # For each candidate origin
        for c_origin in origin_candidates:
            face_centers = mesh.triangles_center[curved_faces]
            face_normals = mesh.face_normals[curved_faces]

            r_vec = face_centers[:, other] - c_origin[other]
            r_dist = np.hypot(r_vec[:, 0], r_vec[:, 1])

            # Normal should be perpendicular to axis_dir (dot(n, axis_dir) ~ 0)
            dot_axis = np.abs(face_normals[:, ax_idx])
            aligned_normals = dot_axis < 0.15

            if np.sum(aligned_normals) < 15:
                continue

            valid_r = r_dist[aligned_normals]
            if len(valid_r) < 15:
                continue

            # Histogram radii to find dominant cylindrical bands
            hist, bin_edges = np.histogram(valid_r, bins=30)
            peaks = np.where(hist > max(len(valid_r) * 0.08, 10))[0]

            for p_idx in peaks:
                r_lo, r_hi = bin_edges[p_idx], bin_edges[p_idx + 1]
                r_mask = aligned_normals & (r_dist >= r_lo) & (r_dist <= r_hi)
                if np.sum(r_mask) < 15:
                    continue

                matched_faces = np.array(curved_faces)[r_mask]
                sub_pts = mesh.triangles_center[matched_faces]
                z_vals = sub_pts[:, ax_idx]
                z_min, z_max = float(np.min(z_vals)), float(np.max(z_vals))
                r_mean = float(np.mean(r_dist[r_mask]))
                sub_area = float(np.sum(mesh.area_faces[matched_faces]))

                # Verify radial convergence: normals point toward or away from axis
                sub_r_vec = r_vec[r_mask]
                sub_r_dist = r_dist[r_mask][:, None] + 1e-6
                unit_r = sub_r_vec / sub_r_dist
                sub_n_2d = face_normals[r_mask][:, other]
                n_2d_len = np.linalg.norm(sub_n_2d, axis=1, keepdims=True) + 1e-6
                unit_n = sub_n_2d / n_2d_len
                radial_alignment = np.abs(np.sum(unit_r * unit_n, axis=1))

                if np.mean(radial_alignment) > 0.80 and r_mean > 0.5:
                    # Deduplicate with existing detected cylinders
                    already_found = any(
                        abs(c.radius - r_mean) < 0.1 * r_mean and
                        np.dot(c.axis_direction, axis_dir) > 0.95
                        for c in cylinders
                    )
                    if not already_found:
                        cylinders.append(CylindricalSurface(
                            axis_origin=c_origin,
                            axis_direction=axis_dir,
                            radius=r_mean,
                            height_range=(z_min, z_max),
                            area=sub_area,
                            face_indices=matched_faces,
                            is_through_bore=(z_max - z_min) > 0.85 * mesh.extents[ax_idx]
                        ))

    return cylinders


def _detect_mesh_symmetries(mesh: trimesh.Trimesh) -> SymmetryAnalysis:
    """Detect bilateral reflection and rotational symmetries."""
    sym = SymmetryAnalysis()
    c = (mesh.bounds[0] + mesh.bounds[1]) / 2.0

    # Sample surface points for symmetry verification
    if len(mesh.faces) > 5000:
        samples, _ = trimesh.sample.sample_surface(mesh, 2000)
    else:
        samples = mesh.vertices

    kdtree = cKDTree(samples)

    # Test reflection planes passing through center (YZ, XZ, XY)
    for ax, name in [(0, "has_reflection_yz"), (1, "has_reflection_xz"), (2, "has_reflection_xy")]:
        refl = samples.copy()
        refl[:, ax] = 2 * c[ax] - refl[:, ax]
        dists, _ = kdtree.query(refl, k=1)
        tol = max(0.015 * float(np.max(mesh.extents)), 0.2)
        match_fraction = float(np.mean(dists < tol))
        if match_fraction > 0.92:
            setattr(sym, name, True)

    # Test rotational symmetry around principal axes (order 3, 4, 6, 8, 12)
    # NOTE: Order 2 (180 deg) is common to ALL symmetric rectangles/boxes and is NOT revolve!
    best_order = 1
    best_axis = None
    best_score = 0.0

    for ax_idx in range(3):
        ax_dir = np.zeros(3)
        ax_dir[ax_idx] = 1.0
        other = [i for i in range(3) if i != ax_idx]

        # Only test rotational symmetry if radial cross-section is approximately square/circular
        ext_u, ext_v = mesh.extents[other[0]], mesh.extents[other[1]]
        if abs(ext_u - ext_v) / max(ext_u, ext_v, 1e-6) > 0.08:
            continue

        for order in [3, 4, 6, 8, 12]:
            angle = 2 * np.pi / order
            rot = trimesh.transformations.rotation_matrix(angle, ax_dir, point=c)
            rot_pts = trimesh.transformations.transform_points(samples, rot)
            dists, _ = kdtree.query(rot_pts, k=1)
            tol = max(0.015 * float(np.max(mesh.extents)), 0.2)
            score = float(np.mean(dists < tol))
            if score > 0.88 and score > best_score:
                best_score = score
                best_order = order
                best_axis = ax_dir

    if best_order > 1:
        sym.rotational_axis = best_axis
        sym.rotational_order = best_order
        sym.symmetry_score = best_score

    return sym
