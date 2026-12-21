"""
geometry_classifier.py
====================================================================
Geometry classification decision tree for 3D STL meshes.

Classifies meshes before feature recognition to ensure appropriate
CAD feature selection (Extrude vs Revolve vs Loft vs Relief):

    1. Prismatic:
       - Predominantly planar faces, discrete height steps, extruded profiles.
       - Target operations: Base Extrude, Recessed Cuts, Through Holes.

    2. Axisymmetric / Rotational:
       - Radial symmetry around a central axis, circular cross-sections.
       - Target operations: Revolve, Circular Pattern.

    3. Smooth Continuous Variation (Loft):
       - Smoothly changing cross-sectional area along an axis without sharp steps.
       - Target operations: SolidLoft with guide keyframes.

    4. Thin Sculpted Relief / 2.5D:
       - Thin base plate / slab with raised decorative bosses or micro-contours.
       - Target operations: Base Extrude + Bosses.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal
import numpy as np
import trimesh


GeometryClass = Literal["prismatic", "revolve", "circular_array", "linear_array", "smooth_loft", "relief", "freeform"]


@dataclass
class ClassificationResult:
    geometry_type: GeometryClass
    confidence: float
    primary_axis: int
    extents_mm: list[float]
    bounds_mm: list[list[float]]
    area_cv: float
    planar_fraction: float
    is_watertight: bool
    description: str
    recommended_features: list[str]


def detect_circular_pattern_mesh(mesh: trimesh.Trimesh, axis: int = 2) -> dict | None:
    """Detect if mesh is composed of repeating components in a circular array."""
    try:
        comps = [c for c in mesh.split(only_watertight=False) if len(c.faces) >= 20]
        if len(comps) >= 3:
            other_axes = [i for i in range(3) if i != axis]
            centers = [(float(c.centroid[other_axes[0]]), float(c.centroid[other_axes[1]])) for c in comps]
            from . import constraints
            pat = constraints.detect_circular_pattern(centers)
            if pat:
                pat["axis"] = "XYZ"[axis]
                pat["axis_index"] = axis
                pat["seed_comp"] = comps[0]
                pat["all_comps"] = comps
                return pat
    except Exception:
        pass
    return None


def detect_linear_pattern_mesh(mesh: trimesh.Trimesh) -> dict | None:
    """Detect if mesh is composed of identical repeating disconnected components in a linear array."""
    try:
        comps = [c for c in mesh.split(only_watertight=False) if len(c.faces) >= 10]
        if len(comps) >= 2:
            first_vol = abs(comps[0].volume) if comps[0].is_volume else abs(float(np.prod(comps[0].extents) * 0.5))
            first_area = float(comps[0].area) if comps[0].area > 0 else 1.0
            first_ext_sorted = np.sort(np.array(comps[0].extents))

            similar = True
            for c in comps[1:]:
                c_vol = abs(c.volume) if c.is_volume else abs(float(np.prod(c.extents) * 0.5))
                c_area = float(c.area) if c.area > 0 else 1.0
                c_ext_sorted = np.sort(np.array(c.extents))

                vol_diff = abs(c_vol - first_vol) / (first_vol + 1e-6)
                area_diff = abs(c_area - first_area) / (first_area + 1e-6)
                ext_diff = np.max(np.abs(c_ext_sorted - first_ext_sorted)) / (np.max(first_ext_sorted) + 1e-6)

                # Components match if volumes, surface areas, or sorted bounding dimensions match within tolerance
                if vol_diff > 0.20 and area_diff > 0.20 and ext_diff > 0.20:
                    similar = False
                    break

            if similar:
                centroids = np.array([c.centroid for c in comps])
                ref_c = centroids[0]
                dists = np.linalg.norm(centroids - ref_c, axis=1)
                sort_idx = np.argsort(dists)
                sorted_comps = [comps[i] for i in sort_idx]
                sorted_centroids = centroids[sort_idx]

                delta = sorted_centroids[1] - sorted_centroids[0]
                dx, dy, dz = float(delta[0]), float(delta[1]), float(delta[2])
                step = float(np.linalg.norm(delta))

                stds = np.std(centroids, axis=0)
                primary_ax = int(np.argmax(stds))

                if step > 0.5:
                    return {
                        "type": "rectangular",
                        "count": len(comps),
                        "count_x": len(comps) if abs(dx) > 0.5 else 1,
                        "count_y": len(comps) if abs(dy) > 0.5 else 1,
                        "count_z": len(comps) if abs(dz) > 0.5 else 1,
                        "nx": len(comps) if abs(dx) > 0.5 else 1,
                        "ny": len(comps) if abs(dy) > 0.5 else 1,
                        "nz": len(comps) if abs(dz) > 0.5 else 1,
                        "spacing_x": dx,
                        "spacing_y": dy,
                        "spacing_z": dz,
                        "dx": dx,
                        "dy": dy,
                        "dz": dz,
                        "step": step,
                        "axis": "XYZ"[primary_ax],
                        "axis_index": primary_ax,
                        "seed_comp": sorted_comps[0],
                        "all_comps": sorted_comps,
                        "offsets": [
                            (float(c[0] - sorted_centroids[0][0]),
                             float(c[1] - sorted_centroids[0][1]),
                             float(c[2] - sorted_centroids[0][2]))
                            for c in sorted_centroids
                        ],
                    }
    except Exception:
        pass
    return None


def _check_revolved(mesh: trimesh.Trimesh) -> tuple[bool, int, float]:
    """Test for axisymmetric/revolved geometry via normal alignment and circularity."""
    c_mesh = np.median(mesh.vertices, axis=0)
    p_faces = mesh.triangles_center
    n_faces = mesh.face_normals
    area_faces = mesh.area_faces

    best_rev_ax = -1
    best_rev_frac = 0.0
    for ax_cand in [0, 1, 2]:
        a_vec = np.zeros(3)
        a_vec[ax_cand] = 1.0
        r_vec = p_faces - c_mesh
        t_theta = np.cross(a_vec, r_vec)
        t_norm = np.linalg.norm(t_theta, axis=1)
        valid = t_norm > 1e-4
        if np.any(valid):
            dot = np.abs(np.sum(n_faces[valid] * (t_theta[valid] / t_norm[valid, None]), axis=1))
            rev_frac = float(np.sum(area_faces[valid][dot < 0.05]) / max(np.sum(area_faces[valid]), 1e-6))
            if rev_frac > best_rev_frac:
                best_rev_frac = rev_frac
                best_rev_ax = ax_cand

    mean_circ, min_circ = 0.0, 0.0
    if best_rev_frac >= 0.75 and best_rev_ax >= 0:
        z_min, z_max = mesh.bounds[0][best_rev_ax], mesh.bounds[1][best_rev_ax]
        zs = np.linspace(z_min + 0.1 * (z_max - z_min), z_max - 0.1 * (z_max - z_min), 8)
        a_dir = np.zeros(3)
        a_dir[best_rev_ax] = 1.0
        circ_list = []
        for z_s in zs:
            p_orig = c_mesh.copy()
            p_orig[best_rev_ax] = z_s
            sec = mesh.section(plane_origin=p_orig, plane_normal=a_dir)
            if sec is None:
                continue
            try:
                p2d, _ = sec.to_2D()
                for poly in p2d.polygons_full:
                    if poly.length > 0:
                        circ_list.append(4 * np.pi * poly.area / (poly.length ** 2))
            except Exception:
                pass
        if circ_list:
            mean_circ = float(np.mean(circ_list))
            min_circ = float(np.min(circ_list))

    if best_rev_frac >= 0.92 and mean_circ >= 0.92 and min_circ >= 0.85:
        return True, best_rev_ax, 0.98
    return False, best_rev_ax, 0.0


def classify_mesh(mesh: trimesh.Trimesh, axis: int = 2, frac: float = 0.5) -> ClassificationResult:
    """Analyze geometric signatures and classify the mesh."""
    extents = [float(v) for v in mesh.extents]
    bounds = [[float(v) for v in row] for row in mesh.bounds]
    is_watertight = bool(mesh.is_watertight)

    # 1. Measure cross-sectional variation along candidate axis (12 sample planes)
    min_z, max_z = mesh.bounds[0][axis], mesh.bounds[1][axis]
    span = max_z - min_z
    if span <= 1e-4:
        span = 1.0

    z_samples = np.linspace(min_z + 0.05 * span, max_z - 0.05 * span, 12)
    areas = []
    for z in z_samples:
        plane_origin = [0.0, 0.0, 0.0]
        plane_origin[axis] = float(z)
        plane_normal = [0.0, 0.0, 0.0]
        plane_normal[axis] = 1.0
        try:
            sec = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)
            if sec is not None:
                pl, _ = sec.to_planar()
                areas.append(abs(float(pl.area)))
            else:
                areas.append(0.0)
        except Exception:
            areas.append(0.0)

    areas_arr = np.array(areas)
    valid_areas = areas_arr[areas_arr > 0]
    if len(valid_areas) > 2:
        mean_area = float(np.mean(valid_areas))
        std_area = float(np.std(valid_areas))
        area_cv = std_area / (mean_area + 1e-6)
    else:
        mean_area = 0.0
        std_area = 0.0
        area_cv = 0.0

    # 2. Check for rotational / axisymmetric properties
    is_rotational = False
    revolve_conf = 0.0
    rotational_axis = axis

    # 2. Check for rotational / axisymmetric properties via normal alignment & circularity
    try:
        is_rotational, rotational_axis, revolve_conf = _check_revolved(mesh)
    except Exception:
        pass

    # 3. Check for thin relief / 2.5D embossed features
    sorted_ext = sorted(extents)
    flatness = sorted_ext[0] / (sorted_ext[2] + 1e-6)

    is_relief = False
    rel_conf = 0.0
    try:
        from . import relief2d
        is_relief, rel_conf, _ = relief2d.is_relief_geometry(mesh, axis=axis)
    except Exception:
        pass

    # Check if a planar base plate exists
    has_plate = False
    try:
        from . import recognize as _rec
        plate_cand, _ = _rec.find_plate(mesh)
        if plate_cand is not None and getattr(plate_cand, "thickness", 0.0) > 0.5:
            has_plate = True
    except Exception:
        pass

    # 4. Decision Tree
    lin_pat_info = detect_linear_pattern_mesh(mesh)
    pat_info = detect_circular_pattern_mesh(mesh, axis=axis)
    # Constant-section cylinders and bushings are prismatic extrusions (Sketch1 -> Extrusion1),
    # NOT Revolve. Revolve is reserved for variable-radius turned bodies (stepped shafts, cones, grooves).
    is_constant_cylinder = is_rotational and (area_cv < 0.08)

    min_dim = sorted_ext[0]
    fn = mesh.face_normals
    fa = mesh.area_faces
    total_area = float(np.sum(fa))
    abs_fn = np.abs(fn)
    is_axis_aligned = (abs_fn.max(axis=1) > 0.95)
    area_aligned = float(np.sum(fa[is_axis_aligned])) / max(total_area, 1e-6) if len(mesh.faces) > 0 else 1.0
    is_solid_mechanical_block = (min_dim >= 15.0 and area_aligned >= 0.50) or (min_dim >= 20.0)

    if lin_pat_info is not None:
        gtype: GeometryClass = "linear_array"
        conf = 0.96
        desc = f"Linear array of {lin_pat_info['count']} repeating components along {lin_pat_info['axis']} axis (Step: {lin_pat_info['step']:.2f} mm)"
        features = ["Seed_Feature", "RectangularPattern"]

    elif pat_info is not None:
        gtype: GeometryClass = "circular_array"
        conf = 0.96
        desc = f"Circular array of {pat_info['count']} repeating components around {pat_info['axis']} axis (PCD: {pat_info['pcd']} mm)"
        features = ["Seed_Feature", "CircularPattern"]

    elif is_solid_mechanical_block or (has_plate and min_dim >= 10.0):
        gtype = "prismatic"
        conf = 0.96
        desc = "Planar base plate with integrated functional cutouts, slots, and bosses"
        features = ["Base_Extrude", "Cuts", "Slots", "Bosses", "Pockets", "Holes"]

    elif is_relief and rel_conf >= 0.60 and not is_solid_mechanical_block:
        gtype = "relief"
        conf = rel_conf
        desc = "Thin 2D relief / artwork / lettering part with multi-layer surface features"
        features = ["Base_Plate", "Raised_Relief", "Engraving"]

    elif flatness < 0.22 and len(mesh.faces) > 2000 and is_relief and not is_solid_mechanical_block:
        gtype = "relief"
        conf = 0.88
        desc = "Thin 2.5D part with outer base perimeter and raised surface relief"
        features = ["Base_Plate", "Raised_Relief", "Engraving"]

    elif is_constant_cylinder:
        gtype = "prismatic"
        conf = 0.98
        desc = f"Cylindrical extrusion with constant circular cross-section along {'XYZ'[rotational_axis]} axis"
        features = ["Base_Extrude", "Holes"]

    elif is_rotational and revolve_conf >= 0.65 and flatness > 0.15:
        gtype = "revolve"
        conf = min(0.95, max(revolve_conf, 0.85))
        desc = f"Axisymmetric geometry with rotational symmetry around {'XYZ'[rotational_axis]} axis"
        features = ["Revolve", "Sphere", "Bore", "Hole"]

    elif has_plate:
        gtype = "prismatic"
        conf = 0.95
        desc = "Planar base plate with integrated functional cutouts, slots, and bosses"
        features = ["Base_Extrude", "Cuts", "Slots", "Bosses", "Pockets", "Holes"]

    elif frac >= 0.25 or area_cv <= 0.20:
        gtype = "prismatic"
        conf = min(0.98, 0.75 + frac * 0.3)
        desc = "Prismatic part with planar boundary silhouettes and discrete step pockets"
        features = ["Base_Extrude", "Cuts", "Pockets", "Holes"]

    else:
        gtype = "freeform"
        conf = 0.70
        desc = "Complex freeform geometry"
        features = ["Direct_BRep", "Surface_Patch", "Thicken"]

    return ClassificationResult(
        geometry_type=gtype,
        confidence=round(conf, 2),
        primary_axis=axis,
        extents_mm=extents,
        bounds_mm=bounds,
        area_cv=round(area_cv, 4),
        planar_fraction=round(frac, 4),
        is_watertight=is_watertight,
        description=desc,
        recommended_features=features,
    )
