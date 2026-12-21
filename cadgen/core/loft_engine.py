"""
loft_engine.py
====================================================================
Smooth Parametric Reconstruction Engine.

Transforms continuously varying cross-sections into native CAD:
  - SolidLoft (analytical lofting between 2-4 keyframe closed profiles)
  - TaperedPrism (extrusions with draft angle)
  - CircularPattern (rotational symmetry detection, e.g. 4-petal floral bosses)

Replaces stepped Profile_Stack staircases with Backflip AI-style clean surfaces.
"""

from __future__ import annotations

import math
import numpy as np
import trimesh
from shapely.geometry import Polygon, MultiPolygon, LinearRing
from shapely.affinity import rotate as shp_rotate

from .ir import SolidLoft, TaperedPrism, Group, Plate


def detect_rotational_symmetry(poly: Polygon, axes_counts=(3, 4, 6, 8), threshold=0.88) -> dict | None:
    """Detect if a 2D cross-section exhibits N-fold rotational symmetry (e.g. 4 petals)."""
    if poly.is_empty or not poly.is_valid:
        return None

    cx, cy = poly.centroid.x, poly.centroid.y
    area = poly.area
    if area <= 1e-4:
        return None

    best = None
    for n in axes_counts:
        step_deg = 360.0 / n
        ious = []
        for k in range(1, n):
            rot = shp_rotate(poly, step_deg * k, origin=(cx, cy))
            inter = poly.intersection(rot).area
            union = poly.union(rot).area
            iou = inter / union if union > 0 else 0
            ious.append(iou)

        mean_iou = float(np.mean(ious))
        if mean_iou >= threshold:
            if best is None or mean_iou > best["score"]:
                best = {
                    "count": n,
                    "score": round(mean_iou, 4),
                    "cx": round(cx, 3),
                    "cy": round(cy, 3),
                    "step_deg": round(step_deg, 2)
                }

    return best


def extract_slice_polygon(mesh: trimesh.Trimesh, z: float, axis=2) -> Polygon | None:
    """Slice the mesh at coordinate `z` along `axis` and return the outer boundary Polygon."""
    plane_normal = [0.0, 0.0, 0.0]
    plane_normal[axis] = 1.0
    plane_origin = [0.0, 0.0, 0.0]
    plane_origin[axis] = float(z)

    try:
        s = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)
        if s is None:
            return None

        T = np.eye(4)
        T[axis, 3] = -float(z)
        if axis == 0:
            T = np.array([[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, -float(z)], [0, 0, 0, 1]], dtype=float)
        elif axis == 1:
            T = np.array([[1, 0, 0, 0], [0, 0, 1, 0], [0, 1, 0, -float(z)], [0, 0, 0, 1]], dtype=float)

        pl, _ = s.to_planar(to_2D=T)
        polys = getattr(pl, "polygons_full", None)
        if not polys:
            return None

        # Return the dominant enclosing polygon
        areas = [p.area for p in polys if p.is_valid]
        if not areas:
            return None
        dom_idx = int(np.argmax(areas))
        dom = polys[dom_idx]
        if isinstance(dom, MultiPolygon):
            dom = max(dom.geoms, key=lambda g: g.area)

        # Simplify slight tessellation noise
        return dom.simplify(0.08, preserve_topology=True)
    except Exception:
        return None


def regularize_section_contour(poly: Polygon, target_points: int = 48) -> list[list[float]]:
    """Resample a closed 2D polygon into equidistant points with consistent CCW winding and phase.
    
    Prevents twists and zig-zag artifacts during Autodesk Inventor Loft compilation.
    """
    if poly.is_empty or not poly.is_valid:
        return []

    ext = poly.exterior
    # Enforce strictly Counter-Clockwise (CCW) winding for all section loops
    if not ext.is_ccw:
        ext = LinearRing(list(ext.coords)[::-1])

    cx, cy = poly.centroid.x, poly.centroid.y
    length = ext.length
    if length <= 1e-4:
        return []

    # Sample uniformly along perimeter
    dists = np.linspace(0, length, target_points, endpoint=False)
    pts = [list(ext.interpolate(d).coords[0]) for d in dists]

    # Align starting point (index 0) to reference ray (+X ray from centroid, angle ~ 0)
    angles = [math.atan2(p[1] - cy, p[0] - cx) for p in pts]
    pos_angles = [(a if a >= 0 else a + 2 * math.pi, idx) for idx, a in enumerate(angles)]
    best_idx = min(pos_angles, key=lambda item: item[0])[1]
    pts = pts[best_idx:] + pts[:best_idx]

    # Ensure closed loop
    pts.append(list(pts[0]))
    return [[round(p[0], 4), round(p[1], 4)] for p in pts]


def _align_loop(prev_pts: np.ndarray, next_pts: np.ndarray) -> list[list[float]]:
    """Cyclically align next_pts to prev_pts in the forward direction ONLY to prevent twisting."""
    if len(prev_pts) > 1 and np.allclose(prev_pts[0], prev_pts[-1]):
        prev_pts = prev_pts[:-1]
    if len(next_pts) > 1 and np.allclose(next_pts[0], next_pts[-1]):
        next_pts = next_pts[:-1]

    N = len(prev_pts)
    if N != len(next_pts) or N < 3:
        res = [list(p) for p in next_pts]
        res.append(list(res[0]))
        return [[round(p[0], 4), round(p[1], 4)] for p in res]

    # Forward cyclic shift ONLY (never reverse winding!)
    best_s = 0
    min_dist_sq = float("inf")
    for s in range(N):
        rolled = np.roll(next_pts, -s, axis=0)
        dist_sq = float(np.sum((prev_pts - rolled) ** 2))
        if dist_sq < min_dist_sq:
            min_dist_sq = dist_sq
            best_s = s

    best_pts = np.roll(next_pts, -best_s, axis=0)
    res = [list(p) for p in best_pts]
    res.append(list(res[0]))
    return [[round(p[0], 4), round(p[1], 4)] for p in res]


def align_section_contours(sections: list[dict]) -> None:
    """Cyclically align adjacent keyframe contours (outlines and holes) to prevent loft twisting or inversion."""
    if len(sections) < 2:
        return

    for i in range(len(sections) - 1):
        prev_sec = sections[i]
        next_sec = sections[i + 1]

        # 1. Align outer outlines
        prev_out = np.array(prev_sec["outline"])
        next_out = np.array(next_sec["outline"])
        next_sec["outline"] = _align_loop(prev_out, next_out)

        # 2. Align holes if both sections have matching hole counts
        prev_holes = prev_sec.get("holes", [])
        next_holes = next_sec.get("holes", [])
        if prev_holes and len(prev_holes) == len(next_holes):
            new_next_holes = []
            for ph, nh in zip(prev_holes, next_holes):
                new_next_holes.append(_align_loop(np.array(ph), np.array(nh)))
            next_sec["holes"] = new_next_holes



def analyze_section_ladder(mesh: trimesh.Trimesh, axis: int = 2, num_steps: int = 20) -> dict:
    """Analyze variation of cross sections along the axis to detect lofts and tapers."""
    bounds = mesh.bounds
    z_min, z_max = bounds[0][axis], bounds[1][axis]
    span = z_max - z_min
    if span <= 1e-3:
        return {"type": "flat", "span": span}

    zs = np.linspace(z_min + 0.05 * span, z_max - 0.05 * span, num_steps)
    areas = []
    polys = []
    valid_zs = []

    for z in zs:
        p = extract_slice_polygon(mesh, z, axis)
        if p is not None and p.is_valid and p.area > 1e-2:
            areas.append(p.area)
            polys.append(p)
            valid_zs.append(z)

    if len(areas) < 3:
        return {"type": "insufficient_slices"}

    areas = np.array(areas)
    area_std = np.std(areas)
    area_mean = np.mean(areas)
    area_cv = area_std / (area_mean + 1e-6)

    # Check linear taper
    zs_norm = np.array(valid_zs) - valid_zs[0]
    r_eq = np.sqrt(areas / np.pi)
    fit = np.polyfit(zs_norm, r_eq, 1)  # slope = dr/dz = tan(taper)
    slope = fit[0]
    residuals = np.sum((r_eq - np.polyval(fit, zs_norm)) ** 2)
    taper_angle_deg = math.degrees(math.atan(abs(slope)))

    return {
        "span": span,
        "z_min": z_min,
        "z_max": z_max,
        "valid_zs": valid_zs,
        "areas": areas.tolist(),
        "polys": polys,
        "area_cv": area_cv,
        "taper_angle_deg": round(taper_angle_deg, 2),
        "is_linear_taper": bool(residuals / (len(r_eq) + 1e-6) < 0.15 and taper_angle_deg > 1.0),
        "has_continuous_variation": bool(area_cv > 0.08),
    }


def fit_smooth_loft(mesh: trimesh.Trimesh, axis: int | None = None, name: str = "Solid_Loft") -> Group | None:
    """Build a SolidLoft group using keyframe cross sections across the mesh.
    
    Evaluates all principal axes (0=X, 1=Y, 2=Z) if axis is None, selecting the
    axis with the most continuous section variation. Replaces stepped staircase
    profile stacking with smooth analytical lofts.
    """
    if axis is None:
        # Search all 3 axes to find the one with optimal section variation
        best_grp, best_cv = None, -1.0
        for ax in [0, 1, 2]:
            grp = fit_smooth_loft(mesh, axis=ax, name=name)
            if grp and grp.confidence > best_cv:
                best_grp = grp
                best_cv = grp.confidence
        return best_grp

    from . import prismatic
    mesh_work = prismatic._reorient_to_z(mesh, axis) if axis != 2 else mesh
    analysis = analyze_section_ladder(mesh_work, axis=2, num_steps=24)
    if not analysis.get("has_continuous_variation"):
        return None

    valid_zs = analysis["valid_zs"]
    polys = analysis["polys"]
    n_valid = len(valid_zs)
    if n_valid < 2:
        return None

    # Pick keyframe stations: base, intermediate inflections, top
    if n_valid >= 16:
        num_keys = 8
    elif n_valid >= 12:
        num_keys = 6
    elif n_valid >= 8:
        num_keys = 5
    elif n_valid >= 4:
        num_keys = 4
    else:
        num_keys = 2
    key_indices = np.linspace(0, n_valid - 1, num_keys, dtype=int).tolist()

    raw_sections = []
    symmetry_info = None

    for idx in key_indices:
        z = valid_zs[idx]
        poly = polys[idx]
        contour = regularize_section_contour(poly, target_points=48)
        if len(contour) < 4:
            continue

        # Check rotational symmetry on the section
        sym = detect_rotational_symmetry(poly)
        if sym and (symmetry_info is None or sym["score"] > symmetry_info["score"]):
            symmetry_info = sym

        # Filter spurious interior holes (mesh tessellation noise slivers < 50 mm² or < 5% outer area)
        min_hole_area = max(50.0, 0.05 * poly.area)
        holes_with_area = []
        for ring in getattr(poly, "interiors", []):
            try:
                h_poly = Polygon(ring)
                if h_poly.area >= min_hole_area:
                    h_contour = regularize_section_contour(h_poly, target_points=48)
                    if len(h_contour) >= 4:
                        holes_with_area.append((float(h_poly.area), h_contour))
            except Exception:
                pass

        # Sort holes by area descending
        holes_with_area.sort(key=lambda item: item[0], reverse=True)
        raw_sections.append({
            "z": round(float(z), 4),
            "poly": poly,
            "outline": contour,
            "holes_with_area": holes_with_area,
        })

    if len(raw_sections) < 2:
        return None

    # Harmonize loop topology across sections:
    # Autodesk Inventor (ASM) strictly requires ALL sections in a solid loft to have the
    # EXACT same number of inner boundary loops (holes).
    from collections import Counter
    hole_counts = [len(s["holes_with_area"]) for s in raw_sections]
    dominant_hole_count = Counter(hole_counts).most_common(1)[0][0]

    # Verify every section can provide dominant_hole_count
    can_satisfy_dominant = all(len(s["holes_with_area"]) >= dominant_hole_count for s in raw_sections)
    target_hole_count = dominant_hole_count if can_satisfy_dominant else 0

    sections = []
    for s in raw_sections:
        kept_holes = [h[1] for h in s["holes_with_area"][:target_hole_count]] if target_hole_count > 0 else []
        sections.append({
            "z": s["z"],
            "outline": s["outline"],
            "holes": kept_holes,
        })

    # Sort sections strictly monotonically ascending along the loft axis
    sections.sort(key=lambda s: float(s["z"]))

    # Cyclically align adjacent section contours (both outlines and holes) to prevent twists / inversions
    align_section_contours(sections)

    solid_loft = SolidLoft(
        sections=sections,
        axis_index=axis,
        op="join" if mesh.volume > 0 else "base",
        taper_hint_deg=analysis.get("taper_angle_deg", 0.0),
    )

    grp = Group(
        name=name,
        op="join",
        features=[solid_loft],
        confidence=min(0.96, 0.70 + 0.4 * float(analysis.get("area_cv", 0.3))),
        note=f"Smooth solid loft across {len(sections)} keyframe sections (axis {'XYZ'[axis]}, area cv {analysis['area_cv']:.2f})"
    )

    # Check if the section contour is already a full closed 360° ring around the symmetry center
    # (e.g. centroid or pattern center is enclosed inside the central hole or polygon bounds).
    # If the loft already builds the entire 360° body, patterning it 6x across 360° would
    # create duplicate overlapping solids directly on top of each other!
    is_closed_360_ring = False
    if symmetry_info:
        from shapely.geometry import Point
        center_pt = Point(symmetry_info["cx"], symmetry_info["cy"])
        for s in raw_sections:
            poly = s["poly"]
            if poly.contains(center_pt) or any(Polygon(ring).contains(center_pt) for ring in poly.interiors):
                is_closed_360_ring = True
                break

    if symmetry_info and symmetry_info["score"] >= 0.88 and not is_closed_360_ring:
        grp.pattern = {
            "type": "circular",
            "count": symmetry_info["count"],
            "cx": symmetry_info["cx"],
            "cy": symmetry_info["cy"]
        }
        grp.note += f" | Circular pattern ({symmetry_info['count']}x, score {symmetry_info['score']:.2f})"

    return grp
