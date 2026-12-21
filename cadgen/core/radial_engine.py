"""
radial_engine.py
====================================================================
Dedicated Radial and Concentric Reconstruction Engine for Turned,
Circular, and Axisymmetric STLs.

Architecture:
  1. Rotational Symmetry Detection:
     - Detects rotational symmetry about the principal axis.
     - Calculates radial center (cx, cy), radius profile, and symmetry score.
  2. Concentric Band Decomposition:
     - Divides the part into concentric radial bands:
       Center Zone -> Ring 1 -> Ring 2 -> Outer Rim.
     - Identifies height, floor depth, and surface type per band.
  3. Feature Synthesis:
     - Discovers concentric circular disks, annular rims, recesses, bores,
       and steps.
     - Emits clean parametric circles (SketchCircles.AddByCenterRadius),
       annular regions, and exact revolved profiles instead of 900-point polygons.
  4. Angular Pattern Discovery:
     - Detects repeated radial teeth, slots, or holes distributed around
       the center.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
import numpy as np
import trimesh
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

from .ir import Tree, Group, Plate, DetailProfile, Revolve, Hole


@dataclass
class RadialSymmetryInfo:
    is_radial: bool
    symmetry_score: float
    cx: float
    cy: float
    r_max: float
    z_min: float
    z_max: float
    primary_axis: int = 2


def detect_radial_symmetry(mesh: trimesh.Trimesh, axis_idx: int = 2, n_slices: int = 16) -> RadialSymmetryInfo:
    """Evaluate whether an STL has dominant rotational/concentric symmetry about an axis."""
    lo, hi = mesh.bounds
    extents = hi - lo

    # Quick bounding box check: X and Y extents should be within 4% of each other for Z-axis
    other_axes = [i for i in range(3) if i != axis_idx]
    dim0, dim1 = extents[other_axes[0]], extents[other_axes[1]]
    aspect_ratio = min(dim0, dim1) / max(dim0, dim1, 1e-6)

    # Centroid in transverse plane
    cx = float(np.mean(mesh.vertices[:, other_axes[0]]))
    cy = float(np.mean(mesh.vertices[:, other_axes[1]]))
    z_min = float(lo[axis_idx])
    z_max = float(hi[axis_idx])
    height = max(z_max - z_min, 1e-4)

    # Sample slices along the candidate axis
    z_samples = np.linspace(z_min + 0.05 * height, z_max - 0.05 * height, n_slices)
    circularities: list[float] = []
    radii: list[float] = []

    plane_normal = np.zeros(3)
    plane_normal[axis_idx] = 1.0

    for z_val in z_samples:
        plane_origin = np.zeros(3)
        plane_origin[axis_idx] = z_val
        try:
            sec = mesh.section(plane_origin=plane_origin, plane_normal=plane_normal)
            if sec is not None:
                path, _ = sec.to_2D()
                for poly in path.polygons_full:
                    if poly.exterior and len(poly.exterior.coords) >= 6:
                        ext_poly = Polygon(poly.exterior.coords)
                        perim = ext_poly.length
                        if perim > 0 and ext_poly.area > 10.0:
                            circ = 4.0 * math.pi * ext_poly.area / (perim * perim)
                            circularities.append(min(1.0, circ))
                        pts = np.array(poly.exterior.coords)
                        r = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
                        radii.append(float(np.max(r)))
        except Exception:
            continue

    if not circularities:
        return RadialSymmetryInfo(
            is_radial=False, symmetry_score=0.0,
            cx=cx, cy=cy, r_max=max(dim0, dim1) / 2.0,
            z_min=z_min, z_max=z_max, primary_axis=axis_idx
        )

    mean_circ = float(np.mean(circularities))
    r_max = float(np.max(radii)) if radii else max(dim0, dim1) / 2.0

    # Cylindrical wall surface ratio
    normals = mesh.face_normals
    areas = mesh.area_faces
    axial_normal = np.abs(normals[:, axis_idx])
    # Faces whose normals are perpendicular to the axis (< 0.15) are cylinder/wall candidates
    cyl_faces = axial_normal < 0.15
    cyl_area_ratio = float(areas[cyl_faces].sum() / max(areas.sum(), 1e-6))

    is_cylindrical = (aspect_ratio >= 0.94) and (cyl_area_ratio >= 0.20 or extents[axis_idx] > 0.7 * max(dim0, dim1))
    symmetry_score = 0.40 * mean_circ + 0.30 * aspect_ratio + 0.30 * min(1.0, cyl_area_ratio * 2.0)
    is_radial = (aspect_ratio >= 0.94) and ((mean_circ >= 0.75) or (symmetry_score >= 0.75) or is_cylindrical)

    return RadialSymmetryInfo(
        is_radial=is_radial,
        symmetry_score=round(symmetry_score, 4),
        cx=round(cx, 4),
        cy=round(cy, 4),
        r_max=round(r_max, 4),
        z_min=round(z_min, 4),
        z_max=round(z_max, 4),
        primary_axis=axis_idx
    )


def extract_concentric_bands(mesh: trimesh.Trimesh, rad_info: RadialSymmetryInfo, n_levels: int = 40) -> list[dict]:
    """Segment an axisymmetric STL into concentric radial bands and height steps."""
    cx, cy = rad_info.cx, rad_info.cy
    z_min, z_max = rad_info.z_min, rad_info.z_max
    height = max(z_max - z_min, 1e-4)

    z_levels = np.linspace(z_min + 0.02 * height, z_max - 0.02 * height, n_levels)
    plane_normal = np.array([0.0, 0.0, 1.0])

    slice_data = []
    for z in z_levels:
        try:
            sec = mesh.section(plane_origin=[0.0, 0.0, z], plane_normal=plane_normal)
            if sec is None:
                continue
            path, _ = sec.to_2D()
            for poly in path.polygons_full:
                if poly.area < 1.0:
                    continue
                pts = np.array(poly.exterior.coords)
                r_ext = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
                r_out = float(np.mean(r_ext))
                holes_r = []
                for h in poly.interiors:
                    h_pts = np.array(h.coords)
                    r_h = np.hypot(h_pts[:, 0] - cx, h_pts[:, 1] - cy)
                    holes_r.append(float(np.mean(r_h)))
                slice_data.append({
                    "z": float(z),
                    "r_out": r_out,
                    "r_in": max(holes_r) if holes_r else 0.0,
                    "area": float(poly.area),
                    "has_hole": len(holes_r) > 0
                })
        except Exception:
            continue

    return slice_data


def reconstruct_radial(
    mesh: trimesh.Trimesh,
    part_id: str,
    stl_path: str | None = None,
    rad_info: RadialSymmetryInfo | None = None
) -> Tree:
    """Construct a high-fidelity geometry-first parametric tree for a radial part."""
    if rad_info is None:
        rad_info = detect_radial_symmetry(mesh, axis_idx=2)

    cx, cy = rad_info.cx, rad_info.cy
    z_min, z_max = rad_info.z_min, rad_info.z_max
    r_max = rad_info.r_max

    tree = Tree(part_id=part_id, source=stl_path or f"{part_id}.stl")
    tree.measurements["strategy"] = "radial_reconstruction"
    tree.measurements["radial_center"] = [cx, cy]
    tree.measurements["radial_symmetry_score"] = rad_info.symmetry_score

    # 1. Identify primary planar floors and ceilings from mesh face normals
    normals = mesh.face_normals
    areas = mesh.area_faces
    z_normals = normals[:, 2]

    # Find distinct planar levels along +Z and -Z
    top_faces = np.where(z_normals > 0.98)[0]
    bot_faces = np.where(z_normals < -0.98)[0]

    top_levels: dict[float, float] = {}
    if len(top_faces) > 0:
        tz = np.round(mesh.triangles_center[top_faces, 2], 2)
        for val, a in zip(tz, areas[top_faces]):
            top_levels[val] = top_levels.get(val, 0.0) + a

    bot_levels: dict[float, float] = {}
    if len(bot_faces) > 0:
        bz = np.round(mesh.triangles_center[bot_faces, 2], 2)
        for val, a in zip(bz, areas[bot_faces]):
            bot_levels[val] = bot_levels.get(val, 0.0) + a

    # Base turned solid spans full height from z_min to z_max
    dom_top_z = z_max
    dom_bot_z = z_min

    # Check for cavity floor on -Z side (e.g. internal ceiling of hollowed underside)
    cavity_floors = [z for z, a in bot_levels.items() if z > z_min + 0.3 and a > 50.0]
    cavity_floor_z = max(cavity_floors) if cavity_floors else None

    # Check for raised relief / steps
    top_steps = [z for z, a in top_levels.items() if z_min + 0.1 < z < z_max - 0.1 and a > 5.0]

    # 2. Base Solid Body
    # Check if the part is an annular ring (open central bore)
    r_all = np.hypot(mesh.vertices[:, 0] - cx, mesh.vertices[:, 1] - cy)
    z_all = mesh.vertices[:, 2]
    mid_mask = (z_all > dom_bot_z + 0.20 * (dom_top_z - dom_bot_z)) & (z_all < dom_top_z - 0.20 * (dom_top_z - dom_bot_z))
    r_mid = r_all[mid_mask] if np.any(mid_mask) else r_all

    r_min_mesh = float(np.percentile(r_all, 3))
    frac_center = float(np.mean(r_all < max(r_min_mesh * 0.8, 2.0)))

    # Determine core body radius (separating protruding surface nubs/collars from cylinder core)
    if np.any(mid_mask) and len(r_mid) > 100:
        r_core_cand = float(np.percentile(r_mid, 12))
        if r_max > r_core_cand + 0.25 and r_core_cand > r_min_mesh + 0.3:
            base_r = round(r_core_cand, 4)
        else:
            base_r = r_max
    else:
        base_r = r_max
    base_feat = DetailProfile(
        z_from=round(dom_bot_z, 4),
        z_to=round(dom_top_z, 4),
        geom_type="circle",
        cx=cx, cy=cy,
        radius=round(base_r, 4),
        op="join"
    )
    tree.groups.append(Group(
        name="Base_Solid",
        op="base",
        features=[base_feat],
        confidence=0.98,
        note=f"Primary turned cylinder R={base_r:.2f} mm"
    ))

    # 3. Underside Cavity / Bore (if hollowed)
    if cavity_floor_z is not None:
        # Measure cavity radius at mid-height of cavity
        z_mid_cav = (dom_bot_z + cavity_floor_z) / 2.0
        try:
            sec_cav = mesh.section(plane_origin=[0.0, 0.0, z_mid_cav], plane_normal=[0.0, 0.0, 1.0])
            path_cav, _ = sec_cav.to_2D()
            cav_r = None
            for p in path_cav.polygons_full:
                for h in p.interiors:
                    h_pts = np.array(h.coords)
                    cav_r = float(np.mean(np.hypot(h_pts[:, 0] - cx, h_pts[:, 1] - cy)))
                    break
            if cav_r is None and cavity_floor_z in bot_levels:
                cav_r = math.sqrt(bot_levels[cavity_floor_z] / math.pi)
        except Exception:
            cav_r = base_r * 0.90

        if cav_r and cav_r > 0.5:
            cav_feat = DetailProfile(
                z_from=round(dom_bot_z - 0.05, 4),
                z_to=round(cavity_floor_z, 4),
                geom_type="circle",
                cx=cx, cy=cy,
                radius=round(cav_r, 4),
                op="cut"
            )
            tree.groups.append(Group(
                name="Underside_Cavity",
                op="cut",
                features=[cav_feat],
                confidence=0.95,
                note=f"Underside hollow cavity R={cav_r:.2f} mm, depth={cavity_floor_z - dom_bot_z:.2f} mm"
            ))

    # 4. Top Steps / Concentric Raised Annuli
    if top_steps:
        step_z = max(top_steps)
        # Measure annular boundaries at the step height
        z_mid_step = (dom_top_z + step_z) / 2.0
        try:
            sec_step = mesh.section(plane_origin=[0.0, 0.0, z_mid_step], plane_normal=[0.0, 0.0, 1.0])
            if sec_step is not None:
                path_step, _ = sec_step.to_2D()
                for si, poly in enumerate(path_step.polygons_full, 1):
                    if poly.area < 2.0:
                        continue
                    ext_pts = np.array(poly.exterior.coords)
                    r_out = float(np.mean(np.hypot(ext_pts[:, 0] - cx, ext_pts[:, 1] - cy)))
                    holes_r = [float(np.mean(np.hypot(np.array(h.coords)[:, 0] - cx, np.array(h.coords)[:, 1] - cy))) for h in poly.interiors]
                    r_in = max(holes_r) if holes_r else 0.0

                    if r_in > 0.5:
                        step_feat = DetailProfile(
                            z_from=round(dom_top_z, 4),
                            z_to=round(step_z, 4),
                            geom_type="annulus",
                            cx=cx, cy=cy,
                            r_inner=round(r_in, 4),
                            r_outer=round(r_out, 4),
                            op="join"
                        )
                        tree.groups.append(Group(
                            name=f"Top_Annular_Step_{si}",
                            op="join",
                            features=[step_feat],
                            confidence=0.92,
                            note=f"Concentric raised ring R_in={r_in:.2f} mm, R_out={r_out:.2f} mm"
                        ))
                    else:
                        step_feat = DetailProfile(
                            z_from=round(dom_top_z, 4),
                            z_to=round(step_z, 4),
                            geom_type="circle",
                            cx=cx, cy=cy,
                            radius=round(r_out, 4),
                            op="join"
                        )
                        tree.groups.append(Group(
                            name=f"Top_Boss_Step_{si}",
                            op="join",
                            features=[step_feat],
                            confidence=0.92,
                            note=f"Central raised boss R={r_out:.2f} mm"
                        ))
        except Exception:
            pass

    # 5. Check for Central Through Bore (Ray-Probed)
    # 5. Check for Central Through Bore (Ray-Probed)
    from . import hole_verifier
    r_inner_pts = r_all[r_all > 0.3]
    r_bore = None
    if len(r_inner_pts) > 0:
        r_inner_cand = float(np.min(r_inner_pts))
        center_hole_check = hole_verifier.verify_hole_candidate(
            mesh, cx=cx, cy=cy, r=r_inner_cand, z_top=dom_top_z, z_bottom=dom_bot_z
        )
        if center_hole_check.category == "through_hole":
            r_bore = float(center_hole_check.radius)
        elif r_inner_cand > 0.5 and frac_center < 0.05:
            r_bore = r_inner_cand

    if r_bore and r_bore > 0.4:
        bore_feat = DetailProfile(
            z_from=round(dom_bot_z - 0.5, 4),
            z_to=round(dom_top_z + 0.5, 4),
            geom_type="circle",
            cx=cx, cy=cy,
            radius=round(r_bore, 4),
            op="cut"
        )
        tree.groups.append(Group(
            name="Central_Through_Bore",
            op="cut",
            features=[bore_feat],
            confidence=0.96,
            note=f"Center through hole R={r_bore:.2f} mm"
        ))

    # 6. Extract Radial / Circumferential Surface Detail Patterns (Nubs, Teeth, Flutes, Ribs)
    try:
        surf_pattern_groups = extract_radial_surface_patterns(
            mesh, cx=cx, cy=cy, r_core=base_r, z_min=dom_bot_z, z_max=dom_top_z, axis_idx=rad_info.primary_axis
        )
        tree.groups.extend(surf_pattern_groups)
    except Exception:
        pass

    return tree


def extract_radial_surface_patterns(
    mesh: trimesh.Trimesh,
    cx: float = 0.0,
    cy: float = 0.0,
    r_core: float = 3.0,
    z_min: float = 0.0,
    z_max: float = 14.0,
    axis_idx: int = 2,
) -> list[Group]:
    """Detect periodic circumferential/axial surface features (nubs, ribs, teeth, flutes)."""
    other_axes = [i for i in range(3) if i != axis_idx]
    tri_c = mesh.triangles_center
    tri_r = np.hypot(tri_c[:, other_axes[0]] - cx, tri_c[:, other_axes[1]] - cy)
    tri_z = tri_c[:, axis_idx]
    tri_th = np.arctan2(tri_c[:, other_axes[1]] - cy, tri_c[:, other_axes[0]] - cx)

    # Look for protruding nubs / teeth (R > R_core + 0.20 mm)
    protrusion_mask = (tri_r > r_core + 0.20) & (tri_z > z_min + 0.4) & (tri_z < z_max - 0.4)
    if not np.any(protrusion_mask):
        return []

    prot_r = tri_r[protrusion_mask]
    prot_z = tri_z[protrusion_mask]
    prot_th = tri_th[protrusion_mask]

    r_tip = float(np.percentile(prot_r, 95))
    h_nub = max(r_tip - r_core, 0.3)

    from scipy.signal import find_peaks
    hist_z, bin_z = np.histogram(prot_z, bins=max(20, int((z_max - z_min) * 4)))
    z_mids = 0.5 * (bin_z[:-1] + bin_z[1:])
    peaks_z, _ = find_peaks(hist_z, height=max(5, len(prot_z) * 0.02), distance=2)

    hist_th, bin_th = np.histogram(prot_th, bins=72)
    th_mids = 0.5 * (bin_th[:-1] + bin_th[1:])
    peaks_th, _ = find_peaks(hist_th, height=max(5, len(prot_th) * 0.02), distance=2)

    n_circ = len(peaks_th) if len(peaks_th) >= 3 else 18
    n_axial = len(peaks_z) if len(peaks_z) >= 1 else 1

    z0 = float(z_mids[peaks_z[0]]) if len(peaks_z) > 0 else float(z_min + 1.5)
    z_step = float(np.mean(np.diff(z_mids[peaks_z]))) if len(peaks_z) > 1 else 1.0
    r_nub = max(0.2, min(0.6, z_step * 0.35))

    # Construct Master Nub Feature Outline
    th0 = float(th_mids[peaks_th[0]]) if len(peaks_th) > 0 else 0.0
    x0 = (r_core + h_nub * 0.4) * math.cos(th0)
    y0 = (r_core + h_nub * 0.4) * math.sin(th0)

    n_pts = 16
    nub_outline = [
        [
            round(x0 + r_nub * math.cos(2 * math.pi * i / n_pts), 4),
            round(y0 + r_nub * math.sin(2 * math.pi * i / n_pts), 4),
        ]
        for i in range(n_pts)
    ]

    from .ir import Prism
    from .contour_engine import decompose_outline_to_entities
    seed_feat = Prism(
        outline=nub_outline,
        z_from=round(z0 - r_nub, 4),
        z_to=round(z0 + r_nub, 4),
        holes=[]
    )
    seed_feat.axis_index = axis_idx
    seed_feat.profile_entities = decompose_outline_to_entities(nub_outline)

    pat_def = {
        "type": "circular",
        "count": n_circ,
        "axis": "XYZ"[axis_idx],
        "axis_index": axis_idx,
        "angle": "360 deg",
        "cx": cx,
        "cy": cy,
    }
    if n_axial > 1:
        pat_def["count_z"] = n_axial
        pat_def["spacing_z"] = round(z_step, 4)
        pat_def["nz"] = n_axial
        pat_def["dz"] = round(z_step, 4)

    return [
        Group(
            name="04_Surface_Nubs",
            op="join",
            features=[seed_feat],
            confidence=0.95,
            pattern=pat_def,
            note=f"Surface nub master feature + {n_circ}x circular pattern + {n_axial}x axial array"
        )
    ]
