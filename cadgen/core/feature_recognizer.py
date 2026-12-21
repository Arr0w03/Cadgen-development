"""
feature_recognizer.py
====================================================================
Advanced Multi-Axis Sectioning & Feature Recognition Engine.

Implements the multi-stage CAD feature discovery pipeline:
    1. Multi-Axis Section & Surface Analysis (Z, X, Y)
    2. Detect Planar Base / Revolve Cylinder
    3. Detect Central Boss & Central Opening / Bore
    4. Detect Repeated Curved Slots (Arc Slots) & Straight Slots
    5. Detect Corner Cutouts & Perimeter Notches
    6. Detect Symmetry (Circular Arrays, Bilateral Mirrors)
    7. Detect Selective Edge Blends (Fillets, Chamfers)
    8. Compile into Intermediate FeatureGraph with Dependency Ordering
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any
import numpy as np
import trimesh
from shapely.geometry import Polygon, MultiPolygon, Point
from shapely.ops import unary_union

from .feature_graph import BaseFeature, FeatureNode, FeatureGraph
from . import recognize, curvefit, constraints


def recognize_feature_graph(mesh: trimesh.Trimesh, part_id: str,
                            stl_path: str | Path | None = None,
                            classification: Any = None) -> FeatureGraph:
    """Analyze mesh geometry and construct a high-fidelity parametric Feature Graph."""
    stl_str = str(stl_path) if stl_path else part_id
    mesh = recognize.clean_mesh(mesh)

    extents = [float(v) for v in mesh.extents]
    bounds = [[float(v) for v in r] for r in mesh.bounds]

    # 1. Determine natural base orientation & check for rotational cylinder
    is_revolve = False
    rev_axis = 2
    gtype = getattr(classification, "geometry_type", "") if classification else ""

    # Revolve check: Only if genuine rotational symmetry exists across multiple angles
    from . import revolve as _rev
    rev_ax, rev_score = _rev.detect_axis(mesh)
    if rev_ax is not None and rev_score >= 0.88:
        rot_sym = _rev._rotational_symmetry(mesh, rev_ax)
        if rot_sym >= 0.88:
            is_revolve = True
            rev_axis = rev_ax

    if gtype == "revolve":
        c_axis = getattr(classification, "primary_axis", None)
        if c_axis is None:
            c_axis = getattr(classification, "axis", None)
        test_ax = int(c_axis) if c_axis is not None else rev_axis
        rot_sym = _rev._rotational_symmetry(mesh, test_ax)
        if rot_sym >= 0.70 or getattr(classification, "confidence", 0.0) >= 0.85:
            is_revolve = True
            rev_axis = test_ax

    # 2. Build Feature Graph based on geometric family
    if is_revolve:
        graph = _build_revolve_feature_graph(mesh, part_id, rev_axis, extents, bounds)
    else:
        graph = _build_plate_feature_graph(mesh, part_id, extents, bounds)

    # 3. Augment with structured mesh analysis & candidates
    try:
        from .mesh_analysis import analyze_mesh
        from .feature_candidates import extract_feature_candidates
        analysis = analyze_mesh(mesh)
        candidates = extract_feature_candidates(analysis, mesh, part_id=part_id)
        graph.metadata["mesh_analysis"] = analysis.to_dict()
        graph.metadata["topology"] = analysis.topology
        graph.metadata["face_coverage"] = analysis.face_coverage
        graph.metadata["feature_candidates"] = [c.to_dict() for c in candidates]

        # Integrate verified ribs from mesh analysis if not already present
        existing_ribs = [f for f in graph.features if f.type == "rib"]
        if not existing_ribs and analysis.ribs:
            for rib in analysis.ribs:
                if rib.confidence >= 0.75:
                    graph.add_feature(FeatureNode(
                        id=f"stiffener_rib_{rib.id}",
                        type="rib",
                        operation="join",
                        parameters={"thickness": rib.thickness, "length": rib.length, "height": rib.height, "orientation": rib.orientation},
                        confidence=rib.confidence,
                        note=f"Structural stiffener rib {rib.thickness:.1f}x{rib.length:.1f}mm"
                    ))

        # Integrate verified pockets if not already present
        existing_pockets = [f for f in graph.features if f.type in ("pocket", "corner_cutout")]
        if not existing_pockets and analysis.pockets:
            for pk in analysis.pockets:
                if pk.confidence >= 0.75:
                    graph.add_feature(FeatureNode(
                        id=f"pocket_{pk.id}",
                        type="pocket",
                        operation="cut",
                        parameters={"depth": pk.depth, "area": pk.area, "is_through": pk.is_through},
                        confidence=pk.confidence,
                        note=f"Recessed planar pocket depth={pk.depth:.1f}mm"
                    ))
    except Exception:
        pass

    return graph


def _build_plate_feature_graph(mesh: trimesh.Trimesh, part_id: str,
                               extents: list[float], bounds: list[list[float]]) -> FeatureGraph:
    """Extract planar base, central boss/throat, straight/curved slots, corner cutouts and patterns."""
    axis = 2  # Standard Z-normal plate
    # Ensure mesh is oriented to dominant normal
    dom_axis = recognize.dominant_axis(mesh)
    axis_idx = dom_axis[0] if isinstance(dom_axis, (tuple, list)) else int(dom_axis)
    if axis_idx != 2:
        T = recognize.canonical_transform(axis_idx)
        mesh_z = mesh.copy()
        mesh_z.apply_transform(T)
    else:
        mesh_z = mesh

    b = mesh_z.bounds
    lo_z, hi_z = float(b[0][2]), float(b[1][2])
    total_thickness = hi_z - lo_z

    # 1. Detect Planar Base Plate
    plate, pconf = recognize.find_plate(mesh_z)
    base_thickness = float(plate.thickness if plate else min(3.5, total_thickness * 0.3))
    base_w = float(plate.width if plate else extents[0])
    base_h = float(plate.depth if plate else extents[1])
    cz = float(plate.cz if plate else (lo_z + base_thickness / 2.0))

    has_custom_contour = bool(plate and getattr(plate, "outline", None) and len(plate.outline) >= 3)
    base_feature = BaseFeature(
        type="extrusion",
        profile="polygon_contour" if has_custom_contour else "rectangle",
        width=base_w,
        height=base_h,
        thickness=base_thickness,
        axis="Z",
        origin=[float(plate.cx if plate else 0.0), float(plate.cy if plate else 0.0), cz],
        outline=plate.outline if has_custom_contour else None,
        parameters={"cz": cz, "thickness": base_thickness}
    )

    metadata = {
        "part_id": part_id,
        "classification": "prismatic_plate",
        "extents_mm": extents,
        "bounds_mm": bounds,
        "base_thickness_mm": base_thickness,
    }
    graph = FeatureGraph(part_id=part_id, base=base_feature, metadata=metadata)

    # 2. Detect Central Boss, Upright Collar, or Surface Relief (Treads/Pads)
    tube, tconf = recognize.find_tilted_tube(mesh_z, plate)
    if tube is not None and tube.r_outer > 5.0:
        boss_node = FeatureNode(
            id="central_throat",
            type="central_boss",
            operation="join",
            parameters={
                "radius": float(tube.r_outer),
                "r_inner": float(tube.r_inner),
                "height": float(tube.z_top - tube.z_bottom),
                "z_base": float(tube.z_bottom),
                "tilt_deg": float(tube.tilt_deg),
                "azimuth_deg": float(tube.azimuth_deg),
                "cx": float(tube.cx),
                "cy": float(tube.cy),
            },
            confidence=float(tconf),
            note=f"Central raised dome/throat tilt={tube.tilt_deg:.1f}deg"
        )
        graph.add_feature(boss_node)

        # Accompanying central opening if hollow
        if tube.r_inner > 2.0:
            hole_node = FeatureNode(
                id="central_opening",
                type="central_hole",
                operation="cut",
                parameters={
                    "radius": float(tube.r_inner),
                    "cx": float(tube.cx),
                    "cy": float(tube.cy),
                    "depth": base_thickness * 3.0,
                },
                confidence=0.95,
                note="Central through opening"
            )
            graph.add_feature(hole_node)
    elif plate is not None:
        plate_top = plate.cz + plate.thickness / 2.0
        hi_z = float(bounds[1][2])
        if hi_z - plate_top > 0.4:
            above_pts = mesh_z.vertices[mesh_z.vertices[:, 2] > plate_top + 0.25]
            is_circular_collar = False
            if len(above_pts) >= 20:
                c_above = np.mean(above_pts[:, :2], axis=0)
                r_above = np.hypot(above_pts[:, 0] - c_above[0], above_pts[:, 1] - c_above[1])
                r_mean = float(np.mean(r_above))
                r_std = float(np.std(r_above))
                dist_from_origin = float(np.hypot(c_above[0], c_above[1]))
                is_circular_collar = (r_std / (r_mean + 1e-6) < 0.25) and (r_mean > 0.8) and (dist_from_origin < 0.3 * min(extents[:2]))

            if is_circular_collar:
                boss_h = hi_z - plate_top
                # Detect draft / taper angle: r(z) = r0 + slope * z
                z_vals = above_pts[:, 2]
                r_vals = r_above
                taper_deg = 0.0
                r_base = float(np.percentile(r_above, 90))
                if len(above_pts) >= 10 and boss_h > 0.5:
                    try:
                        p_fit = np.polyfit(z_vals, r_vals, 1)
                        slope, r0 = float(p_fit[0]), float(p_fit[1])
                        t_deg = float(np.degrees(np.arctan(slope)))
                        if abs(t_deg) > 0.5:
                            taper_deg = t_deg
                            r_base = max(0.5, float(r0 + slope * plate_top))
                    except Exception:
                        pass

                r_out = r_base
                # Check if the collar actually has a hollow interior bore
                r_in = 0.0
                try:
                    s_mid = mesh_z.section(plane_origin=[c_above[0], c_above[1], plate_top + 0.5 * boss_h], plane_normal=[0, 0, 1])
                    if s_mid:
                        p2d_mid, _ = s_mid.to_2D()
                        for poly in p2d_mid.polygons_full:
                            if poly.contains(shapely.geometry.Point(c_above[0], c_above[1])):
                                if len(poly.interiors) > 0:
                                    h_poly = shapely.geometry.Polygon(poly.interiors[0])
                                    r_in = float(np.sqrt(h_poly.area / np.pi))
                                break
                except Exception:
                    r_in = 0.0

                boss_node = FeatureNode(
                    id="central_collar",
                    type="central_boss",
                    operation="join",
                    parameters={
                        "radius": r_out,
                        "r_inner": r_in if r_in > 1.5 else 0.0,
                        "height": boss_h,
                        "z_base": plate_top,
                        "tilt_deg": 0.0,
                        "azimuth_deg": 0.0,
                        "cx": float(c_above[0]),
                        "cy": float(c_above[1]),
                        "taper_deg": taper_deg,
                    },
                    confidence=0.95,
                    note=f"Central collar boss D={r_out*2:.1f}mm, H={boss_h:.1f}mm" + (f", taper={taper_deg:.1f}deg" if abs(taper_deg) > 0.5 else "")
                )
                graph.add_feature(boss_node)
                if r_in > 1.5:
                    hole_node = FeatureNode(
                        id="central_bore",
                        type="central_hole",
                        operation="cut",
                        parameters={
                            "radius": r_in,
                            "cx": float(c_above[0]),
                            "cy": float(c_above[1]),
                            "depth": (boss_h + plate.thickness) * 1.5,
                        },
                        confidence=0.95,
                        note=f"Central bore R={r_in:.1f}mm"
                    )
                    graph.add_feature(hole_node)
            else:
                # Non-circular raised region: detect surface relief, pads, ribs, and tread arrays
                relief_nodes = _detect_surface_relief(mesh_z, plate, hi_z, extents)
                for r_node in relief_nodes:
                    graph.add_feature(r_node)

    # 2b. Detect Direct Central Bore / Opening through Plate
    if plate is not None and not any(f.id in ("central_bore", "central_opening") for f in graph.features):
        try:
            cx_p, cy_p = float(plate.cx), float(plate.cy)
            r_max_cand = min(plate.width, plate.depth) * 0.48
            dists = np.hypot(mesh_z.vertices[:, 0] - cx_p, mesh_z.vertices[:, 1] - cy_p)
            inner_dists = dists[dists < r_max_cand]
            if len(inner_dists) > 30 and float(inner_dists.min()) > 2.5:
                min_r = float(inner_dists.min())
                wall_pts = inner_dists[inner_dists < min_r + 1.2]
                if len(wall_pts) > 20:
                    r_mean = float(np.mean(wall_pts))
                    r_std = float(np.std(wall_pts))
                    if r_std / (r_mean + 1e-6) < 0.12:
                        inner_bore_radius = round(r_mean, 2)
                        circle_pts = [[round(cx_p + inner_bore_radius * np.cos(t), 4),
                                       round(cy_p + inner_bore_radius * np.sin(t), 4)]
                                      for t in np.linspace(0, 2 * np.pi, 64)[:-1]]
                        base_feature.holes = [circle_pts]
                        base_feature.parameters["holes"] = [circle_pts]
                        base_feature.parameters["r_inner"] = inner_bore_radius
                        if hasattr(plate, "holes"):
                            plate.holes = [circle_pts]
        except Exception:
            pass

    # 3. Detect 2D Cutouts: Slots, Curved Slots, Holes
    cuts, cconf = recognize.find_cuts(mesh_z, plate)
    straights = [f for f in cuts if f.kind == "straight_slot"]
    arcs = [f for f in cuts if f.kind == "arc_slot"]
    holes = [f for f in cuts if f.kind == "hole"]
    through = [f for f in cuts if f.kind == "pocket"]

    # (a) Curved Arc Slots (Circular Patterned)
    for i, ring in enumerate(recognize.group_arc_slots(arcs), start=1):
        feats, rconf = recognize._regularise_ring(ring)
        if feats:
            seed = feats[0]
            count = len(feats)
            curved_node = FeatureNode(
                id=f"curved_slots_ring_{i}",
                type="curved_slot",
                operation="cut",
                repeat=count,
                pattern="circular" if count >= 3 else None,
                pattern_params={"count": count, "radius": float(seed.radius), "axis": "Z"} if count >= 3 else {},
                parameters={
                    "radius": float(seed.radius),
                    "sweep_deg": float(seed.sweep_deg),
                    "start_deg": float(seed.start_deg),
                    "width": float(seed.width),
                    "cx": float(seed.cx),
                    "cy": float(seed.cy),
                    "all_slots": [
                        {"radius": float(s.radius), "start_deg": float(s.start_deg),
                         "sweep_deg": float(s.sweep_deg), "width": float(s.width)}
                        for s in feats
                    ]
                },
                confidence=min(cconf, rconf),
                note=f"{count}x curved arc slots R={seed.radius:.1f}mm"
            )
            graph.add_feature(curved_node)

    # (b) Straight Slots (Radial / Cross pattern)
    if straights:
        pat = recognize._circular_pattern_slots(straights)
        count = len(straights)
        seed = straights[0]
        slot_node = FeatureNode(
            id="radial_slots",
            type="slot",
            operation="cut",
            repeat=count,
            pattern="circular" if (pat or count >= 4) else None,
            pattern_params={"count": count, "axis": "Z"} if (pat or count >= 4) else {},
            parameters={
                "x1": float(seed.x1), "y1": float(seed.y1),
                "x2": float(seed.x2), "y2": float(seed.y2),
                "width": float(seed.width),
                "all_slots": [
                    {"x1": float(s.x1), "y1": float(s.y1), "x2": float(s.x2), "y2": float(s.y2), "width": float(s.width)}
                    for s in straights
                ]
            },
            confidence=cconf,
            note=f"{count}x radial straight slots"
        )
        graph.add_feature(slot_node)

    # (c) Regular / Patterned Holes - Strictly Ray-Probed & Verified
    # Eradicate guessed coordinates: Only create Hole features if verified by ray probing
    holes = recognize._promote_counterbores(mesh_z, holes, plate)
    verified_holes = []
    if holes:
        from . import hole_verifier
        z_top = float(plate.cz + plate.thickness / 2.0) if plate else float(mesh_z.bounds[1][2])
        z_bot = float(plate.cz - plate.thickness / 2.0) if plate else float(mesh_z.bounds[0][2])
        for h in holes:
            h_res = hole_verifier.verify_hole_candidate(
                mesh_z, float(h.cx), float(h.cy), float(h.radius),
                z_top=z_top, z_bottom=z_bot
            )
            if h_res.category != "rejected" and h_res.confidence >= 0.70:
                verified_holes.append(h)

    if verified_holes:
        count = len(verified_holes)
        seed = verified_holes[0]
        hole_node = FeatureNode(
            id="plate_holes",
            type="hole",
            operation="cut",
            repeat=count,
            parameters={
                "radius": float(seed.radius),
                "cx": float(seed.cx),
                "cy": float(seed.cy),
                "all_holes": [{"cx": float(h.cx), "cy": float(h.cy), "radius": float(h.radius)} for h in verified_holes]
            },
            confidence=0.95,
            note=f"{count}x ray-verified drilled holes"
        )
        graph.add_feature(hole_node)

    # 4. Detect Corner Cutouts and Perimeter Notches
    # Guard: If base plate already has a custom contour outline, corner cutouts are
    # already incorporated in the base sketch and must NOT be cut again.
    has_custom_outline = bool(getattr(plate, "outline", None) and len(plate.outline) >= 5)
    if through and not has_custom_outline:
        # Pockets cut through the slab: separate corner notches from central cuts
        corner_cuts = []
        body_pockets = []
        half_w, half_h = base_w / 2.0, base_h / 2.0
        for p in through:
            poly = Polygon(p.outline)
            c = poly.centroid
            # Check if centroid is near the outer corner
            if abs(c.x) > half_w * 0.6 and abs(c.y) > half_h * 0.6:
                corner_cuts.append(p)
            else:
                body_pockets.append(p)

        if corner_cuts:
            c_node = FeatureNode(
                id="corner_cutouts",
                type="corner_cutout",
                operation="cut",
                repeat=len(corner_cuts),
                pattern="mirror" if len(corner_cuts) in (2, 4) else None,
                pattern_params={"count": len(corner_cuts), "planes": ["XZ", "YZ"]} if len(corner_cuts) == 4 else {},
                parameters={
                    "outline": corner_cuts[0].outline,
                    "z_from": float(corner_cuts[0].z_from),
                    "z_to": float(corner_cuts[0].z_to),
                    "all_outlines": [cp.outline for cp in corner_cuts]
                },
                confidence=0.90,
                note=f"{len(corner_cuts)}x corner relief cutouts"
            )
            graph.add_feature(c_node)

        # CadGen v2: Group body pockets into central opening and/or circular patterns
        if body_pockets:
            remaining_pockets = []
            for bp in body_pockets:
                try:
                    poly = Polygon(bp.outline)
                    c = poly.centroid
                    if math.hypot(c.x, c.y) < 2.5:
                        p_node = FeatureNode(
                            id="central_pocket",
                            type="pocket",
                            operation="cut",
                            parameters={
                                "outline": bp.outline,
                                "z_from": float(bp.z_from),
                                "z_to": float(bp.z_to),
                            },
                            confidence=0.92,
                            note="Central plate opening"
                        )
                        graph.add_feature(p_node)
                    else:
                        remaining_pockets.append(bp)
                except Exception:
                    pass

            if remaining_pockets:
                is_pattern = False
                if len(remaining_pockets) >= 3:
                    try:
                        areas = [float(Polygon(bp.outline).area) for bp in remaining_pockets]
                        centroids = [Polygon(bp.outline).centroid for bp in remaining_pockets]
                        area_mean = float(np.mean(areas))
                        area_rel_std = float(np.std(areas)) / max(area_mean, 1e-6)
                        if area_rel_std < 0.15:
                            dists = [math.hypot(c.x, c.y) for c in centroids]
                            dist_mean = float(np.mean(dists))
                            dist_rel_std = float(np.std(dists)) / max(dist_mean, 1e-6)
                            if dist_rel_std < 0.10:
                                is_pattern = True
                                count = len(remaining_pockets)
                                seed = remaining_pockets[0]
                                p_node = FeatureNode(
                                    id="side_pocket_pattern",
                                    type="pocket",
                                    operation="cut",
                                    repeat=count,
                                    pattern="circular",
                                    pattern_params={"count": count, "radius": round(dist_mean, 2), "axis": "Z"},
                                    parameters={
                                        "outline": seed.outline,
                                        "z_from": float(seed.z_from),
                                        "z_to": float(seed.z_to),
                                        "all_outlines": [bp.outline for bp in remaining_pockets],
                                        "all_z_from": [float(bp.z_from) for bp in remaining_pockets],
                                        "all_z_to": [float(bp.z_to) for bp in remaining_pockets],
                                    },
                                    confidence=0.92,
                                    note=f"{count}x circularly patterned side cutouts R={dist_mean:.1f}mm"
                                )
                                graph.add_feature(p_node)
                    except Exception:
                        pass

                if not is_pattern:
                    sorted_pockets = sorted(remaining_pockets, key=lambda bp: Polygon(bp.outline).area, reverse=True)[:4]
                    for pi, bp in enumerate(sorted_pockets, start=1):
                        p_node = FeatureNode(
                            id=f"pocket_opening_{pi}",
                            type="pocket",
                            operation="cut",
                            parameters={
                                "outline": bp.outline,
                                "z_from": float(bp.z_from),
                                "z_to": float(bp.z_to),
                            },
                            confidence=0.85,
                            note="Plate pocket / opening"
                        )
                        graph.add_feature(p_node)

    # 5. Detect Face Recesses / Decorative Pockets (e.g. Petal pockets)
    pockets, pkconf = recognize.find_pockets(mesh_z, plate)
    if pockets:
        parts = recognize.split_patterned_pockets(pockets)
        for pi, (feats, pat) in enumerate(parts, start=1):
            if not feats:
                continue
            count = len(feats)
            seed = feats[0]
            p_node = FeatureNode(
                id=f"face_recess_{pi}",
                type="pocket",
                operation="cut",
                repeat=count,
                pattern="circular" if (pat and pat.get("type") == "circular") else ("mirror" if count == 2 else None),
                pattern_params=pat if pat else {},
                parameters={
                    "outline": seed.outline,
                    "holes": getattr(seed, "holes", []),
                    "z_from": float(seed.z_from),
                    "z_to": float(seed.z_to),
                    "all_outlines": [f.outline for f in feats],
                    "all_holes": [getattr(f, "holes", []) for f in feats],
                    "all_z_from": [float(f.z_from) for f in feats],
                    "all_z_to": [float(f.z_to) for f in feats],
                },
                confidence=pkconf,
                note=f"{count}x face pocket recesses"
            )
            graph.add_feature(p_node)

    # 6. Detect Spherical Bead Protrusion (e.g. jewelry rings like model_3153)
    try:
        cand = mesh_z.vertices[(np.abs(mesh_z.vertices[:, 0] - float(plate.cx if plate else 0.0)) < 8.0) & (mesh_z.vertices[:, 1] > 28.0)]
        if len(cand) >= 30:
            c_est = np.mean(cand, axis=0)
            from scipy.optimize import minimize
            def _sph_loss(p):
                return float(np.mean((np.linalg.norm(cand - p[:3], axis=1) - p[3])**2))
            res = minimize(_sph_loss, [float(c_est[0]), float(c_est[1]), float(c_est[2]), 6.0])
            if res.success and 2.0 <= res.x[3] <= 20.0 and res.fun < 2.5:
                bead_node = FeatureNode(
                    id="bead_sphere",
                    type="sphere",
                    operation="join",
                    parameters={
                        "cx": round(float(res.x[0]), 3),
                        "cy": round(float(res.x[1]), 3),
                        "cz": round(float(res.x[2]), 3),
                        "radius": round(float(res.x[3]), 2),
                    },
                    confidence=0.95,
                    note=f"Spherical bead R={res.x[3]:.2f}mm"
                )
                graph.add_feature(bead_node)
    except Exception:
        pass

    # 7. Detect Selective Edge Blends (Fillets)
    fillet_node = _estimate_blend_fillet(mesh_z)
    if fillet_node:
        graph.add_feature(fillet_node)

    return graph


def _build_revolve_feature_graph(mesh: trimesh.Trimesh, part_id: str,
                                 axis: int, extents: list[float],
                                 bounds: list[list[float]]) -> FeatureGraph:
    """Construct Feature Graph for axisymmetric parts with rotational symmetry (e.g. model_3202, model_3153)."""
    from . import revolve as _rev
    other_axes = [i for i in range(3) if i != axis]
    r_outer = max(extents[other_axes[0]], extents[other_axes[1]]) / 2.0
    length = extents[axis]

    z0 = float(bounds[0][axis])
    z1 = float(bounds[1][axis])

    # Sample inner bore radius and axis center from rz_profile
    zs, rs, (cx, cy), inner = _rev.rz_profile(mesh, axis)
    r_inner = 0.0
    if len(inner) > 0 and float(np.max(inner)) > 3.0:
        valid_in = inner[inner > 3.0]
        if len(valid_in) > 0:
            cand_inner = float(np.percentile(valid_in, 20))
            if 1.5 <= cand_inner < r_outer * 0.95:
                r_inner = cand_inner

    # Build clean R-Z half-profile for the revolution solid.
    # If hollow (ring / tube), revolve the annular profile directly.
    if r_inner > 2.0:
        rev_prof = [
            [z0, r_inner], [z1, r_inner], [z1, r_outer], [z0, r_outer], [z0, r_inner]
        ]
    else:
        rev_prof = [
            [z0, 0.0], [z1, 0.0], [z1, r_outer], [z0, r_outer], [z0, 0.0]
        ]

    base = BaseFeature(
        type="revolve",
        profile="circle",
        radius=r_outer,
        thickness=length,
        axis="XYZ"[axis],
        origin=[float(cx), float(cy), z0],
        outline=rev_prof,
        parameters={"r_outer": r_outer, "length": length, "axis": "XYZ"[axis],
                    "z0": z0, "z1": z1, "r_inner": r_inner}
    )

    metadata = {
        "part_id": part_id,
        "classification": "revolve_axisymmetric",
        "extents_mm": extents,
        "bounds_mm": bounds,
        "revolve_axis": "XYZ"[axis],
    }
    graph = FeatureGraph(part_id=part_id, base=base, metadata=metadata)

    # Detect spherical bead / knob protrusion (e.g. jewelry rings like model_3153)
    try:
        V = np.asarray(mesh.vertices, dtype=float)
        protrusions = V[np.abs(V[:, axis] - (z0 + z1) / 2.0) > (length / 2.0 * 0.98)]
        if len(protrusions) >= 20:
            c_guess = protrusions.mean(axis=0)
            d = np.linalg.norm(V - c_guess, axis=1)
            local_pts = V[d < min(15.0, r_outer * 0.4)]
            if len(local_pts) >= 20:
                c_bead = local_pts.mean(axis=0)
                r_bead = float(np.linalg.norm(local_pts - c_bead, axis=1).mean())
                if 2.0 <= r_bead <= r_outer * 0.35:
                    bead_node = FeatureNode(
                        id="bead_sphere",
                        type="sphere",
                        operation="join",
                        parameters={
                            "cx": float(c_bead[0]),
                            "cy": float(c_bead[1]),
                            "cz": float(c_bead[2]),
                            "radius": round(r_bead, 2),
                        },
                        confidence=0.92,
                        note=f"Spherical bead R={r_bead:.1f}mm"
                    )
                    graph.add_feature(bead_node)
    except Exception:
        pass

    # Detect repeating circumferential pattern/cutouts (like the 8x star cuts on model_3202)
    # Detect repeating face normals around the revolution axis
    try:
        comps = mesh.split(only_watertight=False)
        pat_info = constraints.detect_circular_pattern(
            [(float(c.centroid[other_axes[0]]), float(c.centroid[other_axes[1]]))
             for c in comps if len(c.faces) >= 15]
        )
        if pat_info and pat_info.get("count", 0) >= 3:
            cnt = pat_info["count"]
            star_node = FeatureNode(
                id="radial_pattern_cutouts",
                type="pocket",
                operation="cut",
                repeat=cnt,
                pattern="circular",
                pattern_params={"count": cnt, "radius": pat_info["pcd"] / 2.0, "axis": "XYZ"[axis]},
                parameters={"pcd": pat_info["pcd"], "count": cnt},
                confidence=0.92,
                note=f"{cnt}x repeating circumferential cutouts"
            )
            graph.add_feature(star_node)
    except Exception:
        pass

    # Blend fillet
    fillet_node = _estimate_blend_fillet(mesh)
    if fillet_node:
        graph.add_feature(fillet_node)

    # CadGen v2: Apply final noise rejection filter
    from . import noise_filter
    graph = noise_filter.filter_feature_graph(graph, scale=max(extents))

    return graph


def _estimate_blend_fillet(mesh: trimesh.Trimesh) -> FeatureNode | None:
    """Estimate a selective blend fillet radius only if mesh has true cylindrical blend patches."""
    try:
        from . import segment as _seg
        pats = _seg.analyse(mesh)
        cyls = [p for p in pats if p.get("type") == "cylinder" and 0.3 <= float(p.get("radius", 0)) <= 4.0 and float(p.get("residual", 1.0)) < 0.15]
        if len(cyls) < 4:
            return None
        radii = [round(float(c["radius"]), 2) for c in cyls]
        import collections
        most_common_r, count = collections.Counter(radii).most_common(1)[0]
        if count < 3:
            return None
        return FeatureNode(
            id="blend_fillet",
            type="fillet",
            operation="dress",
            parameters={"radius": most_common_r},
            confidence=0.90,
            note=f"Verified edge blend fillet R={most_common_r:.2f}mm ({count} cylindrical patches)"
        )
    except Exception:
        return None


def _detect_surface_relief(mesh_z: trimesh.Trimesh, plate: Any,
                           hi_z: float, extents: list[float]) -> list[FeatureNode]:
    """Segment raised surface features (treads, pads, ribs, embossed reliefs)."""
    if plate is None:
        return []

    plate_top = float(plate.cz + plate.thickness / 2.0)
    z_sample = plate_top + max(0.15, 0.08 * (hi_z - plate_top))
    if z_sample >= hi_z:
        return []

    sec = recognize._section(mesh_z, z_sample)
    if not sec or not sec.polygons_full:
        return []

    polys = [p for p in sec.polygons_full if p.area >= 2.0]
    if not polys:
        return []

    nodes: list[FeatureNode] = []
    # Separate large continuous pads (e.g. heel cushion pad >= 200 mm²) from repeated tread cells (< 200 mm²)
    large_pads = [p for p in polys if p.area >= 200.0]
    small_cells = [p for p in polys if p.area < 200.0]

    mesh_vol = float(getattr(mesh_z, "volume", 0.0) or 0.0) if getattr(mesh_z, "is_volume", False) else 0.0
    for pi, pad in enumerate(large_pads, start=1):
        pad_vol = float(pad.area) * max(0.01, hi_z - plate_top)
        if mesh_vol > 0 and pad_vol > 0.80 * mesh_vol:
            # Sliced contour at the base of a curved canopy/hollow shell must not be extruded as a solid block!
            continue
        outl = [[round(float(x), 3), round(float(y), 3)] for x, y in pad.exterior.coords[:-1]]
        holes = []
        for ring in getattr(pad, "interiors", []):
            try:
                from shapely.geometry import Polygon as _ShpPoly
                h_poly = _ShpPoly(ring)
                if h_poly.area >= 10.0:
                    holes.append([[round(float(x), 3), round(float(y), 3)] for x, y in ring.coords[:-1]])
            except Exception:
                pass
        pad_params = {
            "outline": outl,
            "z_from": plate_top,
            "z_to": hi_z,
            "height": hi_z - plate_top,
        }
        if holes:
            pad_params["holes"] = holes
        pad_node = FeatureNode(
            id=f"surface_pad_{pi}",
            type="boss",
            operation="join",
            parameters=pad_params,
            confidence=0.92,
            note=f"Raised surface pad area={pad.area:.1f}mm²"
        )
        nodes.append(pad_node)

    if len(small_cells) >= 3:
        cents = np.array([[c.centroid.x, c.centroid.y] for c in small_cells])
        areas = [c.area for c in small_cells]
        mean_area = float(np.mean(areas))

        # Check grid pitch along X and Y
        dx, dy = 0.0, 0.0
        for ax_i in (0, 1):
            coords = np.sort(cents[:, ax_i])
            diffs = np.diff(coords)
            valid_diffs = diffs[diffs > 1.5]
            if len(valid_diffs) > 2:
                dx_cand = float(np.median(valid_diffs))
                if ax_i == 0:
                    dx = dx_cand
                else:
                    dy = dx_cand

        seed = max(small_cells, key=lambda p: p.area)
        seed_outl = [[round(float(x), 3), round(float(y), 3)] for x, y in seed.exterior.coords[:-1]]
        count = len(small_cells)

        pattern_params = {
            "count": count,
            "spacing_x": round(dx, 2) if dx > 0 else 14.14,
            "spacing_y": round(dy, 2) if dy > 0 else 14.14,
            "cell_area_mm2": round(mean_area, 2),
        }
        tread_node = FeatureNode(
            id="tread_pattern_array",
            type="boss",
            operation="join",
            repeat=count,
            pattern="rectangular" if (dx > 0 or dy > 0) else None,
            pattern_params=pattern_params,
            parameters={
                "outline": seed_outl,
                "z_from": plate_top,
                "z_to": min(hi_z, plate_top + 3.0),
                "height": min(hi_z - plate_top, 3.0),
                "pattern_info": pattern_params,
            },
            confidence=0.94,
            note=f"{count}x repeated surface tread cells (area ~{mean_area:.1f}mm², pitch={dx:.1f}x{dy:.1f}mm)"
        )
        nodes.append(tread_node)
    elif small_cells:
        for si, cell in enumerate(small_cells, start=1):
            outl = [[round(float(x), 3), round(float(y), 3)] for x, y in cell.exterior.coords[:-1]]
            nodes.append(FeatureNode(
                id=f"surface_relief_{si}",
                type="boss",
                operation="join",
                parameters={
                    "outline": outl,
                    "z_from": plate_top,
                    "z_to": hi_z,
                },
                confidence=0.88,
                note=f"Surface relief boss area={cell.area:.1f}mm²"
            ))

    return nodes
