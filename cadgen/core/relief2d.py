"""
relief2d.py
====================================================================
2D Relief, Artwork, Lettering & Engraving Reconstruction Engine.

Addresses thin 2.5D parts with non-trivial surface relief (e.g. flower,
LOVE models, coins, decorative panels, signs) where standard 2D slicing
falsely turned shallow relief, engravings, and leaf veins into through
holes and stopped halfway through details.

Pipeline:
  1. Depth Map & Layer Decomposition:
     Clusters top surface into distinct operational Z levels:
     - Base plate substrate: [z_min, z_base]
     - Raised relief layers: [z_base, z_relief_1], [z_relief_1, z_relief_2]
  2. Strict Hole Penetration Test:
     Only loops that exist continuously from top to bottom (z_min) are
     classified as through holes. Shallow loops on the top face are
     classified as engravings or relief borders, NEVER through holes.
  3. Nested Contour Containment:
     Builds parent-child containment to preserve islands, petal outlines,
     and internal veins.
  4. Native CAD Feature Construction:
     Emits Base_Plate -> Raised_Relief -> Engraved_Details with
     human-like CAD feature names and parent-child links.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path

import numpy as np
import trimesh
from shapely.geometry import MultiPolygon, Polygon

from .ir import Tree, Group, Prism, Pocket, Hole
from .contour_engine import build_containment_hierarchy, decompose_outline_to_entities
from .height_map_engine import analyze_principal_axis, cluster_height_levels


def is_relief_geometry(mesh: trimesh.Trimesh, axis: int = 2) -> Tuple[bool, float, Dict[str, Any]]:
    """Determine if a mesh is a thin 2D relief / artwork / lettering part."""
    ext = mesh.extents
    sorted_ext = sorted(ext)
    flatness = sorted_ext[0] / (sorted_ext[2] + 1e-6)

    ax_info = analyze_principal_axis(mesh)
    best_ax = ax_info["axis_idx"]

    # Check top face area vs bottom face area
    fn = mesh.face_normals
    fa = mesh.area_faces
    top_mask = fn[:, best_ax] > 0.80
    bot_mask = fn[:, best_ax] < -0.80

    top_area = float(np.sum(fa[top_mask]))
    bot_area = float(np.sum(fa[bot_mask]))
    total_area = float(np.sum(fa))
    # A relief part typically has a large flat back (bottom) and a detailed top surface with multiple Z steps
    has_flat_back = (bot_area / max(total_area * 0.25, 1e-6)) >= 0.40
    # An elongated cylindrical body (X ~ Y and Z > 1.1 * X) is rotational/cylindrical, NOT a 2D relief!
    is_rotational_body = (abs(ext[0] - ext[1]) / max(ext[0], ext[1], 1e-4) < 0.15) and (ext[2] > 1.1 * max(ext[0], ext[1]))
    # Strict thickness gate: True 2D relief/artwork/lettering parts are thin plates/plaques (thickness < 20 mm)
    is_thin = (flatness <= 0.22) and (sorted_ext[0] < 20.0) and not is_rotational_body

    levels = cluster_height_levels(mesh, axis_idx=best_ax, tolerance=max(0.01 * sorted_ext[0], 0.08))
    # Top face has 2 or more distinct height steps above the substrate
    has_multi_step_top = len([lv for lv in levels if lv["z"] > (mesh.bounds[0][best_ax] + 0.3 * sorted_ext[0])]) >= 2

    # Mechanical prismatic parts have almost all normals parallel to XYZ axes;
    # Relief/artwork/lettering parts have curved organic or letter profile facets.
    abs_fn = np.abs(mesh.face_normals)
    is_axis_aligned = (abs_fn.max(axis=1) > 0.95)
    area_aligned_ratio = float(np.sum(fa[is_axis_aligned])) / max(total_area, 1e-6) if len(mesh.faces) > 0 else 1.0

    # High face count inside cylindrical holes must NOT disqualify mechanical prismatic parts
    is_mech_prismatic = (area_aligned_ratio >= 0.50 and sorted_ext[0] >= 12.0) or (sorted_ext[0] >= 20.0)
    is_relief = is_thin and has_flat_back and not is_mech_prismatic and not is_rotational_body and (has_multi_step_top or len(mesh.faces) > 2000)
    confidence = 0.94 if (is_thin and has_flat_back and not is_mech_prismatic and not is_rotational_body) else 0.40

    return is_relief, confidence, {
        "axis_idx": best_ax,
        "flatness": flatness,
        "levels": levels,
        "has_flat_back": has_flat_back,
        "has_multi_step_top": has_multi_step_top,
        "thickness": sorted_ext[0],
    }


def extract_slice_polygon(mesh: trimesh.Trimesh, z: float, axis_idx: int = 2) -> Optional[Polygon]:
    """Extract clean 2D polygon at a specified height along the principal axis in world XY."""
    orig = [0.0, 0.0, 0.0]
    orig[axis_idx] = float(z)
    norm = [0.0, 0.0, 0.0]
    norm[axis_idx] = 1.0

    try:
        sec = mesh.section(plane_origin=orig, plane_normal=norm)
        if sec is None:
            return None
        T = np.eye(4)
        T[2, 3] = float(z)
        pl, _ = sec.to_planar(to_2D=T)
        if not pl.polygons_full:
            return None
        # Union all valid polygons in the slice
        if len(pl.polygons_full) == 1:
            poly = pl.polygons_full[0]
        else:
            from shapely.ops import unary_union
            poly = unary_union(pl.polygons_full)
        if not poly.is_valid:
            poly = poly.buffer(0)
        return poly
    except Exception:
        return None


def build_relief2d_tree(
    stl_path: Path | str,
    part_id: Optional[str] = None,
    mesh: Optional[trimesh.Trimesh] = None
) -> Optional[Tree]:
    """Reconstruct a 2D relief / artwork / lettering part with full depth semantics."""
    from . import recognize
    mesh_z, axis, frac, T_can = recognize.prepare(stl_path)
    mesh = mesh_z
    ax = 2

    part_id = part_id or Path(stl_path).stem
    is_rel, conf, meta = is_relief_geometry(mesh, axis=ax)

    b = mesh.bounds
    z_min = float(b[0][ax])
    z_max = float(b[1][ax])
    total_thickness = max(z_max - z_min, 1e-3)

    levels = meta["levels"]
    if len(levels) < 2:
        return None

    # 1. Identify Base Substrate vs Relief Heights
    # The base bottom is at z_min
    dom_candidates = [lv for lv in levels if lv["z"] < (z_min + 0.85 * total_thickness) and lv.get("area", 0) > 5.0]
    if dom_candidates:
        base_top_lv = max(dom_candidates, key=lambda lv: lv.get("area", 0.0))
        z_base_top = float(base_top_lv["z"])
    else:
        z_base_top = float(z_min + 0.5 * total_thickness)

    # Base thickness must be non-trivial
    if z_base_top - z_min < 0.15:
        z_base_top = float(z_min + 0.5 * total_thickness)

    # 2. Extract Base Solid at z_mid_base
    z_mid_base = 0.5 * (z_min + z_base_top)
    base_poly = extract_slice_polygon(mesh, z_mid_base, axis_idx=ax)
    if base_poly is None or base_poly.is_empty:
        base_poly = extract_slice_polygon(mesh, z_min + 0.1 * (z_base_top - z_min), axis_idx=ax)
    if base_poly is None or base_poly.is_empty:
        return None

    # Base slice confirmed holes and recessed cavities
    from .contour_graph import verify_loop_through_penetration
    confirmed_through_holes = []
    recessed_pockets = []
    base_polys = base_poly.geoms if isinstance(base_poly, MultiPolygon) else [base_poly]
    main_base_poly = max(base_polys, key=lambda p: p.area)

    for hole in main_base_poly.interiors:
        if len(hole.coords) >= 3:
            hole_poly = Polygon(hole)
            h_coords = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in hole.coords[:-1]]
            if verify_loop_through_penetration(hole_poly, mesh, z_min, z_max, axis_idx=ax):
                confirmed_through_holes.append(h_coords)
            else:
                # Recessed blind pocket (e.g. floral cutout in tray, pocket recess)
                recessed_pockets.append(h_coords)

    # Also check if base slice has multiple disjoint island pockets
    top_poly = extract_slice_polygon(mesh, z_max - 0.1 * total_thickness, axis_idx=ax)
    if top_poly is not None and not top_poly.is_empty:
        # If top slice is solid outer plate, base_poly interior is full of recessed cavities
        top_polys = top_poly.geoms if isinstance(top_poly, MultiPolygon) else [top_poly]
        max_top = max(top_polys, key=lambda p: p.area)
        if len(max_top.interiors) == 0 and len(main_base_poly.interiors) > 0:
            # Full substrate extends to z_max, cavities are recessed from z_min to z_base_top
            ext_base_coords = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in max_top.exterior.coords[:-1]]
            z_base_top = z_max
        else:
            ext_base_coords = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in main_base_poly.exterior.coords[:-1]]
    else:
        ext_base_coords = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in main_base_poly.exterior.coords[:-1]]

    tree = Tree(part_id=part_id, source=str(stl_path))
    from . import recognize
    tree.measurements = recognize._base_measurements(
        mesh, ax, 0.5, recognize.canonical_transform(ax)
    )
    tree.measurements["strategy"] = "relief_2d"
    tree.measurements["dominant_axis"] = "XYZ"[ax]
    tree.measurements["base_thickness"] = round(z_base_top - z_min, 3)
    tree.measurements["relief_height"] = round(z_max - z_base_top, 3)

    # 1. Base Plate Feature (Solid Substrate, holes & pockets handled as dedicated features)
    base_feat = Prism(
        outline=ext_base_coords,
        z_from=round(z_min, 4),
        z_to=round(z_base_top, 4),
        holes=[]
    )
    base_feat.axis_index = ax
    base_feat.profile_entities = decompose_outline_to_entities(ext_base_coords)
    tree.groups.append(Group(
        name="01_Base_Plate",
        op="base",
        features=[base_feat],
        confidence=0.98,
        note=f"Planar base substrate"
    ))

    # 2. Extract & Pattern Through Holes
    if confirmed_through_holes:
        hole_groups = _extract_and_pattern_through_holes(
            confirmed_through_holes, ext_base_coords, z_min, z_base_top, ax
        )
        tree.groups.extend(hole_groups)

    # 2b. Extract & Pattern Recessed Pockets (e.g. 12 floral/cloverleaf pockets in model_3130)
    if recessed_pockets:
        pocket_features = []
        for ph in recessed_pockets:
            pk = Pocket(
                outline=ph,
                z_from=round(z_min - 0.1, 4),
                z_to=round(z_min + 0.5 * total_thickness, 4)
            )
            pk.axis_index = ax
            pocket_features.append(pk)
        
        pocket_groups = _cluster_and_pattern_relief_features(
            pocket_features, 1, z_min + 0.5 * total_thickness, ax,
            float(mesh.extents[0]), float(mesh.extents[1])
        )
        for pg in pocket_groups:
            pg.op = "cut"
            pg.name = pg.name.replace("Raised_Relief", "Recessed_Pockets").replace("Tread_Pattern", "Pocket_Pattern")
        tree.groups.extend(pocket_groups)

    # 3. Extract Relief Layers above z_base_top
    upper_levels = [lv for lv in levels if lv["z"] > (z_base_top + 0.05)]
    upper_zs = [lv["z"] for lv in upper_levels]
    if z_max not in upper_zs:
        upper_zs.append(z_max)
    upper_zs = sorted(list({round(z, 3) for z in upper_zs}))

    if not upper_zs:
        upper_zs = [round(z_max, 3)]

    # Slice between z_base_top and each upper level
    curr_z_lo = z_base_top
    stage_offset = len(tree.groups)
    part_width = float(mesh.extents[0])
    part_height = float(mesh.extents[1])

    for stage_idx, z_hi in enumerate(upper_zs):
        if z_hi - curr_z_lo < 0.04:
            continue
        z_probe = 0.5 * (curr_z_lo + z_hi)
        slice_poly = extract_slice_polygon(mesh, z_probe, axis_idx=ax)
        if slice_poly is None or slice_poly.is_empty:
            continue

        polys_stage = slice_poly.geoms if isinstance(slice_poly, MultiPolygon) else [slice_poly]
        # Retain all significant detail contours (area >= 0.08 mm^2)
        polys_stage = [p for p in polys_stage if p.area >= 0.08]
        if not polys_stage:
            continue

        # Build containment tree for this stage
        stage_nodes = build_containment_hierarchy(
            polygons=polys_stage,
            z_from=round(curr_z_lo, 4),
            z_to=round(z_hi, 4),
            base_bottom_z=z_min,
            is_additive=True
        )

        relief_features = []
        engraving_features = []
        relief_cuts = []

        for node in stage_nodes:
            if node.role in ("outer_boundary", "raised_region", "island"):
                rf = Prism(
                    outline=node.outline,
                    z_from=node.z_from,
                    z_to=node.z_to,
                    holes=[]
                )
                rf.axis_index = ax
                rf.profile_entities = node.entities
                relief_features.append(rf)
                for h in (node.holes or []):
                    if len(h) >= 3:
                        pk = Pocket(
                            outline=h,
                            z_from=node.z_from,
                            z_to=node.z_to
                        )
                        pk.axis_index = ax
                        relief_cuts.append(pk)
            elif node.role == "engraving":
                ef = Pocket(
                    outline=node.outline,
                    z_from=node.z_from,
                    z_to=node.z_to
                )
                ef.axis_index = ax
                engraving_features.append(ef)

        # Group and Pattern Relief Features (Tread Masters, Patterns, Logos)
        if relief_features:
            stage_groups = _cluster_and_pattern_relief_features(
                relief_features, stage_offset + stage_idx, z_hi, ax, part_width, part_height
            )
            tree.groups.extend(stage_groups)

        if relief_cuts:
            tree.groups.append(Group(
                name=f"{len(tree.groups) + 1:02d}_Relief_Cavity_Cut",
                op="cut",
                features=relief_cuts,
                confidence=0.95,
                note=f"Subtractive cavity / gap cuts in relief layer at Z={z_hi:.2f} mm ({len(relief_cuts)} features)"
            ))

        if engraving_features:
            tree.groups.append(Group(
                name=f"{len(tree.groups) + 1:02d}_Engraved_Details",
                op="cut",
                features=engraving_features[:16],
                confidence=0.92,
                note=f"Shallow engraved surface detail / vein contours ({len(engraving_features)} features)"
            ))

        curr_z_lo = z_hi

    return tree


def _extract_and_pattern_through_holes(
    confirmed_through_holes: list[list[list[float]]],
    ext_base_coords: list[list[float]],
    z_min: float,
    z_base_top: float,
    ax: int
) -> list[Group]:
    """Pattern through-cuts into native circular/linear arrays or clean through-pockets."""
    if not confirmed_through_holes:
        return []

    groups = []
    hole_data = []
    for hc in confirmed_through_holes:
        p_h = Polygon(hc)
        if not p_h.is_valid:
            p_h = p_h.buffer(0)
        hole_data.append({
            "outline": hc,
            "cx": float(p_h.centroid.x),
            "cy": float(p_h.centroid.y),
            "area": float(p_h.area),
            "bounds": [float(b) for b in p_h.bounds]
        })

    # Check for circular/radial symmetry around center of base plate
    cx_base = float(np.mean([c[0] for c in ext_base_coords]))
    cy_base = float(np.mean([c[1] for c in ext_base_coords]))

    dists = [math.hypot(h["cx"] - cx_base, h["cy"] - cy_base) for h in hole_data]
    mean_dist = float(np.mean(dists))
    dist_std = float(np.std(dists))

    # Check if holes are equidistant from center AND have uniform angular spacing (true circular pattern)
    is_circ_pattern = False
    if len(hole_data) >= 3 and (dist_std / max(mean_dist, 1e-4) < 0.12):
        raw_angles = [math.atan2(h["cy"] - cy_base, h["cx"] - cx_base) for h in hole_data]
        sorted_angles = sorted(raw_angles)
        n_pts = len(sorted_angles)
        expected_step = 2.0 * math.pi / n_pts
        diffs = [(sorted_angles[(i + 1) % n_pts] - sorted_angles[i]) % (2.0 * math.pi) for i in range(n_pts)]
        step_dev = max(abs(d - expected_step) for d in diffs)
        # Angular step deviations must be under 20% to qualify as a circular pattern
        # (strictly prevents rectangular corner holes from being rotated into empty space)
        if step_dev < 0.20 * expected_step:
            is_circ_pattern = True

    if is_circ_pattern:
        angles = [math.atan2(h["cy"] - cy_base, h["cx"] - cx_base) for h in hole_data]
        sorted_idx = np.argsort(angles)
        master_outline = hole_data[sorted_idx[0]]["outline"]

        master_cut = Pocket(
            outline=master_outline,
            z_from=round(z_min - 0.2, 4),
            z_to=round(z_base_top + 0.2, 4)
        )
        master_cut.axis_index = ax
        master_cut.profile_entities = decompose_outline_to_entities(master_outline)

        groups.append(Group(
            name="02_Radial_Spoke_Cutouts",
            op="cut",
            features=[master_cut],
            pattern={
                "type": "circular",
                "count": len(hole_data),
                "axis": "Z",
                "center": [round(cx_base, 3), round(cy_base, 3)],
                "radius": round(mean_dist, 3),
                "step_deg": round(360.0 / len(hole_data), 2)
            },
            confidence=0.98,
            note=f"Circular pattern of {len(hole_data)} radial through-cutouts"
        ))
    else:
        # Non-patterned through cuts: emit as clean Pocket cuts
        cut_feats = []
        for h in hole_data[:32]:
            cut_f = Pocket(
                outline=h["outline"],
                z_from=round(z_min - 0.2, 4),
                z_to=round(z_base_top + 0.2, 4)
            )
            cut_f.axis_index = ax
            cut_feats.append(cut_f)
        groups.append(Group(
            name="02_Through_Cutouts",
            op="cut",
            features=cut_feats,
            confidence=0.95,
            note=f"{len(cut_feats)} verified through-cutout features"
        ))

    return groups


def _cluster_and_pattern_relief_features(
    relief_features: list[Prism],
    stage_idx: int,
    z_hi: float,
    ax: int,
    part_width: float,
    part_height: float
) -> list[Group]:
    """Group hundreds of relief regions into master patterns (tread, ribs), logos, and semantic features."""
    if not relief_features:
        return []

    if len(relief_features) <= 8:
        stage_name = f"0{stage_idx + 2}_Raised_Relief_L{stage_idx + 1}"
        return [Group(
            name=stage_name,
            op="join",
            features=relief_features,
            confidence=0.95,
            note=f"Raised surface relief layer at Z={z_hi:.2f}mm ({len(relief_features)} regions)"
        )]

    groups = []
    
    # Extract fingerprints for all features
    feats_info = []
    for rf in relief_features:
        poly = Polygon(rf.outline)
        if not poly.is_valid:
            poly = poly.buffer(0)
        min_x, min_y, max_x, max_y = poly.bounds
        w = max(max_x - min_x, 1e-4)
        h = max(max_y - min_y, 1e-4)
        area = float(poly.area)
        perim = float(poly.length)
        circ = 4.0 * math.pi * area / max(perim * perim, 1e-6)
        feats_info.append({
            "feature": rf,
            "area": area,
            "perimeter": perim,
            "width": w,
            "height": h,
            "circularity": circ,
            "cx": float(poly.centroid.x),
            "cy": float(poly.centroid.y),
            "used": False
        })

    # Separate large unique features (like central cursive script logo or prominent art motif)
    areas = [fi["area"] for fi in feats_info]
    median_area = float(np.median(areas))
    
    valid_feats = [fi for fi in feats_info if fi["area"] >= 0.15 and fi["width"] >= 0.20 and fi["height"] >= 0.20]
    if not valid_feats:
        valid_feats = feats_info

    # 1. Extract prominent logo / emblem (> 4x median area and area > 10 mm2)
    logo_feats = [fi for fi in valid_feats if fi["area"] > max(10.0, 4.0 * median_area)]
    for fi in logo_feats:
        fi["used"] = True
    if logo_feats:
        grp_name = f"0{stage_idx + 2}_Logo_Relief"
        groups.append(Group(
            name=grp_name,
            op="join",
            features=[fi["feature"] for fi in logo_feats],
            confidence=0.96,
            note=f"Primary emblem / brand script relief ({len(logo_feats)} features)"
        ))

    # 2. Pattern Discovery for Repeated Detail (Tread blocks, lugs, ribs, vents)
    remaining = [fi for fi in valid_feats if not fi["used"]]
    
    # Cluster by fingerprint similarity
    clusters = []
    for fi in remaining:
        matched = False
        for cl in clusters:
            rep = cl[0]
            area_ratio = min(fi["area"], rep["area"]) / max(fi["area"], rep["area"], 1e-6)
            aspect_fi = fi["width"] / fi["height"]
            aspect_rep = rep["width"] / rep["height"]
            aspect_ratio = min(aspect_fi, aspect_rep) / max(aspect_fi, aspect_rep, 1e-6)
            if area_ratio >= 0.70 and aspect_ratio >= 0.70:
                cl.append(fi)
                matched = True
                break
        if not matched:
            clusters.append([fi])

    pattern_grp_idx = 1
    for cl in clusters:
        if len(cl) >= 4:
            cxs = np.array([fi["cx"] for fi in cl])
            cys = np.array([fi["cy"] for fi in cl])
            
            sort_y_idx = np.argsort(cys)
            dy_diffs = np.diff(cys[sort_y_idx])
            pos_dy = dy_diffs[dy_diffs > 0.5]
            
            sort_x_idx = np.argsort(cxs)
            dx_diffs = np.diff(cxs[sort_x_idx])
            pos_dx = dx_diffs[dx_diffs > 0.5]

            master_fi = cl[0]
            
            if len(pos_dy) >= 3 and np.std(pos_dy[:6]) / (np.mean(pos_dy[:6]) + 1e-6) < 0.25:
                step_y = float(np.median(pos_dy[:6]))
                cnt_y = min(len(cl), max(2, int(round((cys.max() - cys.min()) / step_y)) + 1))
                
                step_x = float(np.median(pos_dx[:6])) if len(pos_dx) >= 3 and np.std(pos_dx[:6]) / (np.mean(pos_dx[:6]) + 1e-6) < 0.25 else 0.0
                cnt_x = max(1, int(round((cxs.max() - cxs.min()) / max(step_x, 1e-4))) + 1) if step_x > 0 else 1

                pat_def = {
                    "type": "rectangular",
                    "count": len(cl),
                    "count_x": cnt_x,
                    "count_y": cnt_y,
                    "spacing_x": round(step_x, 3),
                    "spacing_y": round(step_y, 3),
                    "direction_x": [1.0, 0.0],
                    "direction_y": [0.0, 1.0]
                }
                
                corner_idx = np.lexsort((cxs, cys))[0]
                master_fi = cl[corner_idx]
                
                groups.append(Group(
                    name=f"0{stage_idx + 2}_Tread_Pattern_{pattern_grp_idx}",
                    op="join",
                    features=[master_fi["feature"]],
                    pattern=pat_def,
                    confidence=0.96,
                    note=f"Tread master feature + rectangular pattern ({len(cl)} instances, step={step_y:.2f}mm)"
                ))
                pattern_grp_idx += 1
                for fi in cl:
                    fi["used"] = True

    # 3. Remaining unpatterned features: chunk into manageable semantic groups (max 16 per group)
    leftover = [fi for fi in remaining if not fi["used"]]
    if leftover:
        leftover.sort(key=lambda fi: (round(fi["cy"], 1), round(fi["cx"], 1)))
        chunk_size = 16
        for chunk_i in range(0, len(leftover), chunk_size):
            chunk = leftover[chunk_i:chunk_i + chunk_size]
            grp_name = f"0{stage_idx + 2}_Relief_Details_{chunk_i // chunk_size + 1}"
            groups.append(Group(
                name=grp_name,
                op="join",
                features=[fi["feature"] for fi in chunk],
                confidence=0.90,
                note=f"Surface relief features ({len(chunk)} regions)"
            ))

    return groups if groups else [Group(
        name=f"0{stage_idx + 2}_Raised_Relief_L{stage_idx + 1}",
        op="join",
        features=relief_features[:16],
        confidence=0.92
    )]

    return tree
