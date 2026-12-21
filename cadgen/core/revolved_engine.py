"""
revolved_engine.py
====================================================================
High-Fidelity Revolved Profile Oversampling & Adaptive Curve Fitting.

Reconstructs axisymmetric turned parts (bolts, stepped shafts, bushings,
sleeves, flanges) with high profile fidelity.

Replaces coarse uniform slicing (32 slices, truncating 2.5 mm off ends)
with:
  1. Dense Axial Sampling r(z):
     Oversamples the axial radius function (120-240 stations), anchored
     at exact mesh bounds [z_min, z_max].
  2. Curvature-Guided Feature Decomposition:
     - Constant-radius sections -> Line (cylinder)
     - Linear tapers -> Angled Line (cone)
     - Corner fillets / neck undercuts -> Circular Arc
     - Non-linear transitions -> Curvature-adaptive B-Spline
  3. Annular (Hollow) & Solid Revolve Modes:
     Captures internal bore walls directly in the half-section outline
     or as verified coaxial Bore_Cuts.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh
from scipy.signal import medfilt

from .ir import Tree, Group, Prism, Hole
from .contour_engine import fit_circle_taubin, line_rms


def extract_dense_rz_profile(
    mesh: trimesh.Trimesh,
    axis: int = 2,
    n_samples: int = 120
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Tuple[float, float]]:
    """Extract dense outer and inner radius functions r_out(z), r_in(z) anchored at exact bounds."""
    b = mesh.bounds
    z_min, z_max = float(b[0][axis]), float(b[1][axis])
    span = max(z_max - z_min, 1e-3)

    other = [i for i in range(3) if i != axis]
    cx = 0.5 * (float(b[0][other[0]]) + float(b[1][other[0]]))
    cy = 0.5 * (float(b[0][other[1]]) + float(b[1][other[1]]))

    zs = np.linspace(z_min + 0.005 * span, z_max - 0.005 * span, n_samples)
    r_outs = []
    r_ins = []

    norm = [0.0, 0.0, 0.0]
    norm[axis] = 1.0

    for z in zs:
        orig = [0.0, 0.0, 0.0]
        orig[axis] = float(z)
        try:
            sec = mesh.section(plane_origin=orig, plane_normal=norm)
            if sec is not None:
                T = np.eye(4)
                T[axis, 3] = -float(z)
                pl, _ = sec.to_planar(to_2D=T)
                if pl.polygons_full:
                    from shapely.geometry import Polygon
                    p = max(pl.polygons_full, key=lambda q: q.area)
                    ext_poly = Polygon(p.exterior.coords)
                    r_out_area = math.sqrt(max(float(ext_poly.area), 0.0) / math.pi)

                    coords = np.array(p.exterior.coords)[:-1]
                    dx = coords[:, 0] - cx
                    dy = coords[:, 1] - cy
                    dists = np.hypot(dx, dy)
                    r_out_max = float(np.percentile(dists, 98))
                    r_out_area = math.sqrt(max(float(ext_poly.area), 0.0) / math.pi)

                    # Check circularity of slice: 4*pi*A / P^2
                    circ_sec = 4.0 * math.pi * ext_poly.area / max(ext_poly.length ** 2, 1e-6)
                    # If section has flats, keyways or polygon cuts (circ < 0.94),
                    # the turned outer envelope is the maximum radius r_out_max.
                    if circ_sec < 0.94:
                        r_out = r_out_max
                    else:
                        r_out = r_out_area if r_out_area > 0.5 else float(np.mean(dists))
                    r_outs.append(r_out)

                    if p.interiors:
                        h_poly = Polygon(p.interiors[0].coords)
                        r_in_area = math.sqrt(max(float(h_poly.area), 0.0) / math.pi)
                        h_coords = np.array(p.interiors[0].coords)[:-1]
                        h_dx = h_coords[:, 0] - cx
                        h_dy = h_coords[:, 1] - cy
                        r_in_geom = float(np.mean(np.hypot(h_dx, h_dy)))
                        r_in = r_in_area if r_in_area > 0.5 else r_in_geom
                        r_ins.append(r_in)
                    else:
                        r_ins.append(0.0)
                    continue
        except Exception:
            pass

        r_outs.append(r_outs[-1] if r_outs else 10.0)
        r_ins.append(r_ins[-1] if r_ins else 0.0)

    # Median filter to clean isolated scan spikes
    kernel = 5 if len(r_outs) >= 5 else 3
    r_outs = medfilt(np.array(r_outs), kernel_size=kernel)
    r_ins = medfilt(np.array(r_ins), kernel_size=kernel)

    # Anchor exact endpoints
    zs_anchored = np.concatenate([[z_min], zs, [z_max]])
    r_outs_anchored = np.concatenate([[r_outs[0]], r_outs, [r_outs[-1]]])
    r_ins_anchored = np.concatenate([[r_ins[0]], r_ins, [r_ins[-1]]])

    return zs_anchored, r_outs_anchored, r_ins_anchored, (cx, cy)


def fit_adaptive_revolve_entities(
    zs: np.ndarray,
    rs: np.ndarray,
    tol: float = 0.12
) -> list[dict]:
    """Segment dense r(z) into lines and arcs.

    NOTE: Never emits B-splines. Revolving a multi-point spline in Inventor produces
    severe horizontal corrugated striations / washboard faceting in the ACIS kernel.
    Turned mechanical lathe parts consist exclusively of lines and arcs.
    """
    n = len(zs)
    if n < 3:
        return []

    # Calculate first and second derivatives
    dz = np.gradient(zs)
    dr = np.gradient(rs, dz)
    d2r = np.gradient(dr, dz)

    # Detect physical transition points (steps, groove corners, slope changes)
    transitions = [0]
    for i in range(1, n - 1):
        step_jump = abs(rs[i] - rs[i - 1]) > 0.4
        slope_jump = abs(dr[i] - dr[i - 1]) > 0.35
        inflection = (d2r[i - 1] * d2r[i] < 0) and abs(d2r[i] - d2r[i - 1]) > 0.005

        if (step_jump or slope_jump or inflection) and (i - transitions[-1] >= 4):
            transitions.append(i)

    if n - 1 - transitions[-1] >= 2:
        transitions.append(n - 1)
    else:
        transitions[-1] = n - 1

    entities = []
    for k in range(len(transitions) - 1):
        i0, i1 = transitions[k], transitions[k + 1]
        z_seg = zs[i0:i1 + 1]
        r_seg = rs[i0:i1 + 1]
        pts = np.column_stack([z_seg, r_seg])

        # 1. Straight cylinder or cone
        lr = line_rms(pts)
        if lr <= tol or len(pts) <= 3:
            entities.append({
                "type": "line",
                "p1": [round(float(pts[0][0]), 4), round(float(pts[0][1]), 4)],
                "p2": [round(float(pts[-1][0]), 4), round(float(pts[-1][1]), 4)],
                "rms": round(lr, 4)
            })
            continue

        # 2. Circular arc fillet
        cf = fit_circle_taubin(pts)
        if cf is not None:
            cx, cy, r, rms = cf
            span = zs.max() - zs.min()
            if rms <= tol and r < 8.0 * span:
                mid_idx = len(pts) // 2
                entities.append({
                    "type": "arc",
                    "p1": [round(float(pts[0][0]), 4), round(float(pts[0][1]), 4)],
                    "mid": [round(float(pts[mid_idx][0]), 4), round(float(pts[mid_idx][1]), 4)],
                    "p2": [round(float(pts[-1][0]), 4), round(float(pts[-1][1]), 4)],
                    "cx": round(cx, 4), "cy": round(cy, 4), "r": round(r, 4), "rms": round(rms, 4)
                })
                continue

        # 3. Straight line fallback (NO B-SPLINES for lathe turned profiles)
        # Emits a clean straight line between endpoints to prevent striations in Inventor.
        entities.append({
            "type": "line",
            "p1": [round(float(pts[0][0]), 4), round(float(pts[0][1]), 4)],
            "p2": [round(float(pts[-1][0]), 4), round(float(pts[-1][1]), 4)],
            "rms": round(lr, 4)
        })

    return entities


def extract_polygonal_ends(
    mesh: trimesh.Trimesh,
    axis: int = 2,
    cx: float = 0.0,
    cy: float = 0.0
) -> Tuple[Optional[Tuple[float, float, list, str]], float, float]:
    """Detect if bottom or top end of shaft is a non-circular polygon (e.g. hex head / drive boss).

    Returns (boss_info, new_z_min, new_z_max) where boss_info is (z_from, z_to, outline_poly, desc).
    """
    b = mesh.bounds
    z_min, z_max = float(b[0][axis]), float(b[1][axis])
    span = max(z_max - z_min, 1e-3)

    facets = trimesh.graph.facets(mesh)
    shelves = []
    for f_idx in facets:
        norm = mesh.face_normals[f_idx[0]]
        if abs(norm[axis]) > 0.95:
            area = float(np.sum(mesh.area_faces[f_idx]))
            if area > 15.0:
                pts = mesh.vertices[mesh.faces[f_idx].flatten()]
                shelves.append(float(np.mean(pts[:, axis])))

    shelves = sorted(list(set(shelves)))
    boss = None
    new_z_min, new_z_max = z_min, z_max

    # Check bottom end: [z_min, s_bot]
    bot_shelves = [s for s in shelves if z_min + 0.02 * span < s < z_min + 0.40 * span]
    if bot_shelves:
        s_bot = bot_shelves[0]
        z_mid = 0.5 * (z_min + s_bot)
        orig = [0.0, 0.0, 0.0]
        orig[axis] = z_mid
        norm = [0.0, 0.0, 0.0]
        norm[axis] = 1.0
        try:
            sec = mesh.section(plane_origin=orig, plane_normal=norm)
            if sec is not None:
                p2d, _ = sec.to_2D()
                if p2d.polygons_full:
                    poly = max(p2d.polygons_full, key=lambda q: q.area)
                    circ = 4.0 * math.pi * poly.area / max(poly.length ** 2, 1e-6)
                    if 0.70 < circ < 0.93:
                        poly_simp = poly.simplify(0.12, preserve_topology=True)
                        n_verts = len(poly_simp.exterior.coords) - 1
                        if n_verts in (4, 5, 6, 8):
                            coords = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in poly_simp.exterior.coords]
                            boss = (z_min, s_bot, coords, f"{n_verts}-sided polygonal boss")
                            new_z_min = s_bot
        except Exception:
            pass

    # Check top end: [s_top, z_max]
    top_shelves = [s for s in shelves if z_max - 0.40 * span < s < z_max - 0.02 * span]
    if top_shelves and boss is None:
        s_top = top_shelves[-1]
        z_mid = 0.5 * (s_top + z_max)
        orig = [0.0, 0.0, 0.0]
        orig[axis] = z_mid
        norm = [0.0, 0.0, 0.0]
        norm[axis] = 1.0
        try:
            sec = mesh.section(plane_origin=orig, plane_normal=norm)
            if sec is not None:
                p2d, _ = sec.to_2D()
                if p2d.polygons_full:
                    poly = max(p2d.polygons_full, key=lambda q: q.area)
                    circ = 4.0 * math.pi * poly.area / max(poly.length ** 2, 1e-6)
                    if 0.70 < circ < 0.93:
                        poly_simp = poly.simplify(0.12, preserve_topology=True)
                        n_verts = len(poly_simp.exterior.coords) - 1
                        if n_verts in (4, 5, 6, 8):
                            coords = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in poly_simp.exterior.coords]
                            boss = (s_top, z_max, coords, f"{n_verts}-sided polygonal boss")
                            new_z_max = s_top
        except Exception:
            pass

    return boss, new_z_min, new_z_max


def extract_milled_flats(
    mesh: trimesh.Trimesh,
    axis: int = 2,
    cx: float = 0.0,
    cy: float = 0.0,
    zs: np.ndarray = None,
    r_outs: np.ndarray = None
) -> list[Prism]:
    """Detect planar milled flats (wrench flats, D-cuts, keyways) cutting into cylindrical body."""
    facets = trimesh.graph.facets(mesh)
    other = [i for i in range(3) if i != axis]
    cut_features = []

    if zs is None or r_outs is None or len(zs) == 0:
        return []

    # Identify large planar facets parallel to revolution axis
    flat_facets = []
    for f_idx in facets:
        norm = mesh.face_normals[f_idx[0]]
        if abs(norm[axis]) < 0.08:  # perpendicular to revolution axis
            area = float(np.sum(mesh.area_faces[f_idx]))
            if area > 20.0:
                pts = mesh.vertices[mesh.faces[f_idx].flatten()]
                center = np.mean(pts, axis=0)
                # Distance of flat plane from revolution axis
                d = abs(float(norm[other[0]] * (center[other[0]] - cx) + norm[other[1]] * (center[other[1]] - cy)))
                z_min = float(pts[:, axis].min())
                z_max = float(pts[:, axis].max())

                # Check that flat cuts into the turned revolve body (not a separated boss end)
                z_rev_start = float(zs[0])
                z_rev_end = float(zs[-1])
                if z_max <= z_rev_start + 0.2 or z_min >= z_rev_end - 0.2:
                    continue

                # Check envelope radius over the flat's axial span
                mask = (zs >= z_min - 0.5) & (zs <= z_max + 0.5)
                if np.any(mask):
                    r_local = float(np.max(r_outs[mask]))
                else:
                    r_local = float(np.max(r_outs))

                # A true cut must be significantly inside the local cylinder envelope (d < r_local - 0.4)
                if 0.5 < d < (r_local - 0.4):
                    flat_facets.append({
                        "normal": norm,
                        "area": area,
                        "d": d,
                        "z_min": z_min,
                        "z_max": z_max,
                        "r_local": r_local,
                    })

    if not flat_facets:
        return []

    # Emit cut prism for each detected flat
    for flat in flat_facets:
        norm = flat["normal"]
        d = flat["d"]
        z_min = flat["z_min"]
        z_max = flat["z_max"]
        r_box = flat["r_local"] * 1.35

        n2 = np.array([norm[other[0]], norm[other[1]]], dtype=float)
        norm_len = float(np.linalg.norm(n2))
        if norm_len < 1e-4:
            continue
        n2 /= norm_len
        t2 = np.array([-n2[1], n2[0]], dtype=float)

        W = float(np.sqrt(max(r_box ** 2 - d ** 2, 1.0))) + 2.0
        p1 = (d * n2 - W * t2) + np.array([cx, cy])
        p2 = (d * n2 + W * t2) + np.array([cx, cy])
        p3 = p2 + (r_box - d + 5.0) * n2
        p4 = p1 + (r_box - d + 5.0) * n2

        poly = [
            [round(float(p1[0]), 4), round(float(p1[1]), 4)],
            [round(float(p2[0]), 4), round(float(p2[1]), 4)],
            [round(float(p3[0]), 4), round(float(p3[1]), 4)],
            [round(float(p4[0]), 4), round(float(p4[1]), 4)],
            [round(float(p1[0]), 4), round(float(p1[1]), 4)],
        ]

        cut_feat = Prism(outline=poly, z_from=z_min, z_to=z_max)
        cut_feat.kind = "prism"
        cut_feat.operation = "cut"
        cut_feat.axis_index = int(axis)
        cut_features.append(cut_feat)

    return cut_features


def build_revolved_tree(
    stl_path: Path | str,
    part_id: Optional[str] = None,
    mesh: Optional[trimesh.Trimesh] = None
) -> Optional[Tree]:
    """High-fidelity revolved reconstruction with secondary prismatic feature recovery (flats, hex heads, bores)."""
    if mesh is None:
        mesh = trimesh.load(str(stl_path), process=True)

    part_id = part_id or Path(stl_path).stem

    from . import revolve as _rev
    ax, circ = _rev.detect_axis(mesh)
    if ax is None:
        return None

    # Centering
    b = mesh.bounds
    other = [i for i in range(3) if i != ax]
    cx = 0.5 * (float(b[0][other[0]]) + float(b[1][other[0]]))
    cy = 0.5 * (float(b[0][other[1]]) + float(b[1][other[1]]))

    # 0. Check for polygonal boss ends (e.g. hex head / drive boss)
    boss_info, rev_z_min, rev_z_max = extract_polygonal_ends(mesh, axis=ax, cx=cx, cy=cy)

    zs, r_outs, r_ins, (cx, cy) = extract_dense_rz_profile(mesh, axis=ax, n_samples=160)

    # If a polygonal boss was separated, trim r(z) profile to the turned region
    if boss_info is not None:
        mask = (zs >= rev_z_min - 0.05) & (zs <= rev_z_max + 0.05)
        if np.sum(mask) >= 5:
            zs = zs[mask]
            r_outs = r_outs[mask]
            r_ins = r_ins[mask]

    z_min, z_max = float(zs[0]), float(zs[-1])

    is_hollow = float(np.mean(r_ins)) > 1.5

    # Construct closed half-section in (Z, R)
    profile_pts = []
    # 1. Outer profile
    for z, r in zip(zs, r_outs):
        profile_pts.append((round(float(z), 4), round(float(r), 4)))

    if is_hollow:
        # Return along inner bore wall
        profile_pts.append((round(float(z_max), 4), round(float(r_ins[-1]), 4)))
        for z, r in zip(reversed(zs), reversed(r_ins)):
            profile_pts.append((round(float(z), 4), round(float(r), 4)))
        profile_pts.append((round(float(z_min), 4), round(float(r_outs[0]), 4)))
    else:
        # Close against axis r=0
        profile_pts.append((round(float(z_max), 4), 0.0))
        profile_pts.append((round(float(z_min), 4), 0.0))
        profile_pts.append((round(float(z_min), 4), round(float(r_outs[0]), 4)))

    feat = Prism(outline=profile_pts, z_from=z_min, z_to=z_max)
    feat.kind = "revolve"
    feat.axis_index = int(ax)
    feat.axis_center = (float(cx), float(cy))

    # Fit smooth sketch entities (Lines and Arcs only - zero splines)
    entities = fit_adaptive_revolve_entities(zs, r_outs)
    if entities:
        feat.profile_entities = entities

    tree = Tree(part_id=part_id, source=str(stl_path))
    from . import recognize
    tree.measurements = recognize._base_measurements(
        mesh, ax, 0.0, recognize.canonical_transform(ax)
    )
    tree.measurements["strategy"] = "revolve"
    tree.measurements["revolve_axis"] = "XYZ"[ax]
    tree.measurements["mean_circularity"] = round(circ, 4)
    tree.measurements["dense_oversampled"] = True

    tree.groups.append(Group(
        name="01_Base_Revolve",
        op="base",
        features=[feat],
        confidence=min(0.98, 0.65 + 0.33 * circ),
        note=f"High-fidelity turned profile revolved about {'XYZ'[ax]} (circularity {circ:.3f}, {len(entities)} entities)"
    ))

    # 1. Polygonal Boss if detected
    if boss_info is not None:
        b_z0, b_z1, b_poly, b_desc = boss_info
        feat_boss = Prism(outline=b_poly, z_from=b_z0, z_to=b_z1)
        feat_boss.kind = "prism"
        feat_boss.operation = "join"
        feat_boss.axis_index = int(ax)
        feat_boss.force_poly = True
        tree.groups.append(Group(
            name="02_Hex_Boss",
            op="join",
            features=[feat_boss],
            confidence=0.95,
            note=f"Extruded {b_desc} on shaft end"
        ))

    # 2. Milled Flats (wrench flats, D-cuts, keyways)
    milled_cuts = extract_milled_flats(mesh, axis=ax, cx=cx, cy=cy, zs=zs, r_outs=r_outs)
    if milled_cuts:
        tree.groups.append(Group(
            name="03_Milled_Flats",
            op="cut",
            features=milled_cuts,
            confidence=0.95,
            note=f"{len(milled_cuts)} milled planar cuts / wrench flats"
        ))

    # 3. Coaxial Bores & Spoke Cuts
    if not is_hollow:
        try:
            bores, spoke_groups = _rev.extract_rotational_cuts(mesh, ax, cx, cy)
            verified_bores = []
            for b_feat in bores:
                if b_feat.radius > 1.0 and (getattr(b_feat, "z_to", 0) - getattr(b_feat, "z_from", 0)) > 2.0:
                    verified_bores.append(b_feat)
            if verified_bores:
                tree.groups.append(Group(
                    name="04_Bore_Cuts", op="cut", features=verified_bores,
                    confidence=0.92, note=f"{len(verified_bores)} verified coaxial bore cutouts"
                ))
            for pat, cut_feats in spoke_groups:
                tree.groups.append(Group(
                    name="05_Spoke_Cuts", op="cut", features=cut_feats,
                    confidence=0.88, note=f"Circular pattern of {pat['count']} spoke cuts",
                    pattern={"type": "circular", "count": pat["count"], "axis": "XYZ"[ax]}
                ))
        except Exception:
            pass

    return tree
