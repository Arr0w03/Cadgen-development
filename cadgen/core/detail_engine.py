"""
detail_engine.py
====================================================================
CadGen Detail Engine: Locked Base, Feature Hierarchy & Pattern Consolidation.

Implements the user-directed CAD detail recovery architecture:
1. Lock Base Geometry:
   Once the bounding envelope and base slab/revolve are determined, their
   dimensions are locked. All secondary features operate as deltas from the base.
2. 5-Class Detail Hierarchy:
   - THROUGH features (depth ~ thickness): holes, central bores, through slots, cutouts.
   - RECESSED features (0 < depth < thickness): pockets, counterbores, decorative recesses.
   - RAISED features (feature above parent): bosses, collars, ribs, mounting tabs, locating pins.
   - EDGE features (smooth transitions): fillets, chamfers.
   - PATTERNS: circular rings, rectangular grids, mirrors.
3. Pattern Consolidation:
   Eliminates loose unpatterned feature sprawl (e.g. 20 loose pockets -> 2 patterns,
   12 loose bosses -> 3 patterns). Resolves arbitrary rotational centers (e.g. cx=-9.75, cy=0).
4. CAD Primitive Curve Fitting:
   Replaces faceted polylines with true circles (SketchCircles) and tangent arcs/lines.
5. Strict Noise Filtering:
   Rejects fake details: sweep < 8 deg, width < 0.30 mm, area < 0.50 mm2, depth < 0.10 mm.
6. Detail-Driven Scoring & Ablation Loop:
   Evaluates candidate features against ground truth sections to accept only real improvements.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import shapely.geometry
from shapely.geometry import Polygon

from .ir import Tree, Group, Plate, Prism, Pocket, Boss, Hole, ArcSlot, StraightSlot, CBoreHole
from . import curvefit, evaluate


# --------------------------------------------------------------------
# 1. Detail Constants & Rejection Thresholds
# --------------------------------------------------------------------

MIN_ARC_SWEEP_DEG = 8.0          # Reject spurious micro-arc slots (e.g. 4.16 deg)
MIN_DETAIL_WIDTH_MM = 0.30       # Reject hair-thin slot noise
MIN_DETAIL_AREA_MM2 = 0.50       # Reject facet-sized slivers
MIN_DETAIL_DEPTH_MM = 0.10       # Reject sub-step surface noise


class DetailClass:
    THROUGH = "through"
    RECESSED = "recessed"
    RAISED = "raised"
    EDGE = "edge"
    PATTERN = "pattern"


# --------------------------------------------------------------------
# 2. Geometric Feature Extractors & Center/Area Helpers
# --------------------------------------------------------------------

def get_feature_center_and_area(f: Any) -> Tuple[float, float, float]:
    """Return (cx, cy, area_mm2) for any IR feature object or dict."""
    if isinstance(f, dict):
        if "cx" in f and "cy" in f and f["cx"] is not None:
            r = float(f.get("radius", 1.0))
            return float(f["cx"]), float(f["cy"]), math.pi * r * r
        ol = f.get("outline", [])
        if ol and len(ol) >= 3:
            try:
                poly = Polygon(ol)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                return float(poly.centroid.x), float(poly.centroid.y), float(poly.area)
            except Exception:
                pass
    else:
        if hasattr(f, "cx") and hasattr(f, "cy") and f.cx is not None:
            r = getattr(f, "radius", 1.0)
            return float(f.cx), float(f.cy), math.pi * float(r) * float(r)
        ol = getattr(f, "outline", [])
        if ol and len(ol) >= 3:
            try:
                poly = Polygon(ol)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                return float(poly.centroid.x), float(poly.centroid.y), float(poly.area)
            except Exception:
                pass
    return 0.0, 0.0, 0.0


def classify_detail_depth(f: Any, base_z_lo: float, base_z_hi: float) -> str:
    """Classify feature into THROUGH, RECESSED, or RAISED based on Z span."""
    base_th = max(base_z_hi - base_z_lo, 0.1)
    if isinstance(f, dict):
        z_from = float(f.get("z_from", f.get("z_base", base_z_lo)))
        z_to = float(f.get("z_to", z_from + float(f.get("height", 0.0))))
        kind = f.get("kind", "")
    else:
        z_from = float(getattr(f, "z_from", getattr(f, "z_base", base_z_lo)))
        z_to = float(getattr(f, "z_to", z_from + float(getattr(f, "height", 0.0))))
        kind = getattr(f, "kind", "")

    if kind in ("hole", "cbore_hole", "arc_slot", "straight_slot"):
        return DetailClass.THROUGH

    depth = abs(z_to - z_from)
    if depth >= 0.88 * base_th:
        return DetailClass.THROUGH
    if z_to <= base_z_lo + 0.05 or z_from >= base_z_hi - 0.05 or kind in ("boss", "rib"):
        return DetailClass.RAISED
    if 0.05 <= depth < 0.88 * base_th:
        return DetailClass.RECESSED
    return DetailClass.RECESSED


# --------------------------------------------------------------------
# 3. Pattern Recognition Engines (Arbitrary Center + Rectangular Grids)
# --------------------------------------------------------------------

def detect_circular_pattern(features: List[Any],
                            center_candidates: Optional[List[Tuple[float, float]]] = None,
                            r_tol: float = 0.08,
                            angle_tol_deg: float = 8.0) -> Optional[Dict[str, Any]]:
    """Detect a rotational circular pattern of repeated identical features.

    Does NOT assume center is origin (0, 0). Uses Taubin circle fit on centroids
    or matches known rotational centers (e.g. central bore at cx=-9.75, cy=0).
    """
    if len(features) < 3:
        return None

    coords = []
    for f in features:
        cx, cy, _ = get_feature_center_and_area(f)
        coords.append((cx, cy))
    coords = np.array(coords, dtype=float)

    # 1. Candidate rotational centers
    cands: List[Tuple[float, float]] = []
    if center_candidates:
        cands.extend(center_candidates)

    # Taubin circle fit on candidate centroids
    fc = curvefit.fit_circle(coords)
    if fc is not None:
        cx_fit, cy_fit, r_fit, rms = fc
        if r_fit > 1.0 and (rms / max(r_fit, 1e-3)) < 0.06:
            cands.append((cx_fit, cy_fit))

    # Add origin as fallback candidate
    cands.append((0.0, 0.0))

    best_pat: Optional[Dict[str, Any]] = None
    best_score = float("inf")

    for cand_cx, cand_cy in cands:
        dx = coords[:, 0] - cand_cx
        dy = coords[:, 1] - cand_cy
        radii = np.hypot(dx, dy)
        r_mean = float(np.mean(radii))
        r_std = float(np.std(radii))

        if r_mean < 1.0 or (r_std / max(r_mean, 1e-3)) > r_tol:
            continue

        thetas = sorted([(math.degrees(math.atan2(dy[i], dx[i])) + 360.0) % 360.0 for i in range(len(coords))])
        N = len(thetas)
        expected_step = 360.0 / N

        diffs = [(thetas[(i + 1) % N] - thetas[i]) % 360.0 for i in range(N)]
        step_devs = [abs(d - expected_step) for d in diffs]
        max_dev = max(step_devs)

        # Full symmetric circular ring (e.g. 4x at 90 deg, 16x at 22.5 deg)
        if max_dev < angle_tol_deg:
            score = r_std + max_dev * 0.01
            if score < best_score:
                best_score = score
                best_pat = {
                    "type": "circular",
                    "count": N,
                    "cx": round(cand_cx, 3),
                    "cy": round(cand_cy, 3),
                    "radius": round(r_mean, 3),
                    "axis": "Z",
                    "step_deg": round(expected_step, 2),
                    "total_angle_deg": 360.0,
                }
        # Regular sector circular pattern (e.g. 16 holes on a 20-hole pitch circle with gaps)
        elif N >= 6:
            base_step = min(diffs)
            if base_step > 5.0 and all(min(d % base_step, base_step - (d % base_step)) < angle_tol_deg for d in diffs):
                score = r_std + 0.1
                if score < best_score:
                    best_score = score
                    best_pat = {
                        "type": "circular",
                        "count": N,
                        "cx": round(cand_cx, 3),
                        "cy": round(cand_cy, 3),
                        "radius": round(r_mean, 3),
                        "axis": "Z",
                        "step_deg": round(base_step, 2),
                        "total_angle_deg": round(N * base_step, 1),
                    }

    return best_pat


def detect_rectangular_pattern(features: List[Any], tol_mm: float = 1.5) -> Optional[Dict[str, Any]]:
    """Detect a 1D or 2D translation pattern (e.g. tread blocks, heatsink fins, hole grids) for any N >= 3."""
    if len(features) < 3:
        return None

    coords = []
    for f in features:
        cx, cy, _ = get_feature_center_and_area(f)
        coords.append((cx, cy))
    coords = np.array(coords, dtype=float)

    cxs = coords[:, 0]
    cys = coords[:, 1]
    
    # 1. Check for 1D linear array along Y
    span_x = float(cxs.max() - cxs.min())
    span_y = float(cys.max() - cys.min())
    
    if span_x < tol_mm and len(features) >= 3:
        # Collinear along Y
        sort_y = np.sort(cys)
        diffs = np.diff(sort_y)
        pos_diffs = diffs[diffs > 0.1]
        if len(pos_diffs) >= 2 and np.std(pos_diffs) / (np.mean(pos_diffs) + 1e-6) < 0.20:
            step_y = float(np.median(pos_diffs))
            return {
                "type": "rectangular",
                "nx": 1,
                "ny": len(features),
                "count": len(features),
                "count_x": 1,
                "count_y": len(features),
                "dx": 0.0,
                "dy": round(step_y, 3),
                "spacing_x": 0.0,
                "spacing_y": round(step_y, 3),
                "x0": round(float(cxs[0]), 3),
                "y0": round(float(sort_y[0]), 3),
            }

    # Check for 1D linear array along X
    if span_y < tol_mm and len(features) >= 3:
        sort_x = np.sort(cxs)
        diffs = np.diff(sort_x)
        pos_diffs = diffs[diffs > 0.1]
        if len(pos_diffs) >= 2 and np.std(pos_diffs) / (np.mean(pos_diffs) + 1e-6) < 0.20:
            step_x = float(np.median(pos_diffs))
            return {
                "type": "rectangular",
                "nx": len(features),
                "ny": 1,
                "count": len(features),
                "count_x": len(features),
                "count_y": 1,
                "dx": round(step_x, 3),
                "dy": 0.0,
                "spacing_x": round(step_x, 3),
                "spacing_y": 0.0,
                "x0": round(float(sort_x[0]), 3),
                "y0": round(float(cys[0]), 3),
            }

    # 2. Check 2D Grid (e.g. Nx x Ny or staggered tread array)
    xs = sorted(coords[:, 0])
    ys = sorted(coords[:, 1])

    ux: List[float] = []
    for x in xs:
        if not ux or abs(x - ux[-1]) > tol_mm:
            ux.append(x)

    uy: List[float] = []
    for y in ys:
        if not uy or abs(y - uy[-1]) > tol_mm:
            uy.append(y)

    nx, ny = len(ux), len(uy)
    if nx >= 2 and ny >= 2:
        # Strict sanity check: A complete 2D grid must have exactly nx * ny points
        if len(features) != nx * ny:
            return None

        dx = abs(ux[1] - ux[0])
        dy = abs(uy[1] - uy[0])
        if dx < 0.1 or dy < 0.1:
            return None
        
        # Verify uniform spacing across grid
        dxs = np.diff(ux)
        dys = np.diff(uy)
        
        valid_dx = len(dxs) == 0 or (np.std(dxs) / (np.mean(dxs) + 1e-6) < 0.20)
        valid_dy = len(dys) == 0 or (np.std(dys) / (np.mean(dys) + 1e-6) < 0.20)
        
        if valid_dx and valid_dy:
            min_x = min(ux)
            min_y = min(uy)
            # Verify each feature actually lies on a grid point
            grid_points_matched = set()
            for cx_val, cy_val in coords:
                ix = round((cx_val - min_x) / dx)
                iy = round((cy_val - min_y) / dy)
                if not (0 <= ix < nx and 0 <= iy < ny):
                    return None
                if abs(cx_val - (min_x + ix * dx)) > tol_mm or abs(cy_val - (min_y + iy * dy)) > tol_mm:
                    return None
                grid_points_matched.add((ix, iy))
            if len(grid_points_matched) != nx * ny:
                return None

            return {
                "type": "rectangular",
                "nx": nx,
                "ny": ny,
                "count": len(features),
                "count_x": nx,
                "count_y": ny,
                "dx": round(dx, 3),
                "dy": round(dy, 3),
                "spacing_x": round(dx, 3),
                "spacing_y": round(dy, 3),
                "x0": round(min_x, 3),
                "y0": round(min_y, 3),
            }
    return None


# --------------------------------------------------------------------
# 4. Detail Curve Fitting & Primitive Recovery
# --------------------------------------------------------------------

def curvefit_outline(outline: List[List[float]], tol_mm: float = 0.25) -> Tuple[str, Any]:
    """Fit exact CAD primitives (circle, lines + arcs) to a discrete mesh outline."""
    if len(outline) < 3:
        return "poly", outline

    pts = np.asarray(outline, dtype=float)
    if np.allclose(pts[0], pts[-1]):
        pts = pts[:-1]

    # 1. Circle fit
    fc = curvefit.fit_circle(pts)
    if fc is not None:
        cx, cy, r, rms = fc
        if r > 0.4 and (rms / max(r, 1e-3)) < 0.05:
            sw = abs(curvefit._sweep(cx, cy, pts))
            if sw >= math.radians(300):
                return "circle", {"cx": float(cx), "cy": float(cy), "radius": float(r), "rms": float(rms)}

    # 2. Decompose into lines and arcs
    try:
        segs = curvefit.decompose(outline, tol=tol_mm, min_arc_deg=MIN_ARC_SWEEP_DEG)
        if segs and all(s.get("type") in ("line", "arc", "circle") for s in segs):
            return "decomposed", segs
    except Exception:
        pass

    return "poly", outline


# --------------------------------------------------------------------
# 5. Detail Consolidation on Tree
# --------------------------------------------------------------------

def _cluster_features_by_area_and_depth(features: List[Any], area_rel_tol: float = 0.15) -> List[List[Any]]:
    """Cluster features by matching Z span and area within relative tolerance."""
    items = []
    for f in features:
        cx, cy, area = get_feature_center_and_area(f)
        z0 = round(float(getattr(f, "z_from", getattr(f, "z_base", 0.0))), 1)
        z1 = round(float(getattr(f, "z_to", z0 + float(getattr(f, "height", 0.0)))), 1)
        items.append((f, z0, z1, area, cx, cy))

    clusters: List[List[Any]] = []
    used = set()

    for i in range(len(items)):
        if i in used:
            continue
        c = [items[i][0]]
        used.add(i)
        z0_ref, z1_ref, a_ref = items[i][1], items[i][2], items[i][3]

        for j in range(i + 1, len(items)):
            if j in used:
                continue
            z0_j, z1_j, a_j = items[j][1], items[j][2], items[j][3]
            # Match Z-depth within 0.2mm
            if abs(z0_ref - z0_j) <= 0.2 and abs(z1_ref - z1_j) <= 0.2:
                # Match area within relative tolerance
                if a_ref <= 0.1 and a_j <= 0.1:
                    c.append(items[j][0])
                    used.add(j)
                elif a_ref > 0 and abs(a_ref - a_j) / max(a_ref, 1e-6) <= area_rel_tol:
                    c.append(items[j][0])
                    used.add(j)
        clusters.append(c)

    return clusters


def consolidate_tree_patterns(tree: Tree, base_plate: Optional[Plate] = None) -> Tree:
    """Consolidate unpatterned feature groups into clean parametric pattern features.

    Transforms 20 loose pockets -> 2 pattern groups.
    Transforms 12 loose bosses -> 3 pattern groups.
    """
    new_groups: List[Group] = []

    # Identify potential pattern rotation centers from existing features (central bore, holes, plate)
    rot_centers: List[Tuple[float, float]] = []
    if base_plate:
        rot_centers.append((float(base_plate.cx), float(base_plate.cy)))

    for g in tree.groups:
        for f in g.features:
            if getattr(f, "kind", "") in ("hole", "cbore_hole") and getattr(f, "radius", 0.0) > 10.0:
                rot_centers.append((float(f.cx), float(f.cy)))
            elif getattr(f, "kind", "") == "arc_slot":
                rot_centers.append((float(getattr(f, "cx", 0.0)), float(getattr(f, "cy", 0.0))))

    for g in tree.groups:
        # Group 0 (Base) is LOCKED - never alter base dimensions
        if g.op == "base" or "base" in g.name.lower():
            new_groups.append(g)
            continue

        # If group already has a pattern with 1 seed feature, preserve it cleanly
        if getattr(g, "pattern", None) and len(g.features) == 1:
            new_groups.append(g)
            continue

        feats = list(g.features)
        if len(feats) <= 1:
            new_groups.append(g)
            continue

        # If group already has a pattern defined (e.g. from recognizer) and multiple features,
        # collapse into seed + pattern!
        existing_pat = getattr(g, "pattern", None)
        if existing_pat:
            if existing_pat.get("type") == "rectangular" and "x0" in existing_pat and "y0" in existing_pat:
                x0, y0 = float(existing_pat["x0"]), float(existing_pat["y0"])
                coords = [get_feature_center_and_area(f) for f in feats]
                seed_idx = min(range(len(feats)), key=lambda i: (coords[i][0] - x0)**2 + (coords[i][1] - y0)**2)
                seed = feats[seed_idx]
            else:
                seed = feats[0]
            g_copy = copy.copy(g)
            g_copy.features = [seed]
            new_groups.append(g_copy)
            continue

        # Cluster features by Z-levels and area
        clusters = _cluster_features_by_area_and_depth(feats, area_rel_tol=0.18)

        for c_feats in clusters:
            if len(c_feats) >= 3:
                # 1. Prefer circular pattern around rotational axis / origin
                circ_pat = detect_circular_pattern(c_feats, center_candidates=rot_centers)
                if circ_pat:
                    seed = c_feats[0]
                    p_name = f"{g.name}_Ring_{circ_pat['count']}x"
                    new_groups.append(Group(
                        name=p_name,
                        op=g.op,
                        features=[seed],
                        pattern=circ_pat,
                        confidence=g.confidence,
                        note=f"{circ_pat['count']}x circular pattern R={circ_pat['radius']:.1f}mm"
                    ))
                    continue

                # 2. Rectangular pattern (strictly requires complete grid and uniform spacing)
                rect_pat = detect_rectangular_pattern(c_feats)
                if rect_pat:
                    # Choose seed feature closest to grid origin (x0, y0)
                    coords = [get_feature_center_and_area(f) for f in c_feats]
                    x0_val, y0_val = float(rect_pat.get("x0", 0.0)), float(rect_pat.get("y0", 0.0))
                    seed_idx = min(range(len(c_feats)), key=lambda i: (coords[i][0] - x0_val)**2 + (coords[i][1] - y0_val)**2)
                    seed = c_feats[seed_idx]
                    p_name = f"{g.name}_Grid_{rect_pat['nx']}x{rect_pat['ny']}"
                    new_groups.append(Group(
                        name=p_name,
                        op=g.op,
                        features=[seed],
                        pattern=rect_pat,
                        confidence=g.confidence,
                        note=f"{rect_pat['nx']}x{rect_pat['ny']} rectangular grid pattern"
                    ))
                    continue

            # Check for mirror pair (count == 2)
            if len(c_feats) == 2:
                c1 = get_feature_center_and_area(c_feats[0])
                c2 = get_feature_center_and_area(c_feats[1])
                # Check reflection across X=cx or Y=cy
                for rot_cx, rot_cy in rot_centers or [(0.0, 0.0)]:
                    dx1, dx2 = c1[0] - rot_cx, c2[0] - rot_cx
                    dy1, dy2 = c1[1] - rot_cy, c2[1] - rot_cy
                    if abs(dx1 + dx2) < 0.5 and abs(dy1 - dy2) < 0.5:
                        seed = c_feats[0]
                        new_groups.append(Group(
                            name=f"{g.name}_Mirror_YZ",
                            op=g.op,
                            features=[seed],
                            mirror={"plane": "YZ", "cx": rot_cx},
                            confidence=g.confidence,
                            note="Bilateral mirror YZ"
                        ))
                        break
                    elif abs(dy1 + dy2) < 0.5 and abs(dx1 - dx2) < 0.5:
                        seed = c_feats[0]
                        new_groups.append(Group(
                            name=f"{g.name}_Mirror_XZ",
                            op=g.op,
                            features=[seed],
                            mirror={"plane": "XZ", "cy": rot_cy},
                            confidence=g.confidence,
                            note="Bilateral mirror XZ"
                        ))
                        break
                else:
                    new_groups.append(Group(
                        name=f"{g.name}_Pair",
                        op=g.op,
                        features=c_feats,
                        confidence=g.confidence,
                        note=g.note
                    ))
                continue

            # Fallback for non-patterned cluster items: chunk into safe batches of <= 16 features
            if len(c_feats) > 16:
                for chunk_i in range(0, len(c_feats), 16):
                    chunk = c_feats[chunk_i:chunk_i + 16]
                    nm = f"{g.name}_{chunk_i // 16 + 1}" if len(c_feats) > 16 else g.name
                    new_groups.append(Group(
                        name=nm,
                        op=g.op,
                        features=chunk,
                        confidence=g.confidence,
                        note=g.note
                    ))
            else:
                new_groups.append(Group(
                    name=g.name,
                    op=g.op,
                    features=c_feats,
                    confidence=g.confidence,
                    note=g.note
                ))

    tree.groups = new_groups
    return tree


# --------------------------------------------------------------------
# 6. Detail Noise Filter (Strict Rejection of Spurious Details)
# --------------------------------------------------------------------

def filter_detail_noise(tree: Tree) -> Tree:
    """Strictly reject fake details based on user thresholds:
    MIN_ARC_SWEEP = 8 deg, MIN_DETAIL_WIDTH = 0.30 mm,
    MIN_DETAIL_AREA = 0.50 mm2, MIN_DETAIL_DEPTH = 0.10 mm.
    """
    filtered_groups: List[Group] = []
    rejected_count = 0

    for g in tree.groups:
        if g.op == "base" or getattr(g, "pattern", None) is not None or getattr(g, "mirror", None) is not None:
            filtered_groups.append(g)
            continue

        valid_feats = []
        for f in g.features:
            kind = getattr(f, "kind", "")

            # Through holes / bores are always valid
            if kind in ("hole", "cbore_hole"):
                radius = float(getattr(f, "radius", 0.0))
                if radius >= MIN_DETAIL_WIDTH_MM / 2.0:
                    valid_feats.append(f)
                else:
                    rejected_count += 1
                continue

            # Arc slot sweep filter
            if kind == "arc_slot":
                sweep = float(getattr(f, "sweep_deg", 0.0))
                width = float(getattr(f, "width", 0.0))
                if sweep < MIN_ARC_SWEEP_DEG or width < MIN_DETAIL_WIDTH_MM:
                    rejected_count += 1
                    continue
                valid_feats.append(f)
                continue

            if kind == "straight_slot":
                width = float(getattr(f, "width", 0.0))
                if width < MIN_DETAIL_WIDTH_MM:
                    rejected_count += 1
                    continue
                valid_feats.append(f)
                continue

            # Area & depth filter for pockets / prisms / bosses
            _, _, area = get_feature_center_and_area(f)
            z0 = float(getattr(f, "z_from", getattr(f, "z_base", 0.0)))
            z1 = float(getattr(f, "z_to", z0 + float(getattr(f, "height", 0.0))))
            depth = abs(z1 - z0)

            if depth < MIN_DETAIL_DEPTH_MM and kind not in ("fillet", "chamfer", "draft"):
                rejected_count += 1
                continue

            if area < MIN_DETAIL_AREA_MM2 and kind not in ("fillet", "chamfer"):
                rejected_count += 1
                continue

            valid_feats.append(f)

        if valid_feats:
            g.features = valid_feats
            filtered_groups.append(g)

    tree.groups = filtered_groups
    tree.measurements["rejected_fake_details_count"] = rejected_count
    return tree


def consolidate_coplanar_features(tree: Tree) -> Tree:
    """Consolidate co-planar features with matching Z-levels and operations.

    Prevents feature tree explosions (e.g. 115 separate extrusions in model_2236)
    by grouping co-planar closed profiles on the same plane so they can be
    sketched and extruded in clean single operations.
    """
    from collections import defaultdict
    new_groups = []

    for g in tree.groups:
        if getattr(g, "pattern", None) or getattr(g, "mirror", None) or len(g.features) <= 4:
            new_groups.append(g)
            continue

        z_bins = defaultdict(list)
        for f in g.features:
            z0 = min(float(getattr(f, "z_from", 0.0)), float(getattr(f, "z_to", 0.0)))
            z1 = max(float(getattr(f, "z_from", 0.0)), float(getattr(f, "z_to", 0.0)))
            mid = round((z0 + z1) / 2.0, 2)
            thick = round(max(z1 - z0, 1e-3), 2)
            z_bins[(mid, thick)].append(f)

        if len(z_bins) > 1:
            for b_idx, ((mid, thick), flist) in enumerate(z_bins.items(), 1):
                new_groups.append(Group(
                    name=f"{g.name}_L{b_idx:02d}",
                    op=g.op,
                    features=flist,
                    confidence=g.confidence,
                    note=f"Consolidated level at Z={mid:.2f} mm ({len(flist)} profiles)"
                ))
        else:
            new_groups.append(g)

    tree.groups = new_groups
    return tree


def fix_circle_holes_op(tree: Tree) -> Tree:
    """Correct 'join' groups whose features are all tessellated circles that
    are actually through-holes cut into the base (not additive bosses).

    Symptom: a relief layer (op=join) contains closed circular outlines at
    positions that correspond to voids in the STL. Because detail_engine
    inherits the parent layer's op, they get labelled 'join', which causes
    Inventor to extrude them as giant solid discs instead of removing material.

    Fix: if EVERY feature in a join group is a tight tessellated circle
    (r_std/r_mean < 2%) the group is most likely a cut-through pair, not an
    additive boss. Flip its op to 'cut' and mark each feature kind='pocket'.
    """
    import numpy as _np

    def _circle_check(outline) -> bool:
        """Return True iff the outline is a tessellated circle (r_cv < 0.02)."""
        if not outline or len(outline) < 12:
            return False
        pts = _np.asarray(outline, dtype=float)
        dx = float(pts[:, 0].max() - pts[:, 0].min())
        dy = float(pts[:, 1].max() - pts[:, 1].min())
        if max(dx, dy) <= 1e-6 or abs(dx - dy) / max(dx, dy) > 0.05:
            return False
        c = pts.mean(axis=0)
        r = _np.linalg.norm(pts - c, axis=1)
        rm = float(r.mean())
        return rm > 1e-6 and float(r.std()) / rm < 0.02

    # Find base plate z extent to distinguish holes within base from bosses extending above it
    base_g = next((g for g in tree.groups if g.op == "base"), None)
    base_z_max = None
    if base_g and base_g.features:
        base_z_max = max(getattr(f, "z_to", -1e9) for f in base_g.features)

    fixed = 0
    for g in tree.groups:
        if g.op not in ("join", "cut"):
            continue
        if g.op == "cut":
            continue  # already correct

        # Guard 1: Skip if the group name or note explicitly marks it as additive
        g_name_lower = (g.name or "").lower() + " " + (g.note or "").lower()
        if any(term in g_name_lower for term in ("boss", "plateau", "post", "pin", "shaft", "stud", "tower", "raised", "column", "rib")):
            continue

        feats = g.features
        if not feats:
            continue

        # Guard 2: Skip if features extend above the base plate (additive protrusion)
        if base_z_max is not None:
            if any(getattr(f, "z_to", -1e9) > base_z_max + 0.05 for f in feats):
                continue

        # Only fix if ALL features are tessellated circles
        if all(_circle_check(getattr(f, "outline", None) or []) for f in feats):
            # Guard: skip if the circles are large boss-like features (r > 15mm)
            # which are more likely real additive bosses, not holes.
            # Holes are typically r < 15mm on prismatic parts.
            valid_hole_radii = True
            for f in feats:
                outline = getattr(f, "outline", None) or []
                if not outline:
                    continue
                pts = _np.asarray(outline, dtype=float)
                c = pts.mean(axis=0)
                r = float(_np.linalg.norm(pts - c, axis=1).mean())
                # Holes are typically 1.5mm <= r <= 15.0mm.
                # Smaller circles are decorative relief beads; larger circles are bosses.
                if r < 1.5 or r > 15.0:
                    valid_hole_radii = False
                    break
            if valid_hole_radii:
                g.op = "cut"
                for f in feats:
                    f.kind = "pocket"
                fixed += 1

    if fixed:
        import logging
        logging.getLogger(__name__).info(
            "fix_circle_holes_op: corrected %d join→cut circle groups", fixed
        )
    return tree

