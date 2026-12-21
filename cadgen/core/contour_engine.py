"""
contour_engine.py
====================================================================
Contour Nesting Containment Tree, Depth Semantics & Native Curve Fitting.

Solves the core representation problem where 2D relief, artwork, logos,
and lettering (e.g. flower, LOVE models) were flattened into generic
pockets/holes and giant faceted polylines.

Key capabilities:
  1. Containment Tree:
     outer solid boundary -> nested holes / raised regions / engravings -> islands.
  2. Role Classification:
     - outer_boundary: outermost perimeter of base or relief
     - through_hole: true penetration from top to bottom
     - raised_region: positive additive feature (petals, raised lettering)
     - engraving: negative subtractive feature on top face (leaf veins, deboss)
     - island: positive feature retained inside a pocket/cutout
  3. Curve Fitting:
     Decomposes outlines into native LINE, CIRCULAR ARC, and B-SPLINE
     entities, preserving smooth curves without polyline faceting.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon


@dataclass
class ContourNode:
    """A single contour in a 2D containment hierarchy."""
    id: str
    outline: list[list[float]]
    area: float
    bbox: tuple[float, float, float, float]  # minx, miny, maxx, maxy
    z_from: float
    z_to: float
    role: str  # "outer_boundary", "through_hole", "raised_region", "engraving", "island"
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    level: int = 0
    entities: Optional[list[dict]] = None
    holes: list[list[list[float]]] = field(default_factory=list)


def fit_circle_taubin(pts: np.ndarray) -> Optional[Tuple[float, float, float, float]]:
    """Unbiased algebraic circle fit via Taubin's method. Returns (cx, cy, r, rms)."""
    p = np.asarray(pts, dtype=float)
    if len(p) < 3:
        return None
    x, y = p[:, 0], p[:, 1]
    mx, my = float(x.mean()), float(y.mean())
    u, v = x - mx, y - my
    z = u * u + v * v
    zm = float(z.mean())
    if zm <= 0:
        return None
    z0 = (z - zm) / (2.0 * math.sqrt(zm))
    M = np.column_stack([z0, u, v])
    try:
        _, _, Vt = np.linalg.svd(M, full_matrices=False)
    except Exception:
        return None
    a = Vt[-1]
    a0 = a[0] / (2.0 * math.sqrt(zm))
    if abs(a0) < 1e-15:
        return None
    cu = -a[1] / (2.0 * a0)
    cv = -a[2] / (2.0 * a0)
    cx, cy = cu + mx, cv + my
    d = np.hypot(x - cx, y - cy)
    r = float(d.mean())
    if not np.isfinite(r) or r <= 0:
        return None
    rms = float(np.sqrt(np.mean((d - r) ** 2)))
    return float(cx), float(cy), r, rms


def line_rms(pts: np.ndarray) -> float:
    """Perpendicular root-mean-square distance of points from their best-fit line."""
    p = np.asarray(pts, dtype=float)
    if len(p) < 2:
        return 0.0
    d = p[-1] - p[0]
    n = np.linalg.norm(d)
    if n < 1e-12:
        return float(np.linalg.norm(p - p[0], axis=1).max())
    d = d / n
    v = p - p[0]
    perp = v - np.outer(v @ d, d)
    return float(np.sqrt(np.mean((perp ** 2).sum(axis=1))))


def decompose_outline_to_entities(
    outline: list[list[float]],
    tol: Optional[float] = None,
    min_arc_deg: float = 12.0
) -> list[dict]:
    """Decompose a closed 2D loop into native CAD sketch primitives (Lines, Arcs, Splines).

    Preserves geometric intent so that:
      - Circles stay SketchCircles (never hexagons or 30-line polylines)
      - Curved fillets stay native Arcs
      - Smooth organic contours (e.g. flower petals) become smooth B-splines
      - Straight edges remain clean Line segments
    """
    p = np.asarray(outline, dtype=float)
    if len(p) < 3:
        return []
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    if len(p) < 3:
        return []

    span = float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))) or 1.0
    if tol is None:
        tol = max(0.03, 0.005 * span)

    # Pre-simplify dense polygon contours to avoid checking hundreds of collinear micro-facets
    if len(p) > 50:
        try:
            poly = Polygon(p)
            simp = poly.simplify(tol * 0.4, preserve_topology=True)
            simp_coords = np.array(simp.exterior.coords)[:-1]
            if len(simp_coords) >= 4:
                p = simp_coords
        except Exception:
            pass

    # 1. Whole-loop circle check
    if len(p) >= 5:
        cf = fit_circle_taubin(p)
        if cf is not None:
            cx, cy, r, rms = cf
            dists = np.hypot(p[:, 0] - cx, p[:, 1] - cy)
            circ_ratio = float(np.std(dists) / (np.mean(dists) + 1e-6))
            min_pt = p.min(axis=0)
            max_pt = p.max(axis=0)
            spans = max_pt - min_pt
            diag = float(np.hypot(spans[0], spans[1]))

            # Hard sanity checks for a true closed circle:
            is_valid_circle = (
                rms <= tol * 1.5
                and circ_ratio <= 0.05
                and r <= 0.8 * diag
                and spans[0] >= 1.4 * r
                and spans[1] >= 1.4 * r
                and (min_pt[0] - 0.25 * r <= cx <= max_pt[0] + 0.25 * r)
                and (min_pt[1] - 0.25 * r <= cy <= max_pt[1] + 0.25 * r)
            )

            if is_valid_circle:
                angles = np.sort(np.arctan2(p[:, 1] - cy, p[:, 0] - cx))
                diffs = np.diff(angles)
                diffs = np.append(diffs, (angles[0] + 2.0 * math.pi) - angles[-1])
                if np.max(diffs) <= math.radians(100):
                    n_v = len(p)
                    r_corrected = r / math.cos(math.pi / n_v) if n_v >= 5 else r
                    return [{
                        "type": "circle",
                        "cx": round(cx, 4),
                        "cy": round(cy, 4),
                        "r": round(r_corrected, 4),
                        "rms": round(rms, 4),
                    }]


    # 2. Segment loop into Lines, Arcs, and Splines
    n = len(p)
    entities = []
    start = 0
    guard = 0
    while start < n and guard < 4 * n:
        guard += 1
        best_line = None
        best_arc = None

        max_lookahead = min(start + 45, n + 1)
        for end in range(start + 2, max_lookahead):
            idx = [(i % n) for i in range(start, end + 1)]
            run = p[idx]
            lr = line_rms(run)
            if lr <= tol:
                best_line = ("line", end, run, lr)

            cf = fit_circle_taubin(run)
            if cf is not None:
                cx, cy, r, rms = cf
                chord = float(np.hypot(run[-1][0] - run[0][0], run[-1][1] - run[0][1]))
                half = min(chord / 2.0, r)
                sagitta = r - math.sqrt(max(r * r - half * half, 0.0))
                if rms <= tol and r < 10.0 * span and sagitta >= 0.4 * tol:
                    a1 = math.atan2(run[0][1] - cy, run[0][0] - cx)
                    a2 = math.atan2(run[-1][1] - cy, run[-1][0] - cx)
                    diff_deg = math.degrees(abs((a2 - a1 + math.pi) % (2 * math.pi) - math.pi))
                    if diff_deg >= min_arc_deg:
                        best_arc = ("arc", end, run, rms, cx, cy, r)

            if best_line is None and best_arc is None and (end - start > 4):
                break
            if best_line and end > best_line[1] + 2 and (best_arc is None or end > best_arc[1] + 2):
                break

        # Preference: prefer arc if arc covers more points or shows distinct sweep
        chosen = None
        if best_arc and best_line:
            if best_arc[1] >= best_line[1] + 1:
                chosen = best_arc
            else:
                chosen = best_line
        elif best_arc:
            chosen = best_arc
        elif best_line:
            chosen = best_line

        if chosen is None:
            # Fallback: check if smooth run can form a spline or single line
            if start + 4 <= n:
                spline_run = p[start:min(start + 8, n)]
                if len(spline_run) >= 4:
                    pts_spline = [[round(float(pt[0]), 4), round(float(pt[1]), 4)] for pt in spline_run]
                    entities.append({"type": "spline", "points": pts_spline})
                    start += len(spline_run) - 1
                    continue

            a, b = p[start % n], p[(start + 1) % n]
            entities.append({
                "type": "line",
                "p1": [round(float(a[0]), 4), round(float(a[1]), 4)],
                "p2": [round(float(b[0]), 4), round(float(b[1]), 4)],
                "rms": 0.0
            })
            start += 1
            continue

        if chosen[0] == "line":
            _, end, run, lr = chosen
            entities.append({
                "type": "line",
                "p1": [round(float(run[0][0]), 4), round(float(run[0][1]), 4)],
                "p2": [round(float(run[-1][0]), 4), round(float(run[-1][1]), 4)],
                "rms": round(lr, 4)
            })
        else:
            _, end, run, rms, cx, cy, r = chosen
            mid = run[len(run) // 2]
            entities.append({
                "type": "arc",
                "p1": [round(float(run[0][0]), 4), round(float(run[0][1]), 4)],
                "mid": [round(float(mid[0]), 4), round(float(mid[1]), 4)],
                "p2": [round(float(run[-1][0]), 4), round(float(run[-1][1]), 4)],
                "cx": round(cx, 4),
                "cy": round(cy, 4),
                "r": round(r, 4),
                "rms": round(rms, 4)
            })
        start = end

    return entities


def build_containment_hierarchy(
    polygons: list[Polygon],
    z_from: float,
    z_to: float,
    base_bottom_z: Optional[float] = None,
    is_additive: bool = True
) -> list[ContourNode]:
    """Build a nested containment tree from a collection of 2D polygons.

    Correctly identifies:
      Level 0: Outer perimeter (outer_boundary)
      Level 1: Inner cutouts / holes OR raised relief
      Level 2: Secondary features (islands or engravings inside pockets)
    """
    valid_polys = []
    for poly in polygons:
        if poly is None or poly.is_empty:
            continue
        if isinstance(poly, MultiPolygon):
            for sub in poly.geoms:
                if sub.area > 0.05:
                    valid_polys.append(sub)
        elif poly.area > 0.05:
            valid_polys.append(poly)

    if not valid_polys:
        return []

    # Sort largest area first so containers precede contents
    valid_polys.sort(key=lambda p: p.area, reverse=True)

    nodes: list[ContourNode] = []
    for idx, poly in enumerate(valid_polys):
        node_id = f"cnt_{idx:03d}"
        ext_coords = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in poly.exterior.coords[:-1]]
        hole_coords = [
            [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in hole.coords[:-1]]
            for hole in poly.interiors if len(hole.coords) >= 3
        ]
        minx, miny, maxx, maxy = poly.bounds
        node = ContourNode(
            id=node_id,
            outline=ext_coords,
            area=float(poly.area),
            bbox=(float(minx), float(miny), float(maxx), float(maxy)),
            z_from=float(z_from),
            z_to=float(z_to),
            role="outer_boundary",
            holes=hole_coords,
            entities=decompose_outline_to_entities(ext_coords)
        )
        nodes.append(node)

    # Establish parent-child containment
    for i in range(len(nodes)):
        poly_i = valid_polys[i]
        for j in range(i - 1, -1, -1):
            poly_j = valid_polys[j]
            # Check if poly_i is contained within poly_j
            if poly_j.contains(poly_i.representative_point()):
                nodes[i].parent_id = nodes[j].id
                nodes[i].level = nodes[j].level + 1
                nodes[j].children_ids.append(nodes[i].id)
                break

    # Determine semantic roles based on containment depth and Z boundaries
    for node in nodes:
        if node.level == 0:
            node.role = "outer_boundary" if is_additive else "engraving"
        elif node.level == 1:
            # Check if this loop penetrates through to the base bottom
            is_through = (base_bottom_z is not None and abs(node.z_from - base_bottom_z) < 0.15)
            if is_through:
                node.role = "through_hole"
            elif is_additive:
                node.role = "raised_region"
            else:
                node.role = "engraving"
        elif node.level % 2 == 0:
            # Even level nested inside odd level is an island
            node.role = "island"
        else:
            # Odd level nested inside an island is a relief recess / vein
            node.role = "engraving"

    return nodes
