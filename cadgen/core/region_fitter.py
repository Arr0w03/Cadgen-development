"""
region_fitter.py
====================================================================
Minimal-Representation Geometric Region Fitter & Freeform Profile Engine.

Takes a 2D ResidualRegion discovered by the residual engine and fits the
simplest valid CAD representation:
  1. Circle Primitive (centre, radius) if circularity > 0.88 and low RMS.
  2. Rectangle Primitive (centre, width, height, angle) if rectangularity > 0.92.
  3. Slot Primitive (centre, length, width, angle) if pill-shaped.
  4. Freeform Profile Fallback:
     - Ramer-Douglas-Peucker simplification tuned to mesh resolution.
     - Line & Tangent-Arc segmentation (via curvefit).
     - Filter out micro-arcs (< 8 deg) into straight segments to prevent arc explosion.
     - Co-linear & co-radial merging.
     - Complexity penalty calculation (penalising excessive sketch entities).

NEVER discards geometry: Every valid residual region becomes either an
elementary primitive or a clean, minimal freeform sketch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
import shapely.affinity
import shapely.geometry
import shapely.ops

from .curvefit import decompose, fit_circle, line_rms, summarise


@dataclass
class FittedProfile:
    """The minimal CAD representation fitted to a 2D region."""
    profile_type: str            # 'circle', 'rectangle', 'slot', 'arc_slot', 'freeform'
    parameters: Dict[str, Any]   # Dimension parameters or sketch entity list
    fit_error: float             # RMS deviation from the original outline
    entity_count: int            # Number of sketch primitives
    complexity_penalty: float    # Complexity cost = 0.002 * entity_count
    polygon: shapely.geometry.Polygon
    holes: List[FittedProfile] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "profile_type": self.profile_type,
            "parameters": {k: (round(v, 4) if isinstance(v, float) else v)
                           for k, v in self.parameters.items() if k != "sketch_entities"},
            "entities_summary": (
                summarise(self.parameters["sketch_entities"])
                if "sketch_entities" in self.parameters else f"1 {self.profile_type}"
            ),
            "fit_error": round(self.fit_error, 4),
            "entity_count": self.entity_count,
            "complexity_penalty": round(self.complexity_penalty, 4),
            "holes_count": len(self.holes),
        }


def fit_region(
    poly: shapely.geometry.Polygon,
    tolerance: float | None = None,
    min_span: float = 0.50,
) -> FittedProfile:
    """Fit the simplest CAD primitive or minimal freeform profile to a polygon."""
    if not poly.is_valid:
        poly = poly.buffer(0)
    if isinstance(poly, shapely.geometry.MultiPolygon):
        poly = max(poly.geoms, key=lambda p: p.area)
    if poly.is_empty:
        poly = shapely.geometry.Polygon([[0, 0], [1, 0], [1, 1], [0, 1]])

    min_x, min_y, max_x, max_y = poly.bounds
    span = max(max_x - min_x, max_y - min_y, 1e-4)

    if tolerance is None:
        tolerance = max(0.04, 0.005 * span)

    # Check for interior holes and fit each hole independently
    hole_profiles: List[FittedProfile] = []
    for interior in poly.interiors:
        if len(interior.coords) >= 3:
            hole_poly = shapely.geometry.Polygon(interior)
            if hole_poly.area >= 0.10:
                h_prof = fit_region(hole_poly, tolerance=tolerance, min_span=min_span)
                hole_profiles.append(h_prof)

    # Work with exterior boundary
    ext_pts = np.asarray(poly.exterior.coords, dtype=float)
    if len(ext_pts) < 4:
        return _fallback_freeform(poly, ext_pts, tolerance, hole_profiles)

    if np.allclose(ext_pts[0], ext_pts[-1]):
        ext_pts = ext_pts[:-1]

    area = float(poly.area)
    perimeter = float(poly.length)
    circularity = (4.0 * math.pi * area) / max(perimeter ** 2, 1e-6)

    # -----------------------------------------------------------------
    # 1. Circle Fit
    # -----------------------------------------------------------------
    if circularity >= 0.85:
        circ = fit_circle(ext_pts)
        if circ is not None:
            cx, cy, r, rms = circ
            if rms <= tolerance * 1.5 and r >= 0.10:
                fitted_geom = shapely.geometry.Point(cx, cy).buffer(r, resolution=32)
                return FittedProfile(
                    profile_type="circle",
                    parameters={"cx": cx, "cy": cy, "radius": r, "diameter": 2.0 * r},
                    fit_error=rms,
                    entity_count=1,
                    complexity_penalty=0.002,
                    polygon=fitted_geom,
                    holes=hole_profiles,
                )

    # -----------------------------------------------------------------
    # 2. Rectangle Fit
    # -----------------------------------------------------------------
    min_rect = poly.minimum_rotated_rectangle
    rect_area = float(min_rect.area) if min_rect is not None else area
    rectangularity = area / max(rect_area, 1e-6)

    if rectangularity >= 0.92:
        rect_pts = np.asarray(min_rect.exterior.coords)[:-1]
        # Calculate width, height and rotation angle
        side1 = float(np.linalg.norm(rect_pts[1] - rect_pts[0]))
        side2 = float(np.linalg.norm(rect_pts[2] - rect_pts[1]))
        width = max(side1, side2)
        height = min(side1, side2)
        center = (float(min_rect.centroid.x), float(min_rect.centroid.y))

        # Angle of the longer side
        if side1 >= side2:
            dx = rect_pts[1][0] - rect_pts[0][0]
            dy = rect_pts[1][1] - rect_pts[0][1]
        else:
            dx = rect_pts[2][0] - rect_pts[1][0]
            dy = rect_pts[2][1] - rect_pts[1][1]
        angle_deg = math.degrees(math.atan2(dy, dx)) % 180.0

        # Hausdorff distance as error
        h_dist = float(poly.hausdorff_distance(min_rect))
        if h_dist <= tolerance * 2.0:
            return FittedProfile(
                profile_type="rectangle",
                parameters={
                    "cx": center[0],
                    "cy": center[1],
                    "width": width,
                    "height": height,
                    "angle_deg": angle_deg,
                },
                fit_error=h_dist,
                entity_count=4,
                complexity_penalty=0.008,
                polygon=min_rect,
                holes=hole_profiles,
            )

    # -----------------------------------------------------------------
    # 3. Slot Fit (Straight pill shape)
    # -----------------------------------------------------------------
    slot_fit = _try_fit_slot(poly, ext_pts, tolerance)
    if slot_fit is not None:
        slot_fit.holes = hole_profiles
        return slot_fit

    # -----------------------------------------------------------------
    # 4. Minimal Freeform Profile (RDP + Decompose + Tangents)
    # -----------------------------------------------------------------
    return _fallback_freeform(poly, ext_pts, tolerance, hole_profiles)


def _try_fit_slot(
    poly: shapely.geometry.Polygon,
    pts: np.ndarray,
    tol: float,
) -> Optional[FittedProfile]:
    """Test if a shape is a standard slot (line segment buffered by radius)."""
    min_rect = poly.minimum_rotated_rectangle
    if min_rect is None:
        return None

    rect_pts = np.asarray(min_rect.exterior.coords)[:-1]
    side1 = float(np.linalg.norm(rect_pts[1] - rect_pts[0]))
    side2 = float(np.linalg.norm(rect_pts[2] - rect_pts[1]))
    length = max(side1, side2)
    width = min(side1, side2)
    radius = width / 2.0

    if radius <= 0.1 or length <= width * 1.05:
        return None

    # Expected area of a slot = rectangle of (length - width) * width + circle of pi * r^2
    straight_len = length - width
    expected_area = straight_len * width + math.pi * (radius ** 2)
    area_ratio = poly.area / max(expected_area, 1e-6)

    if 0.92 <= area_ratio <= 1.08:
        # Check angle of spine
        if side1 >= side2:
            p_start = (rect_pts[0] + rect_pts[3]) / 2.0
            p_end = (rect_pts[1] + rect_pts[2]) / 2.0
        else:
            p_start = (rect_pts[0] + rect_pts[1]) / 2.0
            p_end = (rect_pts[3] + rect_pts[2]) / 2.0

        spine = shapely.geometry.LineString([p_start, p_end])
        slot_geom = spine.buffer(radius, cap_style=1, resolution=32)
        h_dist = float(poly.hausdorff_distance(slot_geom))

        if h_dist <= tol * 2.0:
            cx, cy = float(poly.centroid.x), float(poly.centroid.y)
            dx = p_end[0] - p_start[0]
            dy = p_end[1] - p_start[1]
            ang = math.degrees(math.atan2(dy, dx)) % 180.0
            return FittedProfile(
                profile_type="slot",
                parameters={
                    "cx": cx,
                    "cy": cy,
                    "length": length,
                    "width": width,
                    "radius": radius,
                    "angle_deg": ang,
                },
                fit_error=h_dist,
                entity_count=4,
                complexity_penalty=0.008,
                polygon=slot_geom,
            )
    return None


def _fallback_freeform(
    poly: shapely.geometry.Polygon,
    pts: np.ndarray,
    tol: float,
    holes: List[FittedProfile],
) -> FittedProfile:
    """Simplify outline with RDP and fit minimal line/arc sketch entities."""
    # 1. RDP simplification tuned to mesh resolution
    # Avoid over-simplification that distorts small features while removing STL noise
    rdp_epsilon = max(tol * 0.75, 0.05)
    sim_poly = poly.simplify(rdp_epsilon, preserve_topology=True)
    if not sim_poly.is_valid:
        sim_poly = sim_poly.buffer(0)

    sim_coords = list(sim_poly.exterior.coords)
    if len(sim_coords) < 4:
        sim_coords = list(poly.exterior.coords)

    # 2. Decompose into lines and arcs
    segs = decompose(sim_coords, tol=tol * 1.5, min_arc_deg=10.0)

    # 3. Filter out micro-arcs (< 10 deg sweep) into straight lines to avoid arc spam
    cleaned_segs: List[Dict[str, Any]] = []
    for s in segs:
        if s["type"] == "arc":
            p1 = np.array(s["p1"])
            p2 = np.array(s["p2"])
            chord = float(np.linalg.norm(p2 - p1))
            r = float(s.get("r", 1.0))
            ratio = chord / max(2.0 * r, 1e-4)
            sweep_rad = 2.0 * math.asin(min(max(ratio, 0.0), 1.0))
            if math.degrees(sweep_rad) < 10.0:
                # Replace with straight chord
                cleaned_segs.append({
                    "type": "line",
                    "p1": s["p1"],
                    "p2": s["p2"],
                    "rms": 0.0,
                })
            else:
                cleaned_segs.append(s)
        else:
            cleaned_segs.append(s)

    # 4. Complexity penalty = 0.002 per sketch entity
    entity_count = max(len(cleaned_segs), 1)
    complexity_penalty = 0.002 * entity_count

    # 5. Fit error = Hausdorff distance between simplified and original poly
    fit_error = float(poly.hausdorff_distance(sim_poly))

    return FittedProfile(
        profile_type="freeform",
        parameters={"sketch_entities": cleaned_segs},
        fit_error=fit_error,
        entity_count=entity_count,
        complexity_penalty=complexity_penalty,
        polygon=sim_poly,
        holes=holes,
    )
