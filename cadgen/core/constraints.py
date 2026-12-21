"""
constraints.py
====================================================================
Parametric constraint snapping and pattern detection for authentic
Inventor sketch fidelity and Backflip AI-grade CAD IR.

Features:
1. Orthogonal Snapping: Snaps lines within +/-2.5 deg of 0/90/180/270 deg
   to exact horizontal/vertical alignment.
2. Endpoint Coincidence: Ensures consecutive sketch entities share exact
   identical endpoint coordinates (avoiding Inventor sketch gaps).
3. Circular Pattern Detection: Identifies holes/bosses on a common PCD
   with uniform angular spacing (AddRectangularPattern / AddCircularPattern).
4. Linear Pattern Detection: Identifies repeated bodies or features
   translated by a uniform vector.
"""

from __future__ import annotations

import math
from typing import Any
import numpy as np

NOMINAL_STEPS = (10.0, 5.0, 1.0, 0.5, 0.25, 0.1, 0.05)


def snap_nominal(value: float, tol: float = 0.15, steps: tuple[float, ...] = NOMINAL_STEPS) -> float:
    """Snap a floating-point dimension to the nearest engineering nominal."""
    if abs(value) < 1e-6:
        return 0.0
    sign = 1.0 if value >= 0 else -1.0
    v = abs(value)
    for step in steps:
        near = round(v / step) * step
        if abs(near - v) <= tol:
            return round(sign * near, 4)
    return round(value, 4)


def snap_segments_orthogonal(segs: list[dict], angle_tol_deg: float = 2.5) -> list[dict]:
    """Snap nearly horizontal or vertical lines to exact coordinate axes.

    Preserves connectivity by propagating the coordinate snap to adjacent segments.
    """
    if not segs:
        return segs

    rad_tol = math.radians(angle_tol_deg)
    out = [dict(s) for s in segs]

    for s in out:
        if s.get("type") != "line":
            continue
        p1 = list(s["p1"])
        p2 = list(s["p2"])
        dx = p2[0] - p1[0]
        dy = p2[1] - p1[1]
        length = math.hypot(dx, dy)
        if length < 1e-6:
            continue

        angle = math.atan2(abs(dy), abs(dx))  # [0, pi/2]
        # Near horizontal: angle <= rad_tol
        if angle <= rad_tol:
            avg_y = snap_nominal((p1[1] + p2[1]) / 2.0, tol=0.1)
            p1[1] = avg_y
            p2[1] = avg_y
            s["p1"] = p1
            s["p2"] = p2
            s["is_horizontal"] = True
        # Near vertical: abs(angle - pi/2) <= rad_tol
        elif abs(angle - math.pi / 2.0) <= rad_tol:
            avg_x = snap_nominal((p1[0] + p2[0]) / 2.0, tol=0.1)
            p1[0] = avg_x
            p2[0] = avg_x
            s["p1"] = p1
            s["p2"] = p2
            s["is_vertical"] = True

    # Exact corner solving: where horizontal meets vertical, intersection is (x_vert, y_horiz)
    n = len(out)
    for i in range(n):
        curr = out[i]
        nxt = out[(i + 1) % n]
        if curr.get("type") == "line" and nxt.get("type") == "line":
            if curr.get("is_horizontal") and nxt.get("is_vertical"):
                corner = [nxt["p1"][0], curr["p2"][1]]
                curr["p2"] = list(corner)
                nxt["p1"] = list(corner)
            elif curr.get("is_vertical") and nxt.get("is_horizontal"):
                corner = [curr["p2"][0], nxt["p1"][1]]
                curr["p2"] = list(corner)
                nxt["p1"] = list(corner)
            else:
                # General coincident endpoint stitching
                p_curr_end = curr.get("p2")
                p_nxt_start = nxt.get("p1")
                if p_curr_end and p_nxt_start:
                    dist = math.hypot(p_curr_end[0] - p_nxt_start[0], p_curr_end[1] - p_nxt_start[1])
                    if dist < 0.2:
                        mid = [(p_curr_end[0] + p_nxt_start[0]) / 2.0, (p_curr_end[1] + p_nxt_start[1]) / 2.0]
                        curr["p2"] = list(mid)
                        nxt["p1"] = list(mid)

    return out


def detect_linear_pattern(positions: list[tuple[float, ...]], tol: float = 0.2) -> dict | None:
    """Detect if 2 or more entities/bodies form a regular linear array.

    Returns dict with:
        count: int
        spacing: float
        direction: tuple[float, float, float]
        base_index: int
    or None if no uniform linear translation is found.
    """
    if len(positions) < 2:
        return None

    pts = np.asarray(positions, dtype=float)
    # Sort along principal direction of spread
    cov = np.cov(pts.T) if len(pts) > 2 else np.outer(pts[1] - pts[0], pts[1] - pts[0])
    vals, vecs = np.linalg.eigh(cov)
    main_dir = vecs[:, -1]
    main_dir = main_dir / np.linalg.norm(main_dir)

    projections = pts @ main_dir
    sort_idx = np.argsort(projections)
    sorted_pts = pts[sort_idx]
    sorted_proj = projections[sort_idx]

    diffs = np.diff(sorted_proj)
    if len(diffs) == 0 or diffs[0] <= 0.5:
        return None

    step = float(diffs[0])
    # Check if all consecutive diffs match within tolerance
    if np.all(np.abs(diffs - step) <= tol):
        delta_vec = sorted_pts[1] - sorted_pts[0]
        sp = float(np.linalg.norm(delta_vec))
        dir_unit = tuple(float(x) for x in (delta_vec / sp))
        return {
            "count": len(positions),
            "spacing": snap_nominal(sp, tol=0.1),
            "spacing_measured": round(sp, 4),
            "direction": dir_unit,
            "sorted_indices": sort_idx.tolist(),
        }

    return None


def detect_circular_pattern(centers: list[tuple[float, float]], radii: list[float] | None = None,
                            tol_radius: float = 0.15, tol_pcd: float = 0.3) -> dict | None:
    """Detect if 3 or more points lie on a circular pitch circle with uniform angular spacing.

    Returns dict with:
        center: (cx, cy)
        pcd: float (pitch circle diameter)
        count: int
        angular_spacing_deg: float
    or None.
    """
    if len(centers) < 3:
        return None

    pts = np.asarray(centers, dtype=float)
    # If radii are provided, ensure they are nearly identical
    if radii is not None and len(radii) == len(centers):
        mean_r = float(np.mean(radii))
        if np.max(np.abs(np.array(radii) - mean_r)) > tol_radius:
            return None

    # Fit circle to centers
    from .curvefit import fit_circle
    fit = fit_circle(pts)
    if fit is None:
        return None

    cx, cy, r_pcd, rms = fit
    if rms > tol_pcd or r_pcd < 1.0:
        return None

    # Check angular spacing
    angles = np.sort(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx) % (2.0 * math.pi))
    diffs = np.diff(angles)
    diffs = np.append(diffs, (angles[0] + 2.0 * math.pi) - angles[-1])

    expected_diff = 2.0 * math.pi / len(centers)
    if np.all(np.abs(diffs - expected_diff) <= math.radians(4.0)):
        pcd = 2.0 * r_pcd
        return {
            "center": (round(cx, 4), round(cy, 4)),
            "pcd": snap_nominal(pcd, tol=0.2),
            "pcd_measured": round(pcd, 4),
            "count": len(centers),
            "angular_spacing_deg": round(math.degrees(expected_diff), 2),
            "rms": round(rms, 4),
        }

    return None
