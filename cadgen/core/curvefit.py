"""
curvefit.py
====================================================================
Turn a traced outline back into CAD primitives.

THE PROBLEM THIS SOLVES

A section of a 39 mm cylinder comes out of the mesh as ~90 points on a
circle. Emitting those as a polyline produces a solid that matches the
scan almost exactly - and is worthless as CAD. There is no circle to
dimension, no radius to change, nothing to constrain. A high overlap
score hides this completely, because overlap measures shape, not
editability.

So the outline is decomposed into lines, arcs and circles, which is
what a sketch is actually made of, and what a person can edit.

Greedy longest-fit: from a corner, extend a segment as far as the
points stay within tolerance of a straight line; if a line will not
fit, try an arc. Corners are where curvature changes sharply, which is
exactly where a draughtsman would have started a new entity.
"""

from __future__ import annotations

import math

import numpy as np


# --------------------------------------------------------------------
# primitive fits
# --------------------------------------------------------------------

def fit_circle(pts):
    """Circle fit. Returns (cx, cy, r, rms).

    Taubin's method, not the plain Kasa algebraic fit. Kasa minimises
    an algebraic residual that is weighted by distance from the centre,
    so on a SHORT arc - exactly what a corner blend gives - it pulls the
    centre outward and returns a radius that is systematically too large.
    That bias is what let decompose() accept arcs which then drifted off
    the true profile (a keyhole rebuilt this way scored IoU 0.927 with a
    9.5 mm worst-case error, against 0.991 for the raw polyline).

    Taubin normalises the constraint instead, and is essentially
    unbiased for partial arcs at negligible extra cost.
    """
    p = np.asarray(pts, dtype=float)
    if len(p) < 3:
        return None
    x, y = p[:, 0], p[:, 1]
    # work centred, for conditioning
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
        return None                      # degenerate: a straight line
    cu = -a[1] / (2.0 * a0)
    cv = -a[2] / (2.0 * a0)
    # Take the radius from the data once the centre is known, rather than
    # from the algebraic parameters: it is numerically stabler and makes
    # the reported rms exactly the residual of what we return.
    cx, cy = cu + mx, cv + my
    d = np.hypot(x - cx, y - cy)
    r = float(d.mean())
    if not np.isfinite(r) or r <= 0:
        return None
    rms = float(np.sqrt(np.mean((d - r) ** 2)))
    return float(cx), float(cy), r, rms


def line_rms(pts):
    """Perpendicular rms of points about their best-fit line."""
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


def _sweep(cx, cy, pts):
    a = np.unwrap(np.arctan2(pts[:, 1] - cy, pts[:, 0] - cx))
    return float(a[-1] - a[0])


# --------------------------------------------------------------------
# whole-loop shapes
# --------------------------------------------------------------------

def as_circle(outline, tol):
    """The whole loop as one circle, if it is one."""
    p = np.asarray(outline, dtype=float)
    if len(p) < 8:
        return None
    f = fit_circle(p)
    if f is None:
        return None
    cx, cy, r, rms = f
    if rms > tol:
        return None
    # must actually close the full turn, not be a long arc
    if abs(_sweep(cx, cy, p)) < math.radians(300):
        return None
    return {"type": "circle", "cx": cx, "cy": cy, "r": r, "rms": rms}


# --------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------

def decompose(outline, tol=None, min_arc_deg=8.0):
    """Closed outline -> list of line / arc segments (or one circle).

    `tol` defaults to a fraction of the outline size, so the same code
    behaves sensibly on a 4 mm boss and a 400 mm panel.
    """
    p = np.asarray(outline, dtype=float)
    if len(p) < 4:
        return []
    if np.allclose(p[0], p[-1]):
        p = p[:-1]

    # np.ptp(...), not arr.ptp() - the method was removed in NumPy 2.0
    span = float(max(np.ptp(p[:, 0]), np.ptp(p[:, 1]))) or 1.0
    if tol is None:
        tol = max(0.02, 0.004 * span)

    circ = as_circle(p, tol)
    if circ is not None:
        return [circ]

    n = len(p)
    segs = []
    start = 0
    guard = 0
    while start < n and guard < 4 * n:
        guard += 1
        best_line = None
        best_arc = None
        # grow a run of points from `start` while something still fits
        for end in range(start + 2, n + 1):
            idx = [(i % n) for i in range(start, end + 1)]
            run = p[idx]
            lr = line_rms(run)
            if lr <= tol:
                best_line = ("line", end, run, lr)
            f = fit_circle(run)
            if f is not None:
                cx, cy, r, rms = f
                dev = np.abs(np.hypot(run[:, 0] - cx, run[:, 1] - cy) - r)
                chord = float(np.hypot(run[-1][0] - run[0][0],
                                       run[-1][1] - run[0][1]))
                half = min(chord / 2.0, r)
                sagitta = r - math.sqrt(max(r * r - half * half, 0.0))
                if (rms <= tol and float(dev.max()) <= 2.0 * tol
                        and r < 20 * span and sagitta >= 0.5 * tol):
                    sw = abs(_sweep(cx, cy, run))
                    if math.degrees(sw) >= min_arc_deg:
                        best_arc = ("arc", end, run, rms, cx, cy, r)
            if best_line is None and best_arc is None and (end - start > 4):
                break
            if best_line and end > best_line[1] + 2 and (best_arc is None or end > best_arc[1] + 2):
                break

        # Preference: if an arc spans more points or has clear sweep and low RMS, prefer the arc
        best = None
        if best_arc and best_line:
            if best_arc[1] >= best_line[1] + 2 or (math.degrees(abs(_sweep(best_arc[4], best_arc[5], best_arc[2]))) >= 15.0 and best_arc[3] <= best_line[3] * 1.5):
                best = best_arc
            else:
                best = best_line
        elif best_arc:
            best = best_arc
        elif best_line:
            best = best_line

        if best is None:
            # cannot fit anything: emit a single short line and move on
            a, b = p[start % n], p[(start + 1) % n]
            segs.append({"type": "line", "p1": a.tolist(), "p2": b.tolist(),
                         "rms": 0.0})
            start += 1
            continue

        if best[0] == "line":
            _, end, run, lr = best
            segs.append({"type": "line", "p1": run[0].tolist(),
                         "p2": run[-1].tolist(), "rms": lr})
        else:
            _, end, run, rms, cx, cy, r = best
            # Emit three points that lie ON THE FITTED CIRCLE, not the raw
            # mesh vertices. AddByThreePoints reconstructs whatever circle
            # passes through the points it is given, so feeding it noisy
            # scan points throws the fit away and rebuilds a slightly
            # different arc - the emitted geometry then disagrees with the
            # radius we measured and reported.
            def _on_circle(pt):
                dx, dy = float(pt[0]) - cx, float(pt[1]) - cy
                n_dist = math.hypot(dx, dy)
                if n_dist < 1e-12:
                    return [float(pt[0]), float(pt[1])]
                return [cx + dx / n_dist * r, cy + dy / n_dist * r]

            mid = run[len(run) // 2]
            segs.append({"type": "arc",
                         "p1": _on_circle(run[0]),
                         "mid": _on_circle(mid),
                         "p2": _on_circle(run[-1]),
                         "cx": cx, "cy": cy, "r": r, "rms": rms})
        start = end

    merged = _merge(segs, tol)
    try:
        from . import constraints
        return constraints.snap_segments_orthogonal(merged)
    except Exception:
        return merged


def _merge(segs, tol):
    """Fuse consecutive collinear lines and co-radial arcs."""
    if len(segs) < 2:
        return segs
    out = [segs[0]]
    for s in segs[1:]:
        prev = out[-1]
        if s["type"] == prev["type"] == "line":
            a = np.asarray(prev["p1"]); b = np.asarray(prev["p2"])
            c = np.asarray(s["p2"])
            if line_rms(np.vstack([a, b, c])) <= tol:
                prev["p2"] = s["p2"]
                continue
        elif s["type"] == prev["type"] == "arc":
            if (abs(s["r"] - prev["r"]) < max(tol, 0.02 * prev["r"]) and
                    math.hypot(s["cx"] - prev["cx"],
                               s["cy"] - prev["cy"]) < max(tol, 0.05 * prev["r"])):
                prev["p2"] = s["p2"]
                continue
        out.append(s)
    return out


def summarise(segs) -> str:
    k = {}
    for s in segs:
        k[s["type"]] = k.get(s["type"], 0) + 1
    return ", ".join(f"{v} {t}" for t, v in sorted(k.items()))


def fit_spline_points(pts, max_pts: int = 8) -> list[list[float]]:
    """Subsample smooth points into a minimal sequence of spline through/control points."""
    p = np.asarray(pts, dtype=float)
    if len(p) <= max_pts:
        return [[round(float(x), 4), round(float(y), 4)] for x, y in p]
    step = max(1, (len(p) - 1) / float(max_pts - 1))
    selected_idx = [int(round(i * step)) for i in range(max_pts)]
    selected_idx[-1] = len(p) - 1
    selected_idx = sorted(list(set(selected_idx)))
    return [[round(float(p[i][0]), 4), round(float(p[i][1]), 4)] for i in selected_idx]


def decompose_revolve_profile(zs, rs, tol: float = 0.15) -> list[dict]:
    """Segment a 1D radial function r(z) into lines, arcs, and smooth B-splines."""
    zs = np.asarray(zs, dtype=float)
    rs = np.asarray(rs, dtype=float)
    n = len(zs)
    if n < 3:
        return []

    dr = np.gradient(rs, zs)
    d2r = np.gradient(dr, zs)

    # Detect inflection / boundary points
    boundaries = [0]
    for i in range(1, n - 1):
        # Sign change in second derivative or sharp gradient jump
        if (d2r[i - 1] * d2r[i] < 0 and abs(d2r[i] - d2r[i - 1]) > 0.003) or (abs(dr[i] - dr[i - 1]) > 0.4):
            if i - boundaries[-1] >= 4:
                boundaries.append(i)
    if n - 1 - boundaries[-1] >= 2:
        boundaries.append(n - 1)
    else:
        boundaries[-1] = n - 1

    entities = []
    for k in range(len(boundaries) - 1):
        i0, i1 = boundaries[k], boundaries[k + 1]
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

        # 2. Circular arc
        cf = fit_circle(pts)
        if cf is not None:
            cx, cy, r, rms = cf
            if rms <= tol and r < 5.0 * (zs.max() - zs.min()):
                entities.append({
                    "type": "arc",
                    "p1": [round(float(pts[0][0]), 4), round(float(pts[0][1]), 4)],
                    "mid": [round(float(pts[len(pts) // 2][0]), 4), round(float(pts[len(pts) // 2][1]), 4)],
                    "p2": [round(float(pts[-1][0]), 4), round(float(pts[-1][1]), 4)],
                    "cx": round(cx, 4), "cy": round(cy, 4), "r": round(r, 4), "rms": round(rms, 4)
                })
                continue

        # 3. Smooth B-spline
        spline_pts = fit_spline_points(pts, max_pts=min(8, len(pts)))
        entities.append({
            "type": "spline",
            "points": spline_pts
        })

    return entities

