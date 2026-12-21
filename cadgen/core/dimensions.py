"""
dimensions.py
====================================================================
Extract a NAMED, RATIONALISED parameter table from an STL.

This is the part that has to be right. Everything downstream - the
macro, the feature tree, whatever a model writes - is only as good as
these numbers, and a language model cannot check them.

TWO JOBS

1. Measure. Outer profile, thickness, every opening, decomposed into
   circles / arcs / lines with real centres and radii.

2. Rationalise. A tessellated cylinder does not measure round. The
   section plane cuts the facets through their chords, so the fitted
   radius lands INSIDE the true one: a 39 mm boss measures 38.9714.
   Reporting that verbatim gives a part that is wrong by a hair
   everywhere and reads as though it were designed by accident.

   The chord error is recoverable, because the number of facets is
   visible in the point count:

       R_true = R_fit / cos(pi / n)

   after which the value is snapped to a sensible manufacturing
   increment only when it is already within tessellation error of one.
   Both numbers are kept, so nothing is silently invented.
"""

from __future__ import annotations

import math

import numpy as np

from . import curvefit, recognize


#: increments a designer plausibly used, coarsest first
NOMINAL_STEPS = (10.0, 5.0, 1.0, 0.5, 0.25, 0.1, 0.05)


def chord_correct(r_fit: float, n_points: int) -> float:
    """Undo the inscribed-polygon bias of slicing a faceted round."""
    if n_points < 6 or r_fit <= 0:
        return r_fit
    n = max(int(n_points), 6)
    return float(r_fit / math.cos(math.pi / n))


def rationalise(value: float, tol: float) -> tuple[float, bool]:
    """Snap to a manufacturing increment if one is within `tol`.

    Returns (value, snapped). Never moves a number further than the
    measurement uncertainty allows - a dimension that is genuinely
    12.37 stays 12.37.
    """
    if value <= 0:
        return value, False
    for step in NOMINAL_STEPS:
        near = round(value / step) * step
        if near > 0 and abs(near - value) <= tol:
            return float(round(near, 4)), True
    return float(round(value, 4)), False


def _tol_for(value: float, n_points: int) -> float:
    """How far a measurement of this size could plausibly be out."""
    # facet chord error plus a floor for mesh noise
    facet = value * (1 - math.cos(math.pi / max(n_points, 8))) if value else 0
    return max(0.05, 2.5 * facet, 0.002 * value)


# --------------------------------------------------------------------
# loop description
# --------------------------------------------------------------------

def describe_loop(points, name, tol=None) -> dict:
    """One closed loop -> primitives + named dimensions."""
    pts = np.asarray(points, dtype=float)
    segs = curvefit.decompose(pts, tol)
    n = len(pts)

    out = {"name": name, "point_count": n, "entities": [], "dimensions": {}}

    circles = [s for s in segs if s["type"] == "circle"]
    arcs = [s for s in segs if s["type"] == "arc"]
    lines = [s for s in segs if s["type"] == "line"]

    if circles:
        c = circles[0]
        r_corr = chord_correct(c["r"], n)
        d_meas = 2 * r_corr
        d_nom, snapped = rationalise(d_meas, _tol_for(d_meas, n))
        out["kind"] = "circle"
        out["entities"].append({
            "type": "circle",
            "cx": round(c["cx"], 4), "cy": round(c["cy"], 4),
            "diameter": d_nom, "diameter_measured": round(d_meas, 4),
            "snapped": snapped, "fit_rms": round(c["rms"], 4),
        })
        out["dimensions"][f"{name}_Diameter"] = d_nom
        return out

    x0, y0 = pts[:, 0].min(), pts[:, 1].min()
    x1, y1 = pts[:, 0].max(), pts[:, 1].max()
    w, h = x1 - x0, y1 - y0
    out["kind"] = "profile"
    out["bbox"] = [round(float(v), 4) for v in (x0, y0, x1, y1)]

    wn, _ = rationalise(float(w), _tol_for(float(w), n))
    hn, _ = rationalise(float(h), _tol_for(float(h), n))
    out["dimensions"][f"{name}_Width"] = wn
    out["dimensions"][f"{name}_Height"] = hn

    radii = []
    for s in arcs:
        r_corr = chord_correct(s["r"], max(n // max(len(arcs), 1), 8))
        r_nom, snapped = rationalise(r_corr, _tol_for(r_corr, n))
        radii.append(r_nom)
        out["entities"].append({
            "type": "arc", "radius": r_nom,
            "radius_measured": round(r_corr, 4), "snapped": snapped,
            "cx": round(s["cx"], 4), "cy": round(s["cy"], 4),
            "p1": [round(v, 4) for v in s["p1"]],
            "mid": [round(v, 4) for v in s["mid"]],
            "p2": [round(v, 4) for v in s["p2"]],
            "fit_rms": round(s["rms"], 4),
        })
    for s in lines:
        p1, p2 = s["p1"], s["p2"]
        out["entities"].append({
            "type": "line",
            "p1": [round(v, 4) for v in p1], "p2": [round(v, 4) for v in p2],
            "length": round(float(math.dist(p1, p2)), 4),
        })

    if radii:
        # a repeated radius is a real design parameter, not a coincidence
        vals, counts = np.unique(np.round(radii, 3), return_counts=True)
        dom = float(vals[int(counts.argmax())])
        out["dimensions"][f"{name}_Radius"] = dom
    return out


# --------------------------------------------------------------------
# whole part
# --------------------------------------------------------------------

def extract(stl_path, part_id=None, tol=None) -> dict:
    """The full measured parameter table for one STL."""
    from pathlib import Path
    part_id = part_id or Path(str(stl_path)).stem

    mesh, axis, frac, _T = recognize.prepare(stl_path)
    plate, conf = recognize.find_plate(mesh)

    pl = None
    for off in (0.0, 0.12, -0.12, 0.3, -0.3):
        pl = recognize._section(mesh, plate.cz + off * plate.thickness)
        if pl is not None and pl.polygons_full:
            break
    if pl is None or not pl.polygons_full:
        raise RuntimeError("no usable cross-section")

    poly = max(pl.polygons_full, key=lambda p: p.area)

    thick_meas = float(plate.thickness)
    thick, thick_snapped = rationalise(thick_meas, _tol_for(thick_meas, 64))

    outer = describe_loop(np.asarray(poly.exterior.coords)[:-1], "Outer", tol)
    openings = []
    for i, ring in enumerate(poly.interiors, start=1):
        openings.append(
            describe_loop(np.asarray(ring.coords)[:-1], f"Opening{i}", tol))
    openings.sort(key=lambda o: -abs(o.get("bbox", [0, 0, 1, 1])[2] -
                                     o.get("bbox", [0, 0, 1, 1])[0])
                  if o["kind"] == "profile" else 0)

    params = {"BodyThickness": thick}
    params.update(outer["dimensions"])
    for o in openings:
        params.update(o["dimensions"])

    ext = mesh.extents
    return {
        "part_id": part_id,
        "units": "mm",
        "bounding_box": {"x": round(float(ext[0]), 4),
                         "y": round(float(ext[1]), 4),
                         "z": round(float(ext[2]), 4)},
        "base_axis": "XYZ"[axis],
        "body": {
            "thickness": thick,
            "thickness_measured": round(thick_meas, 4),
            "snapped": thick_snapped,
            "section_z": round(float(plate.cz), 4),
            "plate_confidence": round(float(conf), 3),
        },
        "outer_profile": outer,
        "openings": openings,
        "parameters": params,
        "mesh": {"faces": int(len(mesh.faces)),
                 "watertight": bool(mesh.is_watertight)},
    }
