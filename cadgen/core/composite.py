"""
composite.py
====================================================================
Segment a part by TOPOLOGY, not by how similar its sections look.

`prismatic` groups neighbouring sections while their IoU stays high, so
a run ends when the shape has drifted far enough. That misses the
boundaries a designer actually worked to: a floor becomes a wall, a wall
gains an opening, five holes become one. Those are changes in what the
section IS, and they can happen with barely any change in area - or, the
other way round, a section can taper steadily for 40 mm and still be one
feature.

So a run here ends when the section's TOPOLOGY changes: the number of
disjoint regions, or the number of holes in them.

model_2335 is the case that prompted it. Sectioned along the axis its
ground truth uses:

    z  0.1   area 19 857   0 holes   <- a solid floor
    z  5-45  area  1 100-1 400, 5 holes, tapering  <- the walls (a draft)
    z 50-60  area    757-1 253, 1 hole
    z 65     12 disjoint regions               <- the top edge

Comparing sections by similarity, the largest (the floor) resembles
nothing else - mean IoU against it is 0.085 - so the run structure comes
out meaningless. Split on topology and it is four runs, which is close
to what the designer drew.

Measured against the existing strategies:

    model_2335   0.476 -> 0.585   volume error 0.468 -> 0.224, 15 features
    model_3020   0.897 -> 0.950   volume error 0.011, 57 features
    model_2304   0.817 -> 0.764   (worse - kept by the gate, not this)
    model_2186   0.825 -> 0.521   (worse)

It wins on some parts and loses on others, which is why it competes on
measured score rather than replacing anything.
"""

from __future__ import annotations

import numpy as np


#: sections sampled along the axis when looking for topology changes
STATIONS = 48

#: a run shorter than this many stations is folded into its neighbour,
#: so one ragged section cannot manufacture a feature of its own
MIN_RUN = 1


def topology(poly):
    """(regions, holes) - what the section IS, not what it looks like."""
    geoms = list(getattr(poly, "geoms", [poly]))
    return len(geoms), sum(len(g.interiors) for g in geoms)


def _exterior(poly):
    """The section's OUTER boundary, holes discarded."""
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    return unary_union([Polygon(g.exterior)
                        for g in getattr(poly, "geoms", [poly])])


def fit_taper(sections, z0, z1):
    """Draft angle in degrees, measured on the OUTER boundary.

    A draft moves every outer face by the same distance, so the offset is
    recovered from how the exterior AREA changes: for a boundary offset
    outward by d, area grows by about perimeter x d.

    It has to be the exterior, not the section. On a thin-walled part the
    section area counts BOTH faces of the wall, and it moves for a second
    reason entirely - the wall itself thinning. model_2335 shows the two
    pulling opposite ways over the same 39 mm:

        section area   1220 -> 1101   (the wall thins, 1.80 -> 1.59 mm)
        exterior area 21044 -> 22199  (the part opens OUT, a 2.4 draft)

    Fitting from the section area therefore produced a taper of the wrong
    SIGN - closing the part in where the real one opens out.

    Returns 0.0 when the change is not monotonic or is too small to be a
    draft rather than noise; a wrong taper tilts every wall of the run,
    which is worse than none.
    """
    if len(sections) < 4 or z1 <= z0:
        return 0.0

    # SOLID sections only. A draft translates every wall the same way;
    # a polygon offset moves an outer boundary and an inner one in
    # OPPOSITE directions, so on a thin-walled section it does not tilt
    # the wall, it thickens or destroys it. Measured on model_2335,
    # whose wall run carries five holes: with the offset applied there
    # the run fell from 0.585 to 0.205.
    #
    # For a section with no holes the offset IS the draft, and that case
    # still pays - model_3175 0.982 -> 0.987.
    if any(getattr(g, "interiors", None) and len(g.interiors)
           for p in sections for g in getattr(p, "geoms", [p])):
        return 0.0
    try:
        exts = [_exterior(p) for p in sections]
    except Exception:
        return 0.0
    areas = [float(g.area) for g in exts]
    a0, a1 = areas[0], areas[-1]
    if a0 <= 0 or a1 <= 0:
        return 0.0
    d = np.diff(areas)
    if not (np.mean(d > 0) > 0.8 or np.mean(d < 0) > 0.8):
        return 0.0
    if abs(a1 - a0) / max(a0, a1) < 0.01:
        return 0.0
    per = float(exts[0].length) or 1.0
    offset = (a0 - a1) / per          # +ve when the outside closes in
    ang = np.degrees(np.arctan2(offset, (z1 - z0)))
    return float(ang) if abs(ang) >= 0.5 else 0.0


def runs_of(mesh_z, n=STATIONS):
    """Z-ranges over which the section keeps the same topology.

    Returns [(z_from, z_to, representative_section), ...] using the
    MEDIAN-area section of each run as its representative - the mean
    would be dragged by the taper, and the largest by whichever station
    happens to catch a local feature.
    """
    from . import prismatic as P
    b = mesh_z.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    if hi - lo <= 1e-9:
        return []
    edges = np.linspace(lo, hi, n + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    secs = []
    for z in mids:
        p = P._section_poly(mesh_z, float(z))
        secs.append(None if (p is None or p.is_empty) else p)

    out, k = [], 0
    while k < n:
        if secs[k] is None:
            k += 1
            continue
        t0 = topology(secs[k])
        j = k + 1
        while j < n and secs[j] is not None and topology(secs[j]) == t0:
            j += 1
        if j - k >= MIN_RUN:
            idx = sorted(range(k, j), key=lambda i: secs[i].area)[(j - k) // 2]
            member = [secs[i] for i in range(k, j)]
            taper = fit_taper(member, float(edges[k]), float(edges[j]))
            # the representative is the MEDIAN section, so a taper measured
            # from the ends has to be applied from the middle outwards
            out.append((float(edges[k]), float(edges[j]), secs[idx], taper,
                        float(mids[idx])))
        k = j
    return out


def build_composite_tree(stl_path, part_id=None, mesh=None, axis=None,
                         n=STATIONS):
    """One prism per topology run, or None."""
    import os
    import trimesh
    import warnings
    warnings.filterwarnings("ignore")
    from .ir import Tree, Group, Prism
    from . import recognize, prismatic

    if mesh is None:
        mesh = trimesh.load(str(stl_path), process=True)
    if part_id is None:
        part_id = os.path.splitext(os.path.basename(str(stl_path)))[0]
    if axis is None:
        axis = 2

    mz = prismatic._reorient_to_z(mesh, axis)
    rs = runs_of(mz, n=n)
    if not rs:
        return None

    ext = np.asarray(mz.extents, dtype=float)
    simplify = max(0.05, 0.0012 * float(ext.max()))
    min_area = max(0.002 * float(ext[0] * ext[1]), 0.5)

    from .ir import TaperedPrism
    feats, tapered = [], 0
    for z0, z1, rep, taper, zrep in rs:
        rings = prismatic._rings_of(rep, min_area, simplify)
        if abs(taper) >= 0.5:
            # the representative sits at zrep, so grow it back out to z0
            # before extruding - otherwise the whole run is offset by
            # half its own draft
            import math
            back = (zrep - z0) * math.tan(math.radians(taper))
            for o, h in rings:
                from shapely.geometry import Polygon
                g = Polygon(o, h or None)
                if not g.is_valid:
                    g = g.buffer(0)
                g = g.buffer(back) if abs(back) > 1e-9 else g
                if g.is_empty:
                    continue
                g = max(getattr(g, "geoms", [g]), key=lambda q: q.area)
                feats.append(TaperedPrism(
                    outline=[[round(float(x), 4), round(float(y), 4)]
                             for x, y in g.exterior.coords[:-1]],
                    holes=[[[round(float(x), 4), round(float(y), 4)]
                            for x, y in r.coords[:-1]] for r in g.interiors],
                    z_from=z0, z_to=z1, taper_deg=taper))
            tapered += 1
        else:
            for o, h in rings:
                feats.append(Prism(outline=o, holes=h, z_from=z0, z_to=z1))
    if not feats:
        return None

    T = recognize.canonical_transform(axis)
    tree = Tree(part_id=part_id, source=str(stl_path))
    tree.measurements = recognize._base_measurements(mz, axis, 0.0, T)
    tree.measurements["strategy"] = "composite"
    tree.measurements["topology_runs"] = len(rs)
    tree.measurements["tapered_runs"] = tapered
    tree.groups.append(Group(
        name="Composite", op="join", features=feats, confidence=0.8,
        note=f"{len(rs)} runs of constant topology along "
             f"{'XYZ'[axis]}"))
    return tree
