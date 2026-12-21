"""
sheet.py
====================================================================
Thin-walled parts as a THICKENED SURFACE, not as stacked solids.

A moulded clip, a bracket, a bent panel: the designer drew a curve, made
a surface from it and thickened it. Inventor's own trees say so -
model_2080's .ipt carries ExtrusionSrf1 + Thicken1, model_3040's carries
Boundary + OffsetSrf + Extend.

Reconstructing such a part as solids is what produces the staircase.
Measured over the 30-part benchmark, 12 parts are thin-walled and they
hold the entire bottom of the IoU table, with trees of up to 192
features, while every part that is not thin-walled sits at 0.94-1.00.

HOW THE MID-CURVE IS FOUND
--------------------------
The first attempt pulled each vertex inward along its own normal by half
the wall. That is noisy exactly where it matters - at an edge or corner a
vertex normal points diagonally - and it reconstructed sections at IoU
0.07-0.41, worse than the strategies it was meant to replace.

This uses the MEDIAL AXIS instead: densely sample the section boundary,
take the Voronoi diagram of those samples, and keep the Voronoi vertices
lying inside the section at roughly half a wall from the boundary. Those
points are the sheet centre-line by construction. Measured on the same
sections, the same way:

    part          normal-offset   medial
    model_2335        0.067        0.876
    model_3191        0.335        0.818
    model_2186        0.168        0.771
    model_3020        0.385        0.667
    model_3040        0.413        0.510

Stations along the axis give one set of curves each; curves are matched
between neighbouring stations into STRANDS, and each strand becomes a
loft through its curves plus a thicken.
"""

from __future__ import annotations

import numpy as np

#: most lofted strands worth emitting; beyond this the tree stops
#: being easier to read than the stack it replaces
MAX_STRANDS = 16


def wall_thickness(mesh) -> float:
    """Sheet thickness. For a thin sheet the surface is two nearly equal
    faces, so area ~ 2 x plan area and 2V/A gives the wall directly."""
    a = float(mesh.area)
    return 2.0 * float(mesh.volume) / a if a > 0 else 0.0


def is_sheet(mesh, max_ratio: float = 0.22) -> bool:
    """Thin enough that a surface describes it better than a solid.

    Compared against the MIDDLE extent, not the smallest: the smallest
    extent of a sheet is often the sheet thickness itself, and the ratio
    would then be ~1 for exactly the parts this should catch.
    """
    t = wall_thickness(mesh)
    ext = np.asarray(mesh.extents, dtype=float)
    m = float(np.sort(ext)[1])
    return bool(t > 0 and m > 0 and t / m < max_ratio)


def _dense_boundary(poly, step):
    """Evenly spaced points along every ring of the section.

    Vectorised: interpolating one point at a time cost 5.9 s of a 32 s
    build on model_2186, for what is a single array operation.
    """
    import shapely
    from shapely.geometry import LineString
    out = []
    for ring in [poly.exterior] + list(poly.interiors):
        ls = LineString(ring)
        n = max(8, int(ls.length / step))
        d = np.linspace(0.0, ls.length, n, endpoint=False)
        out.append(shapely.get_coordinates(
            shapely.line_interpolate_point(ls, d)))
    return np.vstack(out) if out else np.empty((0, 2))


def medial_points(poly, t: float, step=None) -> np.ndarray:
    """Points on the centre-line of one section.

    Voronoi vertices of a dense boundary sampling that fall inside the
    section, between a quarter and 1.2 walls from the boundary. The lower
    bound drops vertices hugging the boundary (a sampling artefact); the
    upper bound drops vertices anywhere the section is too fat to be
    sheet, so a part that is only partly thin contributes only its thin
    regions.
    """
    from shapely.geometry import Point, LineString
    from scipy.spatial import Voronoi

    if step is None:
        step = max(t / 3.0, 1e-3)
    B = _dense_boundary(poly, step)
    if len(B) < 8:
        return np.empty((0, 2))
    try:
        vor = Voronoi(B)
    except Exception:
        return np.empty((0, 2))
    V = np.asarray(vor.vertices, dtype=float)
    if len(V) == 0:
        return np.empty((0, 2))

    # Vectorised on purpose. Testing each Voronoi vertex with
    # poly.contains(Point(p)) and then min(ring.distance(...)) in a
    # Python loop cost 39 s on model_2186 alone - far too slow to run
    # inside analyze(). shapely 2 does both over whole arrays.
    import shapely
    inside = shapely.contains_xy(poly, V[:, 0], V[:, 1])
    if not inside.any():
        return np.empty((0, 2))
    V = V[inside]
    pts = shapely.points(V)
    d = shapely.distance(poly.boundary, pts)
    keep = (d > 0.25 * t) & (d < 1.2 * t)
    return V[keep] if keep.any() else np.empty((0, 2))


def components(P2: np.ndarray, step: float, min_pts: int = 5):
    """Split a station's points into separately-walked pieces.

    A section through a bracket is usually SEVERAL disjoint lengths of
    wall. Forcing them into one polyline draws chords across the gaps
    between them.
    """
    from scipy.spatial import cKDTree
    if len(P2) == 0:
        return []
    tree = cKDTree(P2)
    seen = np.zeros(len(P2), dtype=bool)
    out = []
    for i in range(len(P2)):
        if seen[i]:
            continue
        stack, comp = [i], []
        seen[i] = True
        while stack:
            j = stack.pop()
            comp.append(j)
            for k in tree.query_ball_point(P2[j], 3.0 * step):
                if not seen[k]:
                    seen[k] = True
                    stack.append(k)
        if len(comp) >= min_pts:
            out.append(P2[comp])
    return out


def order_curve(P2: np.ndarray, step: float) -> list:
    """Walk a 2-D point cloud into one ordered polyline.

    Start at the extreme along the first principal direction - an END of
    the curve, not somewhere in its middle - then step to the nearest
    point not yet taken. The walk STOPS when the next point is further
    than a few sample spacings; without that it leaps across the part and
    draws a chord through empty space.
    """
    from scipy.spatial import cKDTree
    if len(P2) < 3:
        return [[float(x), float(y)] for x, y in P2]

    Q = P2 - P2.mean(0)
    _, _, Vt = np.linalg.svd(Q, full_matrices=False)
    start = int(np.argmin(Q @ Vt[0]))

    tree = cKDTree(P2)
    used = np.zeros(len(P2), dtype=bool)
    used[start] = True
    order, cur = [start], start
    while True:
        nb = [j for j in tree.query_ball_point(P2[cur], 6.0 * step)
              if not used[j]]
        if not nb:
            break
        d = np.linalg.norm(P2[nb] - P2[cur], axis=1)
        nxt = nb[int(np.argmin(d))]
        used[nxt] = True
        order.append(nxt)
        cur = nxt
    return [[float(P2[i][0]), float(P2[i][1])] for i in order]


def walk_all(P2: np.ndarray, step: float, min_pts: int = 4) -> list:
    """Cover EVERY point of a component, not just one path through it.

    A medial axis branches wherever the sheet does - a T-junction, a rib
    meeting a wall - and `order_curve` walks a single path, so every
    other branch was silently discarded. That is why the assembled tree
    scored far below what the raw medial points promised (model_2335:
    0.876 of the section recovered by the points, 0.32 by the tree).

    Walk, remove what was used, and walk again until nothing substantial
    is left. Each pass comes back as its own polyline.
    """
    remaining = np.asarray(P2, dtype=float)
    out = []
    for _ in range(12):                     # branches, not an open loop
        if len(remaining) < min_pts:
            break
        path = order_curve(remaining, step)
        if len(path) < 2:
            break
        out.append(path)
        taken = {(round(x, 9), round(y, 9)) for x, y in path}
        keep = [i for i, q in enumerate(remaining)
                if (round(float(q[0]), 9), round(float(q[1]), 9)) not in taken]
        if len(keep) == len(remaining):
            break
        remaining = remaining[keep]
    return out


def simplify_curve(curve, tol: float):
    """Drop points that add nothing, so the sketch is a few segments and
    not a few hundred."""
    from shapely.geometry import LineString
    if len(curve) < 3:
        return curve
    ls = LineString(curve).simplify(tol)
    return [[float(x), float(y)] for x, y in ls.coords]


def station_curves(mesh_z, t: float, n_stations: int = 9, tol_frac=0.35):
    """Ordered mid-curves at each station along +Z.

    Returns (stations, curves) where curves[i] is a LIST of polylines -
    one per disjoint piece of wall at that station.
    """
    from . import prismatic as P
    b = mesh_z.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    if hi - lo <= 1e-9:
        return [], []
    step = max(t / 3.0, 1e-3)
    tol = tol_frac * t

    stations, curves = [], []
    for z in np.linspace(lo + 0.05 * (hi - lo), hi - 0.05 * (hi - lo),
                         n_stations):
        sec = P._section_poly(mesh_z, float(z))
        if sec is None or sec.is_empty:
            continue
        pieces = []
        for q in list(getattr(sec, "geoms", [sec])):
            M = medial_points(q, t, step)
            if len(M) < 5:
                continue
            for comp in components(M, step):
                for path in walk_all(comp, step):
                    c = simplify_curve(path, tol)
                    if len(c) >= 2:
                        pieces.append(c)
        if pieces:
            stations.append(float(z))
            curves.append(pieces)
    return stations, curves


def _centroid(c):
    return np.asarray(c, dtype=float).mean(0)


def _footprint(curve, half):
    from shapely.geometry import LineString
    return LineString(curve).buffer(half, cap_style=2, join_style=2)


def _overlap(A, B):
    """How much two thickened footprints share, 0..1.

    Overlap is a far better test of "these are the same wall, one station
    apart" than distance between centroids: a long L-shaped piece and a
    short straight one can share a centroid and be nothing alike, and a
    curved piece's centroid may not even lie on it.

    Takes the footprints already built. Re-buffering inside the matching
    loop cost 21 308 buffer calls and 6.7 s of a 32 s build.
    """
    m = min(A.area, B.area)
    if m <= 0:
        return 0.0
    try:
        return float(A.intersection(B).area) / m
    except Exception:
        return 0.0


def strands(stations, curves, half, min_overlap: float = 0.25):
    """Chain each station's pieces into strands running ALONG the part.

    Three things this must get right, each of which was measured wrong
    before:

    * Match on FOOTPRINT OVERLAP, not centroid distance (see _overlap).
    * A piece may continue MORE THAN ONE strand. Walls merge and split
      along a part; forcing one-to-one matching broke a strand every time
      two walls met and started fresh ones after.
    * Keep strands only one station long. Dropping them (the old
      `len(st) >= 2`) silently threw away that station's material, which
      is exactly the coverage the reconstruction was missing.
    """
    if not stations:
        return []
    # footprints built ONCE per piece, then reused for every comparison
    fps = [[_footprint(c, half) for c in group] for group in curves]

    open_ = [([stations[0]], [c], fps[0][i])
             for i, c in enumerate(curves[0])]
    done = []
    for k in range(1, len(stations)):
        nxt = list(curves[k])
        nxt_fp = fps[k]
        claimed = set()
        still = []
        for st, cs, fp in open_:
            if st[-1] != stations[k - 1]:
                done.append((st, cs))
                continue
            best_j, best_ov = -1, 0.0
            for j in range(len(nxt)):
                ov = _overlap(fp, nxt_fp[j])
                if ov > best_ov:
                    best_j, best_ov = j, ov
            if best_j >= 0 and best_ov >= min_overlap:
                claimed.add(best_j)
                st.append(stations[k])
                cs.append(nxt[best_j])
                still.append((st, cs, nxt_fp[best_j]))
            else:
                done.append((st, cs))
        for j, c in enumerate(nxt):
            if j not in claimed:
                still.append(([stations[k]], [c], nxt_fp[j]))
        open_ = still
    done.extend([(st, cs) for st, cs, _ in open_])
    return done


def residual_prisms(mesh_z, stations, curves, t, min_area_frac=0.01):
    """Solid runs for whatever the lofted walls do not explain.

    A sheet part's walls do not all run the same way. Sectioning along
    one axis captures every wall PARALLEL to it, but a plate lying
    ACROSS the axis shows up as one fat blob in the section, has no
    medial axis at the wall scale, and is dropped entirely. Measured on
    model_2186: most stations reconstruct at IoU 0.79-0.82, and two do
    not - `true 2843 -> recon 0` and `true 6144 -> recon 298`. Those two
    are the cross-plates, and they were most of the missing material.

    So take the residual - section minus what the walls already cover -
    and collapse it down the axis into a few prisms. A plate across the
    axis is a short run of near-identical residuals, which is exactly one
    extrusion.
    """
    from shapely.geometry import LineString
    from shapely.ops import unary_union
    from . import prismatic as P

    if not stations:
        return []
    ext = np.asarray(mesh_z.extents, dtype=float)
    min_area = max(min_area_frac * float(ext[0] * ext[1]), 1.0)
    simplify = max(0.05, 0.0012 * float(ext.max()))
    half = t / 2.0

    resid = []
    for z, group in zip(stations, curves):
        sec = P._section_poly(mesh_z, float(z))
        if sec is None or sec.is_empty:
            resid.append(None)
            continue
        parts = [LineString(c).buffer(half * 1.15, cap_style=2, join_style=2)
                 for c in group if len(c) >= 2]
        r = sec
        if parts:
            try:
                r = sec.difference(unary_union(parts))
            except Exception:
                r = sec
        resid.append(None if r.is_empty or r.area < min_area else r)

    # collapse consecutive stations whose residual is the same shape
    out = []
    n = len(stations)
    dz = ((stations[-1] - stations[0]) / max(n - 1, 1)) if n > 1 else 0.0
    k = 0
    while k < n:
        if resid[k] is None:
            k += 1
            continue
        j = k + 1
        while j < n and resid[j] is not None:
            u = resid[k].union(resid[j]).area
            if u <= 0 or resid[k].intersection(resid[j]).area / u < 0.80:
                break
            j += 1
        z0 = stations[k] - 0.5 * dz
        z1 = stations[j - 1] + 0.5 * dz
        for o, h in P._rings_of(resid[k], min_area, simplify):
            out.append((o, h, float(z0), float(z1)))
        k = j
    return out


def build_sheet_tree(stl_path, part_id=None, mesh=None, axis=None,
                     n_stations: int = 9):
    """A thickened-surface reconstruction, or None if this is not sheet.

    One SheetLoft per strand. Each becomes a lofted surface plus a
    Thicken in Inventor - two features per strand, against the twenty to
    sixty stacked prisms these parts get today.
    """
    import os
    import trimesh
    import warnings
    warnings.filterwarnings("ignore")
    from .ir import Tree, Group, SheetLoft
    from . import recognize, prismatic

    if mesh is None:
        mesh = trimesh.load(str(stl_path), process=True)
    if part_id is None:
        part_id = os.path.splitext(os.path.basename(str(stl_path)))[0]
    if not is_sheet(mesh):
        return None

    if axis is None:
        # Pick the axis by MEASURING each one, not by a proxy.
        #
        # Section similarity looked like the right proxy and is not: it
        # picked X for model_2335 (right, 0.503) and Z for model_3040
        # (wrong, 0.164 against 0.363 for Y). What a loft needs is that
        # the mid-curves chain along the axis, and the cheapest honest
        # test of that is to build a coarse tree on each axis and score
        # it. Coarse is enough to rank them; the winner is then rebuilt
        # at full station count by the caller's recursion.
        best_a, best_i = None, -1.0
        for a in (0, 1, 2):
            try:
                cand = build_sheet_tree(stl_path, part_id, mesh=mesh,
                                        axis=a, n_stations=7)
                if cand is None:
                    continue
                from . import evaluate as _ev
                mz_a = prismatic._reorient_to_z(mesh, a)
                iou = _ev.score_slabs(cand, mz_a, slabs=32,
                                      per_slab=1200).get("iou", 0.0)
                if iou > best_i:
                    best_a, best_i = a, iou
            except Exception:
                continue
        if best_a is None:
            return None
        axis = best_a

    mesh_z = prismatic._reorient_to_z(mesh, axis)
    t = wall_thickness(mesh_z)
    if t <= 0:
        return None

    st, cvs = station_curves(mesh_z, t, n_stations=n_stations)
    if not st:
        return None
    S = strands(st, cvs, half=t / 2.0)
    if not S:
        return None

    # Cap the number of strands. Raising the station count buys accuracy
    # but fragments the walls - model_2186 went to 163 strands at 25
    # stations, which is 326 Inventor features and no better to read than
    # the stack it replaces. Keep the strands that carry the most
    # material and let residual_prisms pick up the rest as a handful of
    # solids, which is both fewer features and the truer description of a
    # short stub of wall.
    def _weight(sc):
        s_st, s_cv = sc
        span = max(s_st[-1] - s_st[0], 1e-6)
        length = 0.0
        for c in s_cv:
            a = np.asarray(c, dtype=float)
            if len(a) > 1:
                length += float(np.linalg.norm(np.diff(a, axis=0),
                                               axis=1).sum())
        return length * span / max(len(s_cv), 1)

    if len(S) > MAX_STRANDS:
        S = sorted(S, key=_weight, reverse=True)[:MAX_STRANDS]

    # residuals are measured against the strands we actually KEEP, so
    # dropped stubs come back as solids instead of vanishing
    kept = {z: [] for z in st}
    for s_st, s_cv in S:
        for z, c in zip(s_st, s_cv):
            kept.setdefault(z, []).append(c)
    cvs_kept = [kept.get(z, []) for z in st]

    b = mesh_z.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    T = recognize.canonical_transform(axis)

    tree = Tree(part_id=part_id, source=str(stl_path))
    tree.measurements = recognize._base_measurements(mesh_z, axis, 0.0, T)
    tree.measurements["strategy"] = "sheet"
    tree.measurements["sheet_axis"] = "XYZ"[axis]
    tree.measurements["wall_mm"] = round(t, 3)
    tree.measurements["strand_count"] = len(S)

    # Each strand covers only the run of stations it actually spans.
    # Giving every strand the whole part's z-range (z_from=lo, z_to=hi)
    # stretched a strand that lives in the middle of the part over the
    # entire height, and that excess material was a large part of why the
    # assembled tree scored so far below its own sections.
    dz = ((hi - lo) / max(len(st) - 1, 1)) if len(st) > 1 else (hi - lo)
    feats = []
    for s_st, s_cv in S:
        zf = max(lo, s_st[0] - 0.5 * dz)
        zt = min(hi, s_st[-1] + 0.5 * dz)
        if zt - zf <= 1e-9:
            continue
        feats.append(SheetLoft(stations=s_st, curves=s_cv, thickness=t,
                               z_from=zf, z_to=zt, axis_index=2))
    if not feats:
        return None
    tree.groups.append(Group(
        name="Sheet", op="join", features=feats,
        confidence=0.75,
        note=f"{len(feats)} lofted surface(s) thickened to {t:.2f} mm"))

    # Solid runs for the walls that lie across the section axis
    from .ir import Prism
    extra = residual_prisms(mesh_z, st, cvs_kept, t)
    if extra:
        tree.groups.append(Group(
            name="Sheet_Solids", op="join",
            features=[Prism(outline=o, holes=h, z_from=z0, z_to=z1)
                      for o, h, z0, z1 in extra],
            confidence=0.7,
            note=f"{len(extra)} solid region(s) the walls do not explain"))
        tree.measurements["residual_prisms"] = len(extra)
    return tree


def _axis_score(mesh, axis, n=7):
    """How alike the sections normal to `axis` are - a loft wants the
    axis the part actually runs along."""
    from . import prismatic as P
    mz = P._reorient_to_z(mesh, axis)
    b = mz.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    if hi - lo <= 1e-9:
        return 0.0
    ps = []
    for z in np.linspace(lo + 0.1 * (hi - lo), hi - 0.1 * (hi - lo), n):
        p = P._section_poly(mz, float(z))
        if p is not None and not p.is_empty:
            ps.append(p)
    if len(ps) < 3:
        return 0.0
    # Compare against the MEDIAN-area section, not the largest. The
    # largest is whatever station happens to cut through the biggest
    # feature, and measuring similarity to that penalises exactly the
    # axis the part runs along: model_2335's sections are 98.6% alike
    # down X except at one flange station, and scoring against the flange
    # made X look worse than Y, so the loft was run across the part
    # instead of along it.
    ref = sorted(ps, key=lambda q: q.area)[len(ps) // 2]
    sc = []
    for p in ps:
        u = ref.union(p).area
        sc.append(ref.intersection(p).area / u if u > 0 else 0.0)
    return float(np.mean(sc))
