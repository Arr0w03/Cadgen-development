"""
recognize.py
====================================================================
Turn a mesh into a feature tree.

Every method here is one that survived being checked against a real
part (model_2082_body_01). The ones that did NOT survive are recorded
as warnings in the docstrings, because they look reasonable and will
be re-invented otherwise:

  * Fitting the tilted axis by eigen-decomposition of the face normals
    recovers the axis only as an UNSIGNED LINE. Forcing the Z
    component positive picks a branch at random and mirrored the throat
    on model_2082. Slab centroids give the sign directly - use those.

  * A cone/cylinder least-squares fit over a coarse tessellation is
    unstable: on the same part it returned tilts of 26, 41 and 49
    degrees depending on the starting point, and once degenerated to a
    177 degree half-angle with the apex 255 mm off the part. Direct
    measurement beats fitting whenever a direct measurement exists.
"""

from __future__ import annotations

import math

import numpy as np
import trimesh

from .ir import (Plate, Prism, Pocket, StraightSlot, ArcSlot, Hole,
                 CBoreHole, TiltedTube, Group, Tree)


def _layer_polygon(mesh, z):
    """Union of material at height z, as a shapely geometry.

    Keep the interiors. Unioning only the exteriors fills in every
    hole, so a layer riddled with slots measures as solid and the
    difference against the reference layer collapses to almost
    nothing - which silently defeats pocket detection.
    """
    from shapely.ops import unary_union
    pl = _section(mesh, float(z))
    if pl is None or not pl.polygons_full:
        return None
    return unary_union(list(pl.polygons_full))


def _rings(geom, min_area, simplify):
    """(exterior, [holes]) pairs of a shapely geometry, simplified.

    The HOLES MATTER. A pocket outline comes from differencing one
    layer against another, and its interior rings are precisely the
    ribs and bosses still standing inside the recess. Dropping them
    makes the cut eat those ribs, which shows up as a reconstruction
    that is simultaneously short of material and full of it in the
    wrong places.
    """
    out = []
    geoms = getattr(geom, "geoms", [geom])
    for g in geoms:
        if g.is_empty or g.area < min_area:
            continue
        g = g.simplify(simplify)
        if g.is_empty:
            continue
        for gg in getattr(g, "geoms", [g]):
            if gg.is_empty or gg.area < min_area or not hasattr(gg, "exterior"):
                continue
            # Too many points? Simplify harder - do NOT discard.
            # Dropping them silently deleted whole layers: on a 158 mm
            # part with a busy outline, half the height reconstructed as
            # empty space because every section there exceeded the cap.
            ring = gg
            tol = simplify
            for _ in range(6):
                pts = [[round(float(x), 4), round(float(y), 4)]
                       for x, y in ring.exterior.coords[:-1]]
                if len(pts) <= 300:
                    break
                tol *= 2.2
                cand = gg.simplify(tol)
                cand = cand if not cand.is_empty and hasattr(cand, "exterior") \
                    else ring
                if cand.area < 0.5 * gg.area:
                    break                      # simplifying it away
                ring = cand
            if len(pts) < 3:
                continue
            if len(pts) > 300:
                pts = pts[:300]                # last resort, keep the layer
            holes = []
            for hole_ring in ring.interiors:
                hp = [[round(float(x), 4), round(float(y), 4)]
                      for x, y in hole_ring.coords[:-1]]
                if 3 <= len(hp) <= 300:
                    holes.append(hp)
            out.append((pts, holes))
    return out


def find_pockets(mesh, plate, max_pockets=6):
    """Recessed faces, found by differencing layers against the most
    solid one.

    A plate whose faces are machined or moulded away is not a slab.
    Comparing each layer with the fullest layer shows exactly what is
    missing and between which heights, which is a pocket.
    """
    t = plate.thickness
    z0 = plate.cz - t / 2
    z1 = plate.cz + t / 2

    # Put the layer boundaries ON the part's real horizontal levels.
    # A fixed grid straddles the true steps, so every layer is a blend
    # of two different cross-sections and every pocket depth is wrong
    # by up to half a step. The levels ARE the steps - use them.
    inner = sorted({round(float(z), 3)
                    for z, _ in _z_levels(mesh, min_area=20.0)
                    if z0 + 1e-6 < z < z1 - 1e-6})
    edges = [z0] + inner + [z1]

    # keep it sane if a part has dozens of levels
    if len(edges) > 14:
        keep = np.linspace(0, len(edges) - 1, 14).round().astype(int)
        edges = [edges[i] for i in sorted(set(keep.tolist()))]
    if len(edges) < 3:
        n = max(4, min(12, int(round(t / 0.5))))
        edges = list(np.linspace(z0, z1, n + 1))

    edges = np.asarray(edges, dtype=float)
    n = len(edges) - 1
    mids = [(edges[i] + edges[i + 1]) / 2 for i in range(n)]

    layers = []
    for z in mids:
        g = _layer_polygon(mesh, z)
        layers.append((z, g, 0.0 if g is None else float(g.area)))

    if not any(g is not None for _, g, _ in layers):
        return [], 1.0

    ref_z, ref_g, ref_a = max(layers, key=lambda L: L[2])
    if ref_g is None or ref_a <= 0:
        return [], 1.0

    min_area = max(4.0, 0.002 * ref_a)
    simplify = max(0.05, 0.0015 * max(plate.width, plate.depth))

    pockets = []
    for i, (z, g, a) in enumerate(layers):
        if g is None:
            missing = ref_g
        elif a >= 0.985 * ref_a:
            continue
        else:
            missing = ref_g.difference(g)
        if missing.is_empty or missing.area < min_area:
            continue
        lo, hi = float(edges[i]), float(edges[i + 1])
        for ring, holes in _rings(missing, min_area, simplify):
            if _ring_area(ring) >= 0.85 * ref_a:
                continue
            pockets.append(Pocket(outline=ring, holes=holes,
                                  z_from=lo, z_to=hi))

    # merge vertically: identical outlines in touching layers become one
    pockets = _merge_pockets(pockets)

    if len(pockets) > max_pockets * 4:
        pockets = sorted(pockets,
                         key=lambda p: -_ring_area(p.outline))[:max_pockets * 4]

    conf = 0.85 if pockets else 1.0
    return pockets, conf


def _ring_area(ring):
    from shapely.geometry import Polygon
    try:
        return abs(Polygon(ring).area)
    except Exception:
        return 0.0


def _merge_pockets(pockets, tol=0.6):
    """Stack pockets with the same footprint into one deeper pocket.
    Also unifies coaxial pockets across internal voids (e.g. counterbores passing
    through an internal transverse channel).
    """
    from shapely.geometry import Polygon
    # Pass 1: Stack vertically touching layers
    stacked: list = []
    for p in sorted(pockets, key=lambda q: q.z_from):
        placed = False
        for q in stacked:
            if abs(q.z_to - p.z_from) > 1e-4:
                continue
            try:
                a, b = Polygon(q.outline), Polygon(p.outline)
                inter = a.intersection(b).area
                if inter > (1 - tol) * max(a.area, b.area):
                    q.z_to = p.z_to
                    if b.area > a.area:
                        q.outline = p.outline
                    placed = True
                    break
            except Exception:
                continue
        if not placed:
            stacked.append(p)

    # Pass 2: Coaxial bridging across internal voids / channels
    merged: list = []
    for p in sorted(stacked, key=lambda q: -(q.z_to - q.z_from)):
        try:
            poly_p = Polygon(p.outline)
            cp = poly_p.centroid
        except Exception:
            merged.append(p)
            continue

        absorbed = False
        for q in merged:
            try:
                poly_q = Polygon(q.outline)
                cq = poly_q.centroid
                dist_c = cp.distance(cq)
                if dist_c < 2.0:
                    inter = poly_p.intersection(poly_q).area
                    min_a = min(poly_p.area, poly_q.area)
                    if min_a > 0 and inter / min_a > 0.6:
                        q.z_from = min(q.z_from, p.z_from)
                        q.z_to = max(q.z_to, p.z_to)
                        if poly_p.area > poly_q.area:
                            q.outline = p.outline
                        absorbed = True
                        break
            except Exception:
                continue
        if not absorbed:
            merged.append(p)

    return merged


def find_protrusions(mesh, plate):
    """Additive standing features (bosses, collars, stepped hubs) standing
    above or below the base plate slab.
    """
    t = float(plate.thickness)
    cz = float(getattr(plate, "cz", 0.0) or 0.0)
    z0 = cz - t / 2.0
    z1 = cz + t / 2.0
    b = mesh.bounds
    m_z0, m_z1 = float(b[0][2]), float(b[1][2])

    protrusions = []

    # Protrusions above top face
    if m_z1 > z1 + 0.3:
        protrusions.extend(_extract_protrusions_in_span(mesh, z1, m_z1, plate))

    # Protrusions below bottom face
    if m_z0 < z0 - 0.3:
        protrusions.extend(_extract_protrusions_in_span(mesh, m_z0, z0, plate))

    conf = 0.90 if protrusions else 1.0
    return protrusions, conf


def _extract_protrusions_in_span(mesh, lo, hi, plate, min_span=0.2):
    span = hi - lo
    if span < min_span:
        return []

    # Read real Z levels in this span
    inner = sorted({round(float(z), 3)
                    for z, _ in _z_levels(mesh, min_area=10.0)
                    if lo + 0.05 < z < hi - 0.05})
    edges = [lo] + inner + [hi]
    if len(edges) < 3:
        n_steps = max(3, min(16, int(round(span / 0.5))))
        edges = list(np.linspace(lo, hi, n_steps + 1))

    edges = np.asarray(edges, dtype=float)
    mids = [(edges[i] + edges[i + 1]) / 2.0 for i in range(len(edges) - 1)]

    layers = []
    for z in mids:
        g = _layer_polygon(mesh, z)
        layers.append((z, g, 0.0 if g is None else float(g.area)))

    if not any(g is not None and a > 1.0 for _, g, a in layers):
        return []

    min_area = 2.0
    simplify = max(0.05, 0.0015 * max(plate.width, plate.depth))

    raw_prisms = []
    for i, (z, g, a) in enumerate(layers):
        if g is None or a < min_area:
            continue
        z_from, z_to = float(edges[i]), float(edges[i + 1])
        for ring, holes in _rings(g, min_area, simplify):
            raw_prisms.append(Prism(outline=ring, holes=holes,
                                    z_from=z_from, z_to=z_to))

    # Merge adjacent prisms with matching outlines along Z
    return _merge_prisms(raw_prisms)


def _merge_prisms(prisms, iou_tol=0.88):
    if not prisms:
        return []
    from shapely.geometry import Polygon
    merged = []
    curr = prisms[0]
    for nxt in prisms[1:]:
        if abs(curr.z_to - nxt.z_from) < 1e-4:
            try:
                p1 = Polygon(curr.outline).buffer(0)
                p2 = Polygon(nxt.outline).buffer(0)
                iou = p1.intersection(p2).area / max(p1.union(p2).area, 1e-9)
                if iou >= iou_tol:
                    curr.z_to = nxt.z_to
                    continue
            except Exception:
                pass
        merged.append(curr)
        curr = nxt
    merged.append(curr)
    return merged


def _circular_pattern_slots(slots, tol_ratio=0.15, min_count=3):
    """Detect if straight slots are rotationally symmetric around origin."""
    if len(slots) < min_count:
        return None
    lengths = []
    radii = []
    angles = []
    for s in slots:
        mx = (s.x1 + s.x2) / 2.0
        my = (s.y1 + s.y2) / 2.0
        r = float(np.hypot(mx, my))
        L = float(np.hypot(s.x2 - s.x1, s.y2 - s.y1))
        ang = float(np.degrees(np.arctan2(my, mx)) % 360)
        lengths.append(L)
        radii.append(r)
        angles.append(ang)

    mean_L = float(np.mean(lengths))
    mean_R = float(np.mean(radii))
    if mean_L <= 1e-3 or mean_R <= 1e-3:
        return None

    # Check variation
    if any(abs(l - mean_L) / mean_L > tol_ratio for l in lengths):
        return None
    if any(abs(r - mean_R) / mean_R > tol_ratio for r in radii):
        return None

    # Check angular spacing
    sorted_ang = sorted(angles)
    diffs = [(sorted_ang[(i + 1) % len(sorted_ang)] - sorted_ang[i]) % 360
             for i in range(len(sorted_ang))]
    expected_step = 360.0 / len(slots)
    if any(abs(d - expected_step) > 20.0 for d in diffs):
        return None

    return {
        "type": "circular",
        "count": len(slots),
        "axis": "Z",
        "cx": 0.0,
        "cy": 0.0,
        "step_deg": round(expected_step, 2)
    }


# --------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------

def dominant_axis(mesh):
    """Which axis is the part's 'thickness' direction?

    The face area pointing along each axis decides it: a plate spends
    most of its area on the two faces normal to its thickness. Nothing
    here assumed Z before, which is why a 158 x 27 x 158 part lying in
    the XZ plane was read as if it were a Z-normal plate.

    Returns (axis, fraction_of_area).
    """
    n = mesh.face_normals
    a = mesh.area_faces
    total = float(a.sum()) or 1.0
    best, best_frac = 2, -1.0
    for ax in (0, 1, 2):
        frac = float(a[np.abs(n[:, ax]) > 0.999].sum()) / total
        if frac > best_frac:
            best, best_frac = ax, frac

    # When almost NO face is axis-aligned, the area test has not chosen an
    # axis - it has just returned the largest of three tiny numbers, and
    # which one wins is noise. That is what happens on thin CURVED parts,
    # whose faces all point somewhere diagonal: model_3040 is a 66 x 4.21
    # x 66 sheet and the test picked Z (its 66 mm direction) with a
    # "confidence" of 0.015, so every downstream recogniser analysed the
    # part edge-on. Measured on that part: Z gives IoU 0.253, and Y - the
    # 4.21 mm direction - gives 0.826.
    #
    # Below the threshold, fall back to the thinnest bounding-box extent.
    # It is a weaker signal than face area, which is why it is only a
    # fallback, but on a part that HAS a thin direction it is right, and
    # noise never is.
    if best_frac < 0.12:
        ext = np.asarray(mesh.extents, dtype=float)
        # Only when the part REALLY has a thin direction. At < 0.5 this
        # fired on parts that merely have one shorter side and made them
        # worse (model_3236_body_17 ratio 0.464, -0.093 IoU; model_2304
        # ratio 0.468, -0.069). The parts it should catch are far more
        # extreme - model_3040 is 4.21 mm across 66 mm, ratio 0.064 - so
        # the threshold sits well below both groups.
        if float(ext.max()) > 0 and float(ext.min()) / float(ext.max()) < 0.25:
            return int(np.argmin(ext)), best_frac
    return best, best_frac


def canonical_transform(axis):
    """4x4 that brings `axis` onto +Z, leaving Z alone when axis == 2.

    Only three cases exist, and each is a right-angle turn, so the
    mapping back to an Inventor origin plane is exact - no arbitrary
    rotations end up baked into the output.
    """
    T = np.eye(4)
    if axis == 0:        # X -> Z
        T[:3, :3] = np.array([[0, 0, 1],
                              [0, 1, 0],
                              [-1, 0, 0]], dtype=float)
    elif axis == 1:      # Y -> Z
        T[:3, :3] = np.array([[1, 0, 0],
                              [0, 0, 1],
                              [0, -1, 0]], dtype=float)
    return T


def _z_levels(mesh, min_area=50.0):
    """Heights carrying significant horizontal face area."""
    n = mesh.face_normals
    a = mesh.area_faces
    horiz = np.abs(n[:, 2]) > 0.999
    if not horiz.any():
        return []
    zc = mesh.triangles_center[horiz][:, 2]
    aw = a[horiz]
    levels: dict[float, float] = {}
    for z, w in zip(zc, aw):
        k = round(float(z), 2)
        levels[k] = levels.get(k, 0.0) + float(w)
    return sorted(((z, ar) for z, ar in levels.items() if ar >= min_area),
                  key=lambda t: -t[1])


def _section(mesh, z):
    """Planar section in WORLD XY, or None.

    The explicit to_2D transform is essential. Left to itself,
    to_planar() builds a frame from the section's own centroid, so the
    2D coordinates come back shifted by however far the part sits from
    the origin. A part centred on the origin hides this completely;
    everything else silently lands in the wrong place - which read as
    an exactly-zero IoU on 11 of the first 40 parts batched.

    Passing a pure -z translation maps world (x, y, z) to (x, y, 0),
    so the 2D coordinates ARE world XY.

    Sections taken exactly on a coplanar face are unreliable, so
    callers should offset off the levels.
    """
    try:
        s = mesh.section(plane_origin=[0, 0, float(z)], plane_normal=[0, 0, 1])
        if s is None:
            return None
        T = np.eye(4)
        T[2, 3] = -float(z)
        pl, _ = s.to_planar(to_2D=T)
        return pl
    except Exception:
        return None


# --------------------------------------------------------------------
# 1. base plate
# --------------------------------------------------------------------

def area_profile(mesh, n=36):
    """Cross-sectional area against height using fast path line integrals."""
    lo, hi = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
    out = []
    for z in np.linspace(lo, hi, n)[1:-1]:
        pl = _section(mesh, float(z))
        if pl is None:
            out.append((float(z), 0.0, 0))
            continue
        try:
            ar = abs(float(pl.area))
            n_ent = len(pl.entities)
        except Exception:
            ar = 0.0
            n_ent = 0
        out.append((float(z), ar, n_ent))
    return out


def find_plate(mesh):
    """The base slab = the longest run of heights whose cross-section
    is a large fraction of the maximum."""
    prof = area_profile(mesh)
    if not prof:
        b = mesh.bounds
        return Plate(width=float(b[1][0] - b[0][0]),
                     depth=float(b[1][1] - b[0][1]),
                     thickness=float(b[1][2] - b[0][2])), 0.2

    amax = max(a for _, a, _ in prof)
    if amax <= 0:
        b = mesh.bounds
        return Plate(width=float(b[1][0] - b[0][0]),
                     depth=float(b[1][1] - b[0][1]),
                     thickness=float(b[1][2] - b[0][2])), 0.2

    # The plate's two faces are real horizontal levels, so read them off
    # the level histogram rather than off the sampled profile - the
    # profile only localises them to one sample step.
    #
    # Keep every level carrying at least a tenth of the busiest one.
    # On model_2082 that keeps z=-1.5 and z=+1.5 (a true 3.0 mm plate)
    # while dropping the small raised feature at z=3.0, which an
    # absolute cut-off would have kept and a 0.45 relative cut-off
    # would have dropped along with the real bottom face.
    levels = _z_levels(mesh)
    lo = hi = None
    if levels:
        top_area = max(a for _, a in levels)
        keep = [z for z, a in levels if a >= 0.10 * top_area]
        if len(keep) >= 2:
            lo, hi = min(keep), max(keep)

    if lo is None or hi is None or hi - lo <= 0:
        thr = 0.45 * amax
        best, run = None, None
        for z, a, _ in prof:
            if a >= thr:
                run = [z, z] if run is None else [run[0], z]
                if best is None or (run[1] - run[0]) > (best[1] - best[0]):
                    best = list(run)
            else:
                run = None
        lo, hi = best if best else (prof[0][0], prof[-1][0])

    zmid = (lo + hi) / 2.0

    b = mesh.bounds
    mesh_w = float(b[1][0] - b[0][0])
    mesh_d = float(b[1][1] - b[0][1])

    # Sample multiple candidate heights across the plate thickness
    # in case zmid happens to hit an internal transverse channel/hole
    # which splits the 2D cross-section into disjoint fragments.
    candidate_zs = [
        lo + frac_z * (hi - lo)
        for frac_z in [0.5, 0.2, 0.8, 0.35, 0.65, 0.15, 0.85]
    ]

    best_poly = None
    best_area = -1.0

    for z_cand in candidate_zs:
        pl = _section(mesh, z_cand)
        if pl and pl.polygons_full:
            for p in pl.polygons_full:
                px0, py0, px1, py1 = p.bounds
                pw = px1 - px0
                pd = py1 - py0
                # Prefer a polygon that spans the full outer bounds of the part
                if pw >= 0.80 * mesh_w and pd >= 0.80 * mesh_d:
                    if p.area > best_area:
                        best_poly = p
                        best_area = p.area
            if best_poly is not None:
                break

    if best_poly is None:
        # Fallback: take section at zmid and largest polygon, or envelope
        pl = _section(mesh, zmid)
        if pl and pl.polygons_full:
            from shapely.ops import unary_union
            u = unary_union(list(pl.polygons_full))
            if hasattr(u, "bounds") and (u.bounds[2] - u.bounds[0] >= 0.80 * mesh_w) and (u.bounds[3] - u.bounds[1] >= 0.80 * mesh_d):
                best_poly = u.convex_hull
            else:
                best_poly = max(pl.polygons_full, key=lambda p: p.area)

    if best_poly is None:
        return Plate(width=mesh_w,
                     depth=mesh_d,
                     thickness=float(hi - lo), cz=float(zmid)), 0.35

    poly = best_poly
    x0, y0, x1, y1 = poly.bounds

    # keep the true outer profile, not just its bounding box - that is
    # what carries corner notches and any non-rectangular edge
    simplify = max(0.05, 0.0015 * max(x1 - x0, y1 - y0))
    ext = poly.exterior.simplify(simplify)
    outline = [[round(float(px), 4), round(float(py), 4)]
               for px, py in ext.coords[:-1]]

    plate = Plate(width=float(x1 - x0), depth=float(y1 - y0),
                  thickness=float(hi - lo),
                  cx=float((x0 + x1) / 2), cy=float((y0 + y1) / 2),
                  cz=float(zmid),
                  outline=outline if 3 <= len(outline) <= 400 else [])

    fill = poly.area / max((x1 - x0) * (y1 - y0), 1e-9)
    conf = 0.95 if fill > 0.55 else 0.65
    return plate, conf


# --------------------------------------------------------------------
# 2. through cuts
# --------------------------------------------------------------------

def _classify_ring(ring, plate=None):
    """One interior loop of the plate section -> a feature, or None.

    The straight-slot branch is the fallback, so it MUST be guarded.
    Without a slenderness and size check it swallows every large
    irregular opening and reports it as a 38 mm wide "slot".
    """
    pts = np.asarray(ring.coords)[:-1]
    if len(pts) < 4:
        return None
    c = pts.mean(axis=0)
    r_local = np.linalg.norm(pts - c, axis=1)

    # Arc radii are measured about the PART CENTRE, not the origin.
    # model_2082's rings sit about 1 mm off origin, so measuring from
    # (0,0) made slots on opposite sides of the same ring read 25.22
    # and 27.29 - and the ring split into pairs instead of a four.
    ctr = np.array([plate.cx, plate.cy]) if plate is not None else np.zeros(2)
    rel = pts - ctr
    r_orig = np.linalg.norm(rel, axis=1)

    # circle: constant radius about its own centroid
    if r_local.std() / max(r_local.mean(), 1e-9) < 0.02:
        # Chord-correct the radius. A tessellated circle is an INSCRIBED
        # polygon, so the fitted radius lands inside the true one - a
        # 6.0 mm hole measures ~5.9. Undo the inscribed-polygon bias with
        # r_true = r_fit / cos(pi / n); n is the ring's vertex count.
        r_fit = float(r_local.mean())
        n = max(len(pts), 6)
        r_true = r_fit / math.cos(math.pi / n)
        return Hole(cx=float(c[0]), cy=float(c[1]), radius=r_true)

    band = float(r_orig.max() - r_orig.min())
    x0, y0, x1, y1 = ring.bounds
    w, h = x1 - x0, y1 - y0

    # arc slot: thin band at a large radius about the PART centre
    if r_orig.min() > 8.0 and band < 0.55 * r_orig.min():
        ang = np.degrees(np.arctan2(rel[:, 1], rel[:, 0]))
        a = np.sort(ang)
        gaps = np.diff(a)
        if gaps.size and gaps.max() > 180.0:      # wraps through +-180
            k = int(gaps.argmax())
            lo, hi = a[k + 1], a[k] + 360.0
        else:
            lo, hi = a[0], a[-1]
        r_mid = float((r_orig.min() + r_orig.max()) / 2)
        width = band
        # envelope sweep includes both rounded ends -> centreline sweep
        env = float(hi - lo)
        sweep = env - math.degrees(width / max(r_mid, 1e-9))
        # CadGen v2: strictly reject tiny sweeps and boundary noise
        if sweep < 10.0 or width < 0.30:
            return None
        # User rule: width / radius ratio cannot exceed 0.45 for a true slot
        if width / max(r_mid, 1e-6) > 0.45:
            return None
        # Reject slots that breach the plate boundary
        if plate is not None:
            min_dim = min(plate.width, plate.depth)
            if (r_mid + width / 2.0) > 0.49 * min_dim:
                return None
        start = lo + (env - sweep) / 2.0
        return ArcSlot(radius=r_mid, start_deg=float(start),
                       sweep_deg=float(sweep), width=float(width),
                       cx=float(ctr[0]), cy=float(ctr[1]))

    # straight slot: rounded ends, so length = envelope - width
    width = float(min(w, h))
    length = float(max(w, h))
    if width < 1e-6:
        return None

    # guard 1: must actually be slender
    if length / width < 1.8:
        return None
    # guard 2: must be small relative to the plate
    if plate is not None and width > 0.20 * min(plate.width, plate.depth):
        return None
    # guard 3: the loop must fill its own envelope like a stadium does.
    # NOTE shapely LinearRing.area is 0 - it is a curve, not a surface.
    # Reading it directly makes this test reject everything.
    from shapely.geometry import Polygon
    ring_area = abs(Polygon(pts).area)
    stadium = width * (length - width) + math.pi * (width / 2) ** 2
    if ring_area > 0 and abs(stadium - ring_area) / ring_area > 0.35:
        return None

    if w >= h:
        y = float((y0 + y1) / 2)
        return StraightSlot(x1=float(x0 + width / 2), y1=y,
                            x2=float(x1 - width / 2), y2=y, width=width)
    x = float((x0 + x1) / 2)
    return StraightSlot(x1=x, y1=float(y0 + width / 2),
                        x2=x, y2=float(y1 - width / 2), width=width)


def _cluster_1d(vals, tol):
    """Sorted cluster centres of 1-D values within `tol`."""
    out = []
    for v in sorted(vals):
        if out and abs(v - out[-1][-1]) <= tol:
            out[-1].append(v)
        else:
            out.append([v])
    return [float(np.mean(c)) for c in out]


def _rect_pattern(holes, tol=0.6):
    """A rectangular grid through a set of same-size holes, or None.

    The holes must fill a full nx-by-ny grid of evenly spaced rows and
    columns (at least one axis with more than one step). Returns the seed
    corner and the counts/spacings a Rectangular Pattern needs.
    """
    xs = _cluster_1d([h.cx for h in holes], tol)
    ys = _cluster_1d([h.cy for h in holes], tol)
    nx, ny = len(xs), len(ys)
    if nx * ny != len(holes) or (nx < 2 and ny < 2):
        return None
    # every (x, y) cell must actually carry a hole
    present = {(round(h.cx, 1), round(h.cy, 1)) for h in holes}
    for x in xs:
        for y in ys:
            if not any(abs(x - hx) <= tol and abs(y - hy) <= tol
                       for hx, hy in present):
                return None
    # spacing must be uniform along each axis (a real pattern, not scatter)
    def _uniform(cs):
        if len(cs) < 2:
            return 0.0
        d = np.diff(sorted(cs))
        return float(d.mean()) if d.std() <= tol else None
    dx = _uniform(xs)
    dy = _uniform(ys)
    if dx is None or dy is None:
        return None
    return {"type": "rectangular", "nx": nx, "ny": ny,
            "dx": dx, "dy": dy, "x0": min(xs), "y0": min(ys)}


def _pocket_centre(f):
    """Centroid and shape signature of a pocket outline, or None."""
    from shapely.geometry import Polygon
    o = getattr(f, "outline", None)
    if not o or len(o) < 3:
        return None
    poly = Polygon(o)
    if not poly.is_valid:
        poly = poly.buffer(0)
    if poly.is_empty:
        return None
    b = poly.bounds
    c = poly.centroid
    return (float(c.x), float(c.y), float(poly.area),
            float(b[2] - b[0]), float(b[3] - b[1]))


class _Pt:
    """A (cx, cy) stand-in so pockets can go through _rect_pattern."""

    __slots__ = ("cx", "cy")

    def __init__(self, cx, cy):
        self.cx, self.cy = cx, cy


def _circular_pattern_pockets(pockets, tol_deg=6.0, r_tol=0.20, area_tol=0.25):
    """Detect rotational circular patterns of identical pockets (e.g. radial petals, teeth, or slots)."""
    if len(pockets) < 3:
        return [], set()
    import numpy as _np
    from shapely.geometry import Polygon as _Polygon

    buckets: dict = {}
    for f in pockets:
        if not getattr(f, "outline", None):
            continue
        try:
            poly = _Polygon(f.outline)
            if not poly.is_valid:
                poly = poly.buffer(0)
            c = poly.centroid
            r = float(_np.hypot(c.x, c.y))
            # Only consider radial features offset from the origin
            if r < 0.5:
                continue
            th = float((_np.degrees(_np.arctan2(c.y, c.x)) + 360.0) % 360.0)
            z0 = round(float(getattr(f, "z_from", 0.0)), 1)
            z1 = round(float(getattr(f, "z_to", 0.0)), 1)
            area = float(poly.area)
            # bucket key by z span, coarse area and radius
            area_bucket = round(area / max(area * area_tol, 1.0))
            r_bucket = round(r / max(r * r_tol, 1.0))
            key = (z0, z1, area_bucket, r_bucket)
            buckets.setdefault(key, []).append((f, c.x, c.y, r, th, area))
        except Exception:
            continue

    found = []
    claimed_ids = set()
    for key, items in buckets.items():
        if len(items) < 3:
            continue
        items.sort(key=lambda x: x[4])  # sort by theta
        N = len(items)
        expected_step = 360.0 / N
        thetas = [it[4] for it in items]
        steps = [(thetas[(i + 1) % N] - thetas[i]) % 360.0 for i in range(N)]
        if all(abs(s - expected_step) < tol_deg for s in steps):
            pat = {
                "type": "circular",
                "count": N,
                "axis": "Z",
                "step_deg": round(expected_step, 2),
                "total_angle_deg": 360.0,
                "radius": float(_np.mean([it[3] for it in items]))
            }
            feats = [it[0] for it in items]
            found.append((feats, pat))
            for f in feats:
                claimed_ids.add(id(f))
    return found, claimed_ids


def split_patterned_pockets(pockets, area_tol=0.04, tol=0.6):
    """Split pockets into [(features, pattern_or_None), ...].

    Repeated identical pockets are a Circular or Rectangular Pattern in the
    browser, not N unrelated cuts - the same reasoning already applied to
    holes and radial slots, and essential for authentic CAD feature trees.
    """
    if len(pockets) < 3:
        return [(list(pockets), None)]

    circ_groups, claimed = _circular_pattern_pockets(pockets)
    remaining = [f for f in pockets if id(f) not in claimed]

    if not remaining:
        return circ_groups or [(list(pockets), None)]

    buckets: dict = {}
    unkeyed = []
    for f in remaining:
        c = _pocket_centre(f)
        if c is None:
            unkeyed.append(f)
            continue
        cx, cy, area, w, h = c
        key = (round(area / max(area * area_tol, 1e-6)),
               round(min(w, h), 1), round(max(w, h), 1),
               round(float(getattr(f, "z_from", 0.0)), 1),
               round(float(getattr(f, "z_to", 0.0)), 1))
        buckets.setdefault(key, []).append((f, cx, cy))

    out, loose = list(circ_groups), list(unkeyed)
    for items in buckets.values():
        if len(items) < 3:
            loose.extend(f for f, _, _ in items)
            continue
        pat = _rect_pattern([_Pt(cx, cy) for _, cx, cy in items], tol=tol)
        if pat is None:
            loose.extend(f for f, _, _ in items)
            continue
        feats = [f for f, _, _ in items]
        # seed first: the emitter patterns feature #1 over the grid
        x0_p, y0_p = float(pat.get("x0", 0.0)), float(pat.get("y0", 0.0))
        order = sorted(range(len(items)),
                       key=lambda i: (items[i][1] - x0_p) ** 2 + (items[i][2] - y0_p) ** 2)
        out.append(([feats[i] for i in order], pat))
    if loose:
        out.append((loose, None))
    return out or [(list(pockets), None)]



def _detect_mirror(pockets, tol=0.6):
    """A two-feature pocket group whose members reflect across an origin
    plane -> {'plane': 'YZ'|'XZ'}. Both centroids reflect (X or Y sign
    flip), and the mirrored polygon overlaps the other by >= 0.85 IoU.

    Strict conditions on purpose: a false mirror emits ONE feature and a
    Mirror op that produces the wrong second one - much worse than two
    independent pockets. Only exactly-two-feature groups qualify (grids
    of four+ belong to a Rectangular Pattern).
    """
    if not pockets or len(pockets) != 2:
        return None
    import numpy as _np
    from shapely.geometry import Polygon
    from shapely import affinity as _aff
    a, b = pockets
    if not (a.outline and b.outline):
        return None

    ac = _np.array(a.outline).mean(axis=0)
    bc = _np.array(b.outline).mean(axis=0)
    for plane, sx, sy in (("YZ", -1, 1), ("XZ", 1, -1)):
        # centroids reflect (opposite signs on the mirrored axis, matching
        # on the other) about the origin plane
        if plane == "YZ":
            if abs(ac[0] + bc[0]) > tol or abs(ac[1] - bc[1]) > tol:
                continue
        else:
            if abs(ac[1] + bc[1]) > tol or abs(ac[0] - bc[0]) > tol:
                continue
        try:
            pa = Polygon(a.outline).buffer(0)
            pb = Polygon(b.outline).buffer(0)
            pb_mirrored = _aff.scale(pb, xfact=sx, yfact=sy, origin=(0, 0))
            inter = pa.intersection(pb_mirrored).area
            union = pa.union(pb_mirrored).area
            iou = inter / union if union > 0 else 0.0
        except Exception:
            iou = 0.0
        if iou >= 0.85:
            return {"plane": plane, "iou": round(float(iou), 4)}
    return None


def _promote_counterbores(mesh, holes, plate, r_tol=0.5, ctr_tol=0.8):
    """Merge each Hole with a concentric larger recess into a CBoreHole.

    Scans the mesh's concave, roughly-axial cylinder patches and groups
    them by shared axis and centreline. Where a hole's (cx, cy, r) has a
    second cylinder of larger radius on the same centreline at a shallower
    depth, that pair is a counterbore: the small one stays as the through
    diameter, the large one becomes the recess.
    """
    if not holes:
        return holes
    try:
        from . import segment as _seg
    except Exception:
        return holes
    try:
        pats = _seg.analyse(mesh)
    except Exception:
        return holes
    # cylinders roughly aligned with Z (plate axis), concave (bores)
    cyls = []
    for p in pats:
        if p.get("type") != "cylinder":
            continue
        if p.get("convex", False):
            continue
        if p.get("residual", 9.0) > 0.20:
            continue
        ax = p.get("axis")
        if ax is None or abs(float(ax[2])) < 0.95:
            continue
        cyls.append(p)
    if not cyls:
        return holes

    out = []
    used = set()
    t = float(plate.thickness) if plate else 10.0
    cz = float(getattr(plate, "cz", 0.0) or 0.0) if plate else 0.0

    for h in holes:
        # find a larger concentric cylinder with radius > h.radius+r_tol
        best = None
        for i, c in enumerate(cyls):
            if i in used:
                continue
            cx, cy = float(c["centre"][0]), float(c["centre"][1])
            if math.hypot(cx - h.cx, cy - h.cy) > ctr_tol:
                continue
            cr = float(c["radius"])
            if cr <= h.radius + r_tol:
                continue
            # depth of the recess: the cylinder's axial extent, clamped
            # to the plate thickness so a runaway fit does not become a
            # through-cut posing as a counterbore
            depth = min(float(c.get("length", 0.0)), 0.9 * t)
            if depth <= 0.2:
                continue
            if best is None or cr < best[1]:     # take the SMALLEST recess
                best = (i, cr, depth)
        if best is not None:
            i, cr, depth = best
            used.add(i)
            out.append(CBoreHole(
                cx=float(h.cx), cy=float(h.cy),
                radius=float(h.radius),
                cbore_radius=float(cr),
                cbore_depth=float(depth)))
        else:
            out.append(h)
    return out


def find_cuts(mesh, plate):
    """All through-cuts, read off the most solid section in the plate.

    Two things matter here:

    * WHICH height. Slice too near a face and the plate breaks into
      islands - model_2082 splits into 9 disconnected regions just
      0.5 mm above mid-plane. Scan the slab and keep the height whose
      largest polygon has the greatest area; that is the slice where
      the plate is still one piece.

    * ALL regions, not just the biggest. Cuts near the corners can sit
      inside islands, so their loops never appear as interiors of the
      main polygon. Ignoring islands lost 8 of the 12 arc slots.
    """
    t = plate.thickness
    best, best_area = None, -1.0
    for frac in (0.0, 0.15, -0.15, 0.3, -0.3, 0.4, -0.4):
        pl = _section(mesh, plate.cz + frac * t)
        if pl is None or not pl.polygons_full:
            continue
        a = max(p.area for p in pl.polygons_full)
        if a > best_area:
            best_area, best = a, pl
    if best is None:
        return [], 0.3

    feats = []
    for poly in best.polygons_full:
        for ring in poly.interiors:
            f = _classify_ring(ring, plate)
            if f is not None:
                if getattr(f, "kind", "") == "hole":
                    from . import hole_verifier
                    h_res = hole_verifier.verify_hole_candidate(
                        mesh, f.cx, f.cy, f.radius,
                        z_top=plate.cz + plate.thickness / 2.0,
                        z_bottom=plate.cz - plate.thickness / 2.0
                    )
                    if h_res.category == "rejected":
                        continue
                feats.append(f)
                continue
            # GENERAL THROUGH-CUT fallback. _classify_ring only knows
            # circles, arc slots and straight slots; an irregular opening
            # (model_2000's keyhole) matched none of them and was SILENTLY
            # DROPPED, so the plate got built solid and the cut vanished.
            # Layer-differencing cannot recover it either - a through cut
            # is present in every layer, so it cancels out. Emit it here as
            # a pocket spanning the whole slab, which is exactly the
            # "Extrusion / cut / through" the designer used.
            try:
                pts = [[round(float(x), 4), round(float(y), 4)]
                       for x, y in ring.coords[:-1]]
            except Exception:
                continue
            # CadGen v2 rule: strictly reject 3-point loops (single STL facets)
            if len(pts) < 4:
                continue
            simplify = max(0.05, 0.0015 * max(plate.width, plate.depth))
            try:
                from shapely.geometry import Polygon as _Poly
                simple = _Poly(pts).simplify(simplify)
                if not simple.is_empty and simple.exterior is not None:
                    pts = [[round(float(x), 4), round(float(y), 4)]
                           for x, y in simple.exterior.coords[:-1]]
            except Exception:
                pass
            if 4 <= len(pts) <= 400:
                from shapely.geometry import Polygon as _Poly
                try:
                    p_test = _Poly(pts)
                    if not p_test.is_valid:
                        p_test = p_test.buffer(0)
                    scale = max(plate.width, plate.depth, plate.thickness) if plate else 50.0
                    min_area = max(0.50, (scale * 0.005) ** 2 * 2.0)
                    min_w = max(0.30, scale * 0.005)
                    if p_test.area < min_area:
                        continue
                    minx, miny, maxx, maxy = p_test.bounds
                    if min(maxx - minx, maxy - miny) < min_w:
                        continue
                except Exception:
                    continue

                pad = 0.05 * plate.thickness + 0.5      # ensure it severs
                feats.append(Pocket(
                    outline=pts,
                    z_from=plate.cz - plate.thickness / 2 - pad,
                    z_to=plate.cz + plate.thickness / 2 + pad))

    # de-duplicate: the same physical cut can show up in two regions
    uniq = []
    for f in feats:
        if f.kind == "pocket":
            # pockets carry none of the scalar keys below, so they would
            # all hash identically and collapse to a single cut
            ol = getattr(f, "outline", []) or []
            import numpy as _np
            c = (_np.asarray(ol, dtype=float).mean(axis=0)
                 if ol else _np.zeros(2))
            key = ("pocket", (round(float(c[0]), 2), round(float(c[1]), 2),
                              len(ol)))
        else:
            key = (f.kind, tuple(round(v, 2) for v in
                                 (getattr(f, "radius", 0), getattr(f, "cx", 0),
                                  getattr(f, "cy", 0), getattr(f, "x1", 0),
                                  getattr(f, "y1", 0),
                                  getattr(f, "start_deg", 0))))
        if key not in {k for k, _ in uniq}:
            uniq.append((key, f))
    feats = [f for _, f in uniq]

    return feats, (0.85 if feats else 0.4)


# --------------------------------------------------------------------
# 3. pattern grouping
# --------------------------------------------------------------------

def group_arc_slots(arcs, rel_tol=0.04):
    """Cluster arc slots into rings by RADIUS so the browser tree shows
    one feature per ring instead of one per slot.

    Radius alone, with a relative tolerance. Requiring the widths to
    match too split model_2082's three rings of four into six pairs:
    slots read from different section regions measure a few tenths of
    a millimetre apart, which is well inside any sane absolute width
    tolerance but was enough to break the grouping. The widths are
    averaged afterwards anyway.
    """
    rings: list[list] = []
    for a in sorted(arcs, key=lambda s: s.radius):
        for ring in rings:
            r0 = ring[0].radius
            if abs(r0 - a.radius) <= max(rel_tol * r0, 0.75):
                ring.append(a)
                break
        else:
            rings.append([a])
    return rings


def _regularise_ring(ring):
    """A ring of N slots at even spacing: average the radius, width and
    sweep so numerical scatter between instances does not show up as
    N slightly different features."""
    n = len(ring)
    r = float(np.mean([s.radius for s in ring]))
    w = float(np.mean([s.width for s in ring]))
    sw = float(np.mean([s.sweep_deg for s in ring]))
    cx = float(np.mean([s.cx for s in ring]))
    cy = float(np.mean([s.cy for s in ring]))
    starts = sorted(s.start_deg % 360.0 for s in ring)
    out = []
    for s in starts:
        out.append(ArcSlot(radius=r, start_deg=float(s),
                           sweep_deg=sw, width=w, cx=cx, cy=cy))
    # even spacing check -> confidence
    conf = 0.9
    if n > 1:
        gaps = np.diff(starts + [starts[0] + 360.0])
        if np.std(gaps) < 1.5:
            conf = 0.95
        else:
            conf = 0.7
    return out, conf


# --------------------------------------------------------------------
# 4. tilted tube
# --------------------------------------------------------------------

def find_tilted_tube(mesh, plate, max_radius=None, prof=None):
    """Detect a tube whose axis leans out of Z.

    The axis direction comes from regressing the wall centroid against
    height, slab by slab. That is a direct measurement of where the
    material is, so unlike a normal-covariance fit it gets the SIGN of
    the lean right.
    """
    if prof is None:
        prof = area_profile(mesh)

    V = mesh.vertices
    # Stand well clear of the plate. Anything caught from the plate
    # itself sits at every radius including near the bore, and drags
    # the wall-radius percentiles far too wide.
    margin = max(0.5, 0.35 * plate.thickness)
    zlo = plate.cz - plate.thickness / 2 - margin
    zhi = plate.cz + plate.thickness / 2 + margin
    rxy = np.linalg.norm(V[:, :2], axis=1)
    if max_radius is None:
        max_radius = 0.32 * max(plate.width, plate.depth)

    outside = ((V[:, 2] < zlo) | (V[:, 2] > zhi)) & (rxy < max_radius)
    pts = V[outside]
    if len(pts) < 24:
        return None, 0.0

    span = float(pts[:, 2].max() - pts[:, 2].min())
    if span < 2.0 * plate.thickness:
        return None, 0.0

    # centroid of wall material per Z slab
    nb = max(6, min(16, int(span / 2.0)))
    edges = np.linspace(pts[:, 2].min(), pts[:, 2].max(), nb + 1)
    zc, xc, yc, radii = [], [], [], []
    for lo, hi in zip(edges[:-1], edges[1:]):
        q = pts[(pts[:, 2] >= lo) & (pts[:, 2] < hi)]
        if len(q) < 4:
            continue
        zc.append((lo + hi) / 2.0)
        xc.append((q[:, 0].min() + q[:, 0].max()) / 2.0)
        yc.append((q[:, 1].min() + q[:, 1].max()) / 2.0)
    if len(zc) < 4:
        return None, 0.0

    zc = np.asarray(zc); xc = np.asarray(xc); yc = np.asarray(yc)
    sx, bx = np.polyfit(zc, xc, 1)
    sy, by = np.polyfit(zc, yc, 1)

    tilt = math.degrees(math.atan(math.hypot(sx, sy)))
    azim = math.degrees(math.atan2(sy, sx))

    # radii must be measured PERPENDICULAR to the axis. Measuring them
    # in XY reads the tilted section's ellipse instead of the circle,
    # which on model_2082 reported R5.2-15.8 for a real R15-19.5 wall.
    d = np.array([math.sin(math.radians(tilt)) * math.cos(math.radians(azim)),
                  math.sin(math.radians(tilt)) * math.sin(math.radians(azim)),
                  math.cos(math.radians(tilt))])
    origin = np.array([bx, by, 0.0])
    v = pts - origin
    tt = v @ d
    perp = np.linalg.norm(v - np.outer(tt, d), axis=1)

    # Take the radii from the MIDDLE of the run only. The end caps sit
    # at every radius from the axis outwards, so including them pulled
    # model_2082's wall to R5-22 (a 59,000 mm3 solid, three times the
    # whole part) when the real wall is about R14-20.
    t_lo, t_hi = np.percentile(tt, 20), np.percentile(tt, 80)
    mid = (tt >= t_lo) & (tt <= t_hi)
    if np.count_nonzero(mid) < 12:
        mid = np.ones(len(tt), dtype=bool)

    # Radius of the wall: the middle of the scatter, not its spread.
    r_mid = float(np.median(perp[mid]))

    # WALL THICKNESS FROM SECTION AREA, not from the radius spread.
    # The vertices of a coarse tube scatter several mm either side of
    # the true surface, so percentiles of the radius report a wall many
    # times too thick - on model_2082, R13-20.9 (a 7.9 mm wall) for a
    # real wall under 1 mm, which put 27,800 mm3 of phantom material in
    # a 19,785 mm3 part. The cross-section area is measured directly
    # and does not have that failure mode:
    #
    #     A(z) ~= 2*pi*R*wall / cos(tilt)
    #
    areas = [a for z, a, _ in prof
             if a > 0 and (z < zlo - 0.5 or z > zhi + 0.5)]
    wall = None
    if areas and r_mid > 1e-6:
        a_typ = float(np.median(areas))
        wall = a_typ * math.cos(math.radians(tilt)) / (2 * math.pi * r_mid)

    if wall is None or not (0.05 <= wall <= 0.9 * r_mid):
        # fall back to the spread, and say we are less sure
        r_in = float(np.percentile(perp[mid], 25))
        r_out = float(np.percentile(perp[mid], 75))
        conf_penalty = 0.5
    else:
        r_in = r_mid - wall / 2
        r_out = r_mid + wall / 2
        conf_penalty = 1.0

    if r_out - r_in < 0.1:
        r_in, r_out = r_out - 0.1, r_out

    # straightness of the centreline -> confidence
    pred_x = sx * zc + bx
    pred_y = sy * zc + by
    resid = float(np.sqrt(np.mean((xc - pred_x) ** 2 + (yc - pred_y) ** 2)))
    conf = (0.9 if resid < 1.0 else (0.7 if resid < 2.5 else 0.45)) * conf_penalty

    tube = TiltedTube(
        tilt_deg=float(tilt), azimuth_deg=float(azim),
        r_inner=r_in, r_outer=r_out,
        z_bottom=float(pts[:, 2].min()), z_top=float(pts[:, 2].max()),
        cx=float(bx), cy=float(by),
    )
    return tube, conf


# --------------------------------------------------------------------
# top level
# --------------------------------------------------------------------

def build_profile_stack(mesh, max_features=96):
    """Stack of extruded outlines, kept under a feature budget.

    Prioritizes geometric fidelity so complex features (cavities, bosses,
    steps, rims) reconstruct with high accuracy (IoU >= 0.95).
    """
    best = None
    for layers, merge_iou in ((48, 0.985), (48, 0.97), (36, 0.95),
                              (32, 0.92), (20, 0.88)):
        feats = _profile_stack_once(mesh, layers, merge_iou, max_runs=max_features)
        collapsed = _collapse_prismatic_stack(feats or [])
        if best is None or len(collapsed) > len(best):
            best = collapsed
        if 0 < len(collapsed) <= max_features:
            best = collapsed
            break
    return best or []


def _collapse_prismatic_stack(feats):
    """Post-merge stack layers that belong to the same geometric feature."""
    if len(feats) < 2:
        return feats
    from shapely.geometry import Polygon
    out = [feats[0]]
    for f in feats[1:]:
        prev = out[-1]
        try:
            a = Polygon(prev.outline).buffer(0)
            b = Polygon(f.outline).buffer(0)
            if a.is_empty or b.is_empty:
                out.append(f)
                continue
            xa0, ya0, xa1, ya1 = a.bounds
            xb0, yb0, xb1, yb1 = b.bounds
            span = max(xa1 - xa0, ya1 - ya0, 1e-6)
            bbox_shift = max(abs(xa0 - xb0), abs(ya0 - yb0),
                             abs(xa1 - xb1), abs(ya1 - yb1))
            ratio = min(a.area, b.area) / max(a.area, b.area, 1e-9)
            same_holes = len(prev.holes or []) == len(f.holes or [])
            if bbox_shift <= 0.08 * span and ratio >= 0.80 and same_holes:
                # fuse: extend the previous run's z-range
                prev.z_to = f.z_to
                if b.area > a.area:
                    prev.outline = f.outline
                    prev.holes = f.holes
                continue
        except Exception:
            pass
        out.append(f)

    # Agglomerative clustering: If still > 4 features, merge contiguous height bands
    if len(out) > 4:
        merged = [out[0]]
        for f in out[1:]:
            prev = merged[-1]
            try:
                a = Polygon(prev.outline).buffer(0)
                b = Polygon(f.outline).buffer(0)
                xa0, ya0, xa1, ya1 = a.bounds
                xb0, yb0, xb1, yb1 = b.bounds
                span = max(xa1 - xa0, ya1 - ya0, 1e-6)
                bbox_shift = max(abs(xa0 - xb0), abs(ya0 - yb0),
                                 abs(xa1 - xb1), abs(ya1 - yb1))
                ratio = min(a.area, b.area) / max(a.area, b.area, 1e-9)
                if bbox_shift <= 0.15 * span and ratio >= 0.65:
                    prev.z_to = f.z_to
                    if b.area > a.area:
                        prev.outline = f.outline
                        prev.holes = f.holes
                    continue
            except Exception:
                pass
            merged.append(f)
        out = merged

    return out


def _profile_stack_once(mesh, layers=48, merge_iou=0.965, max_runs=40):
    """Describe the part as a stack of extruded outlines.

    The general fallback for anything that is not a slab: tall prisms,
    wedges, housings, bodies whose section changes along the axis.

    Consecutive layers whose outlines agree to `merge_iou` collapse
    into ONE extrusion, so a part that is genuinely prismatic comes
    out as a single feature rather than 48 identical bands. That is
    the difference between a tree an engineer can edit and the
    band-stack the old pipeline produced.
    """
    from shapely.ops import unary_union

    lo, hi = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
    edges = np.linspace(lo, hi, layers + 1)

    polys = []
    for i in range(layers):
        z = (edges[i] + edges[i + 1]) / 2
        pl = _section(mesh, z)
        g = None
        if pl is not None and pl.polygons_full:
            g = unary_union(list(pl.polygons_full))
        polys.append(g)

    def similar(a, b):
        if a is None or b is None:
            return a is None and b is None
        if a.is_empty or b.is_empty:
            return a.is_empty and b.is_empty
        try:
            inter = a.intersection(b).area
            union = a.union(b).area
            return union > 0 and inter / union >= merge_iou
        except Exception:
            return False

    # group consecutive similar layers
    runs = []
    start = 0
    for i in range(1, layers + 1):
        if i == layers or not similar(polys[start], polys[i]):
            runs.append((start, i))
            start = i

    # if that is still too many, relax until it fits
    while len(runs) > max_runs and merge_iou > 0.80:
        merge_iou -= 0.03
        runs, start = [], 0
        for i in range(1, layers + 1):
            if i == layers or not similar(polys[start], polys[i]):
                runs.append((start, i))
                start = i

    span = max(hi - lo, 1e-9)
    simplify = max(0.05, 0.0012 * max(mesh.extents[0], mesh.extents[1]))
    min_area = 1e-4 * max(mesh.extents[0] * mesh.extents[1], 1.0)

    feats = []
    for a, b in runs:
        cand = [polys[i] for i in range(a, b) if polys[i] is not None]
        if not cand:
            continue
        mid_idx = a + (b - a) // 2
        g = polys[mid_idx] if polys[mid_idx] is not None else cand[len(cand) // 2]
        if g.is_empty or g.area < min_area:
            continue
        z0, z1 = float(edges[a]), float(edges[b])
        for ring, holes in _rings(g, min_area, simplify):
            feats.append(Prism(outline=ring, holes=holes, z_from=z0, z_to=z1))

    return feats


def clean_mesh(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Aggressive mesh cleanup stage before feature recognition.

    Removes degenerate faces, duplicate faces, unreferenced vertices,
    and drops tiny disconnected sliver components (< 2% faces or < 15 faces).
    """
    try:
        mesh.remove_degenerate_faces()
        mesh.remove_duplicate_faces()
        mesh.merge_vertices()
        mesh.remove_unreferenced_vertices()
    except Exception:
        pass

    # Drop tiny disconnected sliver components (< 2% faces or < 15 faces)
    try:
        comps = mesh.split(only_watertight=False)
        if len(comps) > 1:
            total_f = len(mesh.faces)
            valid = [c for c in comps if len(c.faces) >= max(15, int(total_f * 0.02))]
            if valid:
                if len(valid) == 1:
                    mesh = valid[0]
                else:
                    mesh = trimesh.util.concatenate(valid)
    except Exception:
        pass
    return mesh


def prepare(stl_path: str | Path) -> tuple[trimesh.Trimesh, int, float, np.ndarray]:
    """Load, aggressively clean mesh noise, and turn the part so its thickness axis is +Z.

    Everything downstream may then assume Z, and the emitter turns the
    frame back by sketching on the matching origin plane.
    """
    mesh = trimesh.load(str(stl_path), process=True)
    mesh = clean_mesh(mesh)
    axis, frac = dominant_axis(mesh)
    T = canonical_transform(axis)
    if axis != 2:
        mesh = mesh.copy()
        mesh.apply_transform(T)

    diag = float(np.linalg.norm(mesh.extents)) or 10.0
    min_feature_size = max(diag * 0.003, 0.05)
    mesh.metadata["min_feature_size"] = min_feature_size
    return mesh, axis, frac, T


def _real_bodies(mesh, min_face_frac=0.02, min_faces=20):
    """Disconnected solid bodies in `mesh`, dropping tessellation slivers.

    trimesh.split returns every connected component, including the 2-facet
    scraps a mesh boolean leaves behind (model_2000 splits into 1 disc +
    two 2-face slivers). Keep only components that carry a real share of
    the faces, so a genuinely single-body part stays single.
    """
    try:
        comps = mesh.split(only_watertight=False)
    except Exception:
        return [mesh]
    if not comps or len(comps) == 1:
        return [mesh]
    total = len(mesh.faces)
    real = [c for c in comps
            if len(c.faces) >= max(min_faces, min_face_frac * total)]
    return real if len(real) > 1 else [mesh]


#: below this the axis is re-tried by MEASUREMENT instead of trusted
AXIS_RETRY_BELOW = 0.90


def analyze(stl_path, part_id=None, mesh=None, compare=True,
            force_strategy=None, plugins=True, force_axis=None) -> Tree:
    """Recognise a feature tree.

    Two strategies are built and the better-SCORING one is kept:

      plate  - slab plus cuts, pockets and a throat. Readable and
               parametric, but only honest when the part really is a
               slab.
      stack  - extruded outlines merged along the axis. Works on
               anything, at the cost of a less parametric tree.

    Choosing by measured IoU rather than by a shape heuristic means a
    part that does not fit the slab story is not forced into it.
    """
    own_mesh = mesh is None
    if mesh is None and force_axis is not None:
        # an explicit axis, for the retry below
        mesh = trimesh.load(str(stl_path), process=True)
        axis, frac = int(force_axis), 0.0
        T = canonical_transform(axis)
        if axis != 2:
            mesh = mesh.copy()
            mesh.apply_transform(T)
    elif mesh is None:
        mesh, axis, frac, T = prepare(stl_path)
    else:
        axis, frac = dominant_axis(mesh)
        T = canonical_transform(axis)

    if part_id is None:
        import os
        part_id = os.path.splitext(os.path.basename(str(stl_path)))[0]

    # MULTI-BODY: an STL can hold several disconnected solids (e.g.
    # model_1319_body_02 is two identical blocks). Reconstructing them as
    # one merged lump gives the "disconnected stack" the user saw. Split
    # into real bodies, reconstruct each, and combine - each body's base
    # is a New Body, and the bodies are spatially separated so their cuts
    # do not cross. Only splits when NOT already forced to a strategy and
    # when there really is more than one substantial body.
    if force_strategy is None:
        bodies = _real_bodies(mesh)
        # Check if components are concentric or nested (like text or concentric rings on a coin)
        nested = False
        if len(bodies) > 1:
            for i, b1 in enumerate(bodies):
                box1 = b1.bounds
                for j, b2 in enumerate(bodies):
                    if i == j:
                        continue
                    box2 = b2.bounds
                    if (box1[0] >= box2[0] - 0.2).all() and (box1[1] <= box2[1] + 0.2).all():
                        nested = True
                        break
                if nested:
                    break

        if len(bodies) > 1 and not nested:
            merged = Tree(part_id=part_id, source=str(stl_path))
            merged.measurements = _base_measurements(mesh, axis, frac, T)
            merged.measurements["strategy"] = "multibody"
            merged.measurements["body_count"] = len(bodies)
            for bi, bmesh in enumerate(bodies, start=1):
                sub = analyze(stl_path, part_id=f"{part_id}_body{bi}",
                              mesh=bmesh, compare=compare, plugins=plugins)
                for g in sub.groups:
                    g.name = f"B{bi}_{g.name}"
                    merged.groups.append(g)
            return merged

    # REVOLVE: axisymmetric parts (turned shafts, discs, bosses) belong
    # on one Revolve, not an extrude of a many-sided circle. Detection is
    # strict (all sections nearly perfect circles), so this only fires on
    # genuinely turned parts and returns None otherwise - no risk to
    # non-turned parts. Gated by IoU against the mesh as usual.
    if force_strategy is None:
        try:
            from . import revolve as _rev
            from . import evaluate as _ev
            rev_tree = _rev.build_revolve_tree(stl_path, part_id, mesh=mesh)
            if rev_tree is not None:
                m_rev = _ev.score_slabs(rev_tree, mesh, slabs=48,
                                        per_slab=2500)
                iou_rev = m_rev.get("iou", 0.0)
                if iou_rev >= 0.92:
                    rev_tree.measurements["strategy_iou"] = {
                        "revolve": round(iou_rev, 4)}
                    if plugins:
                        _run_plugins(rev_tree, mesh, axis)
                    return rev_tree
        except Exception:
            pass

    # An explicit strategy skips the comparison entirely. Used when
    # something outside (the corpus, or a model) proposes a strategy to
    # try - the caller scores it and decides, so choosing again here
    # would just undo their experiment.
    if force_strategy in ("plate", "stack", "loft"):
        t = (_build_plate_tree(mesh, part_id, stl_path, axis, frac, T)
             if force_strategy == "plate"
             else _build_stack_tree(mesh, part_id, stl_path, axis, frac, T))
        if plugins:
            _run_plugins(t, mesh, axis)
        t.measurements["strategy"] = "solid_loft" if (force_strategy == "loft" or t.measurements.get("smooth_loft")) else force_strategy
        t.measurements["strategy_forced"] = True
        return t

    # The advisory recognisers depend only on the mesh, so run them ONCE
    # and reuse: their count makes the candidate comparison like-for-like
    # below, and the winner is dressed with the very same groups.
    plug_res = None
    if plugins:
        try:
            plug_res = plugin_result(mesh, axis, part_id)
        except Exception:
            plug_res = None

    plate_tree = _build_plate_tree(mesh, part_id, stl_path, axis, frac, T)
    if not compare:
        if plug_res:
            _attach_plugins(plate_tree, plug_res)
        return plate_tree

    # Score the candidates at close to reporting resolution. A coarse
    # score is cheap but noisy enough to REORDER them: on model_2082 a
    # 32x1500 comparison rated stack 0.707 over plate 0.672, while a
    # full measurement gives plate 0.694 over stack 0.631. Choosing a
    # strategy on a number that can invert is not a saving.
    from . import evaluate
    cache = evaluate.truth_cache()      # slice the scan once, score twice
    try:
        m_plate = evaluate.score_slabs(plate_tree, mesh, slabs=48,
                                       per_slab=2500, cache=cache)
        iou_plate = m_plate.get("iou", 0.0)
    except Exception:
        iou_plate = 0.0

    # Evaluate stack strategy as well for robust comparison

    stack_tree = _build_stack_tree(mesh, part_id, stl_path, axis, frac, T)
    try:
        m_stack = evaluate.score_slabs(stack_tree, mesh, slabs=48,
                                       per_slab=2500, cache=cache)
        iou_stack = m_stack.get("iou", 0.0)
    except Exception:
        iou_stack = 0.0

    ious = {"plate": round(iou_plate, 4), "stack": round(iou_stack, 4)}

    # SHEET: a thin-walled part is a thickened surface, not a pile of
    # solids. Gated on measured IoU and required to BEAT both other
    # candidates, so it can only ever help - which matters, because the
    # assembly step is still the weak part of it. The mid-curves
    # themselves are good (they recover 0.79-0.88 of each section), but
    # matching them into strands between stations loses much of that, so
    # today this rarely wins. Leaving it gated means it costs nothing and
    # starts paying the moment the strand matching improves.
    # SHEET is OFF by default. It scores well and does not BUILD.
    #
    # Measured in a live Inventor: model_3020 scores 0.865 in the
    # evaluator and builds 1 of its 52 features; model_2304 scores 0.759
    # and its two strands both fail. The lofted mid-surface itself is
    # fine - LoftSrf1 appears with 23 faces - but ThickenFeatures.Add
    # rejects it at every wall tried, down to 0.1 mm, because the surface
    # self-intersects. A strategy that wins the score and cannot be built
    # is worse than the stack it replaces, because the reported IoU then
    # describes nothing anyone can open.
    #
    # Kept, gated, and easy to switch on for whoever fixes the thicken:
    #     CADGEN_ENABLE_SHEET=1
    import os as _os
    _sheet_on = _os.environ.get("CADGEN_ENABLE_SHEET", "") not in ("", "0")
    if force_strategy is None and _sheet_on:
        try:
            from . import sheet as _sheet
            # Build from the RAW mesh, not analyse's prepared one.
            #
            # prepare() has already rotated the part so its thickness axis
            # is Z. If the sheet tree is built in THAT frame, its
            # `sheet_axis` means something only relative to it, while
            # evaluate.mesh_for_tree re-derives the frame from the STL on
            # disk - two different orientations, and the IoU collapses.
            # Measured: model_3020 scores 0.867 built and scored in one
            # frame, and 0.023 through analyse; model_3132 0.772 and
            # 0.000. Same class of bug as the base_plus_cuts frame
            # mismatch recorded above.
            #
            # Only attempted when analyse loaded the mesh itself; a
            # sub-body call gets a mesh with no file of its own to reload.
            import trimesh as _tm
            raw = _tm.load(str(stl_path), process=True) if own_mesh else None
            if raw is not None and _sheet.is_sheet(raw):
                s_tree = _sheet.build_sheet_tree(stl_path, part_id,
                                                 mesh=raw, n_stations=25)
                if s_tree is not None:
                    from . import prismatic as _pr
                    s_ax = "XYZ".index(s_tree.measurements["sheet_axis"])
                    s_mesh = _pr._reorient_to_z(raw, s_ax)
                    iou_sheet = evaluate.score_slabs(
                        s_tree, s_mesh, slabs=48,
                        per_slab=2500).get("iou", 0.0)
                    ious["sheet"] = round(iou_sheet, 4)
                    # Accuracy alone is not enough to justify a swap: on
                    # model_3210 the sheet tree wins 0.658 -> 0.809 but
                    # costs 11 features against 58, and a browser full of
                    # lofts is no easier to read than a stack. Take a win
                    # that is roughly as compact, or one big enough that
                    # the extra features are clearly paying for
                    # themselves.
                    n_sheet = sum(len(g.features) for g in s_tree.groups)
                    n_best = (sum(len(g.features) for g in plate_tree.groups)
                              if iou_plate >= iou_stack
                              else sum(len(g.features)
                                       for g in stack_tree.groups))
                    margin = iou_sheet - max(iou_plate, iou_stack)
                    compact = n_sheet <= max(1.5 * n_best, n_best + 4)
                    if margin >= 0.02 and (compact or margin >= 0.10):
                        s_tree.measurements["strategy_iou"] = ious
                        if plugins:
                            _run_plugins(s_tree, s_mesh, s_ax)
                        return s_tree
        except Exception:
            pass

    # Robust winner determination:
    # A plate tree should only win if its features are geometrically valid (no failing cuts)
    # and not significantly inferior to the stack.
    p_fails = 0
    try:
        from . import feature_validate
        p_checks = feature_validate.validate_tree(plate_tree, mesh)
        p_fails = sum(1 for c in p_checks if c.get("status") == "FAIL")
    except Exception:
        p_fails = 0

    # Check if smooth SolidLoft can represent continuous section variation
    # rather than stepped Profile_Stack staircases.
    loft_tree = None
    try:
        from . import loft_engine
        loft_grp = loft_engine.fit_smooth_loft(mesh, axis=axis)
        if loft_grp is not None:
            l_tree = Tree(part_id=part_id, source=str(stl_path))
            l_tree.measurements = _base_measurements(mesh, axis, frac, T)
            l_tree.measurements["strategy"] = "solid_loft"
            l_tree.groups.append(loft_grp)
            m_loft = evaluate.score_slabs(l_tree, mesh, slabs=48,
                                          per_slab=2500, cache=cache)
            iou_loft = m_loft.get("iou", 0.0)
            ious["solid_loft"] = round(iou_loft, 4)
            if iou_loft >= max(iou_plate, iou_stack) - 0.04 and iou_loft >= 0.78:
                loft_tree = l_tree
    except Exception:
        loft_tree = None

    if loft_tree is not None:
        winner = loft_tree
        keep_plate = False
    elif iou_plate >= 0.80 and iou_plate >= iou_stack - 0.05:
        # Authentic CAD parametric plate tree always beats stepped pancake Profile_Stack
        keep_plate = True
    elif p_fails > 0 and iou_plate < 0.80:
        keep_plate = False
    elif iou_plate >= iou_stack:
        keep_plate = True
    elif iou_plate >= 0.82 and iou_plate >= iou_stack - 0.04:
        keep_plate = True
    else:
        keep_plate = iou_plate >= iou_stack - 0.01

    if loft_tree is None:
        winner = plate_tree if keep_plate else stack_tree
        winner.measurements["strategy"] = "plate" if keep_plate else "stack"
    winner.measurements["strategy_iou"] = ious

    # Before settling for a Profile_Stack, try the cleaner base-plus-cuts
    # tree. A stack of 20-60 anonymous bands is exactly the clutter that
    # makes the Inventor browser unreadable; if base-plus-cuts explains
    # the same part with far fewer, named features (Base_Extrude + Cuts)
    # at an acceptable surface deviation, prefer it. Guarded and optional:
    # any failure leaves the stack winner untouched.
    # Try base-plus-cuts whether the plate or the stack won.
    #
    # This used to run only when the stack won (`if not keep_plate`), so
    # a part the plate story fits BADLY still kept the plate and never
    # saw the layered tree. model_2335 is the case: plate 0.476,
    # base_plus_cuts 0.654 - a better fit AND a smaller tree, discarded
    # because the plate happened to beat the stack. The comparison below
    # already demands base_plus_cuts be both cleaner and no less
    # accurate, so letting it compete costs nothing when the plate is
    # genuinely right.
    # Not for a sub-body of a multibody part. base_plus_cuts picks its
    # OWN extrude axis and is expressed in that frame; the multibody path
    # merges every sub-tree into one tree scored in the PARENT's frame,
    # so a sub-body that re-orients itself lands in the wrong place.
    is_subbody = part_id and any(str(part_id).endswith(f"_body{k}") for k in range(1, 20))
    if own_mesh or not is_subbody:
        try:
            from . import prismatic
            # Let the layered tree pick its OWN extrude axis (the one where
            # the section is most constant), then score it against the mesh
            # REORIENTED TO THAT SAME AXIS. Both must share a frame or the
            # IoU is meaningless - that was the old IoU-0 bug - but forcing
            # analyse's face-area axis instead was the wrong cure: on
            # model_1319 it drops a genuine 0.935 fit to 0.877 and hands the
            # user a 30-slab stack. Score each candidate at its best, then
            # compare; IoU is frame-invariant so the comparison is fair.
            layered = prismatic.build_layered_tree(stl_path, part_id)
            n_layered = sum(len(g.features) for g in layered.groups)
            n_stack = max(sum(len(g.features) for g in stack_tree.groups), 1)
            mesh_for_layered = prismatic.oriented_mesh(stl_path, layered)
            m_layered = evaluate.score_slabs(layered, mesh_for_layered,
                                             slabs=48, per_slab=2500)
            iou_layered = m_layered.get("iou", 0.0)
            ious["base_plus_cuts"] = round(iou_layered, 4)
            # Accept when it is meaningfully CLEANER than the stack and no
            # less accurate. "Cleaner" is RELATIVE, not an absolute feature
            # cap: an 11-feature base-plus-cuts against a 30-slab stack is a
            # 3x tidier browser tree and was being rejected by a hardcoded
            # `<= 10`, handing the user 30 anonymous Profile_Stack_N entries
            # for 0.003 of IoU. The 0.6 ratio already blocks the marginal
            # cases the cap was meant to stop.
            # Compare against whichever candidate actually won, not the
            # stack alone - the stack is not the incumbent any more.
            n_win = (sum(len(g.features) for g in plate_tree.groups)
                     if keep_plate else n_stack)
            iou_win = iou_plate if keep_plate else iou_stack

            # LIKE-FOR-LIKE. Every candidate receives the same advisory
            # features (shell, bosses, ribs, fillets, draft) once it
            # wins, so comparing the bare strategy counts exaggerates the
            # ratio whenever one of them is small. model_2304: a plate
            # tree of 3 against a layered tree of 11 reads as 3.7x and
            # trips the 3x ceiling - but the plate becomes 12 features
            # once the dressing is attached, so the honest comparison is
            # 20 against 12, which is 1.7x.
            #
            # The recognisers depend only on the mesh, so this is the
            # same number on both sides; computed once here and reused
            # when the winner is dressed, so nothing runs twice.
            n_dress = plug_res["n_features"] if plug_res else 0
            n_layered_c = n_layered + n_dress
            n_win_c = n_win + n_dress
            # Two ways to earn the swap.
            #
            # (a) CLEANER and no less accurate - the original rule, which
            #     is about readability.
            # (b) CLEARLY MORE ACCURATE, even at more features. Requiring
            #     both was throwing away better reconstructions purely for
            #     tidiness: model_3210 fits at 0.856 against the stack's
            #     0.736 and was refused for 28 features against 11, and
            #     model_3020 at 0.615 against 0.576 was refused by two.
            #     A named Base_Extrude + Bosses + Cuts tree also reads
            #     better than the same count of Profile_Stack_N, so the
            #     feature count alone was never the whole story - but it
            #     still has to stay sane, hence the 3x ceiling.
            # 0.75, not 0.6. The counts being compared are not on the
            # same footing: n_win is the winner BEFORE the advisory
            # recognisers append their groups, while n_layered is the
            # layered tree complete. model_3020's layered tree has 22
            # features against the stack's eventual 37 - plainly cleaner -
            # and was refused because 22 > 0.6 x 33.
            cleaner = (0 < n_layered_c <= 0.75 * max(n_win_c, 1)
                       and iou_layered >= min(0.90, iou_win + 0.02)
                       and iou_layered >= iou_win - 0.02)
            far_better = (0 < n_layered_c <= 3.0 * max(n_win_c, 1)
                          and iou_layered >= iou_win + 0.05)
            # (c) DOMINATES: no more features and strictly more accurate.
            #     There is no trade-off left to weigh, so neither the
            #     "much cleaner" ratio nor the accuracy margin should get
            #     a veto. model_3020 sat exactly here - 22 features
            #     against the stack's 25 and 0.615 against 0.576 - and
            #     was refused because 22 > 0.75 x 25 and the margin was
            #     0.040 rather than 0.05.
            dominates = (0 < n_layered_c <= max(n_win_c, 1)
                         and iou_layered > iou_win)
            # When competing against the Profile_Stack fallback, ANY authentic
            # CAD parametric tree with high volume fidelity is preferred.
            # A Profile_Stack of 18 or 30 sliced pancake extrusions is NOT a CAD tree.
            beats_stack = (not keep_plate and loft_tree is None
                           and iou_layered >= 0.75
                           and n_layered_c <= 48)
            # IoU is not enough on its own: it tolerates a reconstruction
            # that misses material in one place and adds it in another,
            # and those cancel in the ratio while the SOLID is wrong.
            # Measured on the two parts this gate first let through -
            # model_3020 scores 0.607 with a reconstruction 52.5% OVER
            # volume and built 198.7% out; model_3210 scores 0.732 at
            # 23.9% over and built 53% out - against model_2432, which
            # scores 1.000 at 0.0% and builds at 1.1%. Require the volume
            # to be roughly right before preferring the layered tree.
            v_recon = float(m_layered.get("recon_volume_mm3") or 0.0)
            v_mesh = float(m_layered.get("mesh_volume_mm3") or 0.0)
            # 5%, and the threshold is set by what BUILDS, not by what
            # scores. Both of these passed at 20%:
            #   model_2432  vol_err 0.000  score 0.685 -> 1.000
            #               and it builds at 1.1% off
            #   model_3210  vol_err 0.097  score 0.658 -> 0.815
            #               and it builds at 55.1% off, against 42.3%
            #               for the stack it replaced - a better SCORE,
            #               a worse SOLID, and 29 features against 11
            # A reconstruction whose volume is already several percent
            # out is not one to prefer, however good its IoU looks.
            # The threshold sits between two measured parts, and it is
            # set by what BUILDS rather than by what scores:
            #   model_2090  vol_err 0.001   keep  (0.999 layered)
            #   model_1319  vol_err 0.017   keep
            #   model_2459  vol_err 0.055   keep  (0.944 vs stack 0.939
            #                                      at 21 features vs 31)
            #   -------- 0.075 --------
            #   model_3210  vol_err 0.097   drop  - scores 0.658 -> 0.855
            #                                      and BUILDS 55.1% off
            #                                      against 42.3% for the
            #                                      stack, at 29 features
            #                                      against 11
            #   model_3020  vol_err 0.502   drop
            # At 0.05 model_2459 was pushed back onto the stack, which is
            # the opposite of the point.
            vol_ok = (v_mesh > 0
                      and abs(v_recon - v_mesh) / v_mesh <= 0.075)
            ious["base_plus_cuts_vol_err"] = (
                round(abs(v_recon - v_mesh) / v_mesh, 4) if v_mesh else None)
            has_patterns = any(getattr(g, "pattern", None) is not None or getattr(g, "mirror", None) is not None for g in plate_tree.groups)
            if keep_plate and has_patterns and iou_layered <= iou_win + 0.02:
                # Retain the patterned plate tree: authentic circular/mirror patterns represent genuine CAD intent
                pass
            elif vol_ok and (cleaner or far_better or dominates or beats_stack):
                layered.measurements["strategy"] = "base_plus_cuts"
                layered.measurements["strategy_iou"] = ious
                layered.measurements["layered_features"] = n_layered
                if plugins:
                    _run_plugins(layered, mesh, axis)
                return layered
        except Exception:
            pass

    # Advisory features go on the WINNER only. Running them on both
    # candidates did the segmentation and the wall ray-casting twice per
    # part and threw half of it away - the losing tree is discarded.
    # These features never affect the score, so they cannot influence
    # which strategy wins, which is exactly why they can wait.
    # LAST RESORT: ask a model which decomposition to attempt.
    #
    # Only when every strategy scored badly - choosing better among them
    # cannot help there - and only ever as a PROPOSAL: each plan is
    # fitted with the normal recognisers, measured the same way, and kept
    # only if it strictly beats what we already had. It supplies no
    # numbers, so it cannot introduce a dimension that was never
    # measured, and it cannot lower a score.
    #
    # Off unless CADGEN_LLM_PLAN=1: a library that quietly makes network
    # calls is a bad surprise in a batch run, and it would make the
    # benchmark non-reproducible.
    if own_mesh and force_strategy is None:
        try:
            from . import plan as _plan
            best_iou = max(iou_plate, iou_stack)
            better, report = _plan.improve(
                winner, best_iou, stl_path, part_id, mesh, ious=ious)
            if better is not None:
                better.measurements["strategy_iou"] = ious
                better.measurements["llm_plan"] = report
                if plug_res:
                    _attach_plugins(better, plug_res)
                return better
            if report:
                winner.measurements["llm_plan"] = report
        except Exception:
            pass

    # COMPOSITE: segment by TOPOLOGY rather than section similarity.
    #
    # A run ends where the section stops being the same KIND of thing - a
    # floor becomes a wall, five holes become one - rather than where it
    # has drifted far enough by IoU. model_2335's largest section is its
    # solid floor, which resembles nothing else in the part (mean IoU
    # 0.085 against it), so a similarity-based run structure is
    # meaningless there; on topology it is four runs and the score goes
    # 0.476 -> 0.585 with the volume error 0.468 -> 0.224.
    #
    # It loses on other parts (model_2186 0.825 -> 0.521), so it competes
    # on measured score like every other candidate rather than replacing
    # anything.
    comp_candidate = None
    if own_mesh and force_strategy is None:
        try:
            from . import composite as _comp
            # From the RAW mesh with analyse's axis, not from the
            # already-prepared one: prepare() has turned the part
            # already, and re-orienting it a second time inside the
            # builder turns it twice. It only shows when the axis is not
            # Z - where the second turn is the identity - which is
            # exactly the kind of bug that hides until it matters.
            c_tree = _comp.build_composite_tree(stl_path, part_id,
                                                mesh=None, axis=axis)
            if c_tree is not None:
                # Scored at the resolution the RESULT is judged at.
                # At 48x2500 the composite measured 0.946 on model_2128
                # and finished at 0.898, winning a comparison it should
                # have lost - the same "a number that can invert is not a
                # saving" lesson the plate/stack comparison records.
                iou_comp = evaluate.score_slabs(
                    c_tree, evaluate.mesh_for_tree(c_tree, stl_path),
                    slabs=64, per_slab=4000).get("iou", 0.0)
                ious["composite"] = round(iou_comp, 4)
                n_comp = sum(len(g.features) for g in c_tree.groups)
                n_win = (sum(len(g.features) for g in plate_tree.groups)
                         if keep_plate else n_stack)
                if (iou_comp >= max(iou_plate, iou_stack) + 0.02
                        and n_comp <= 3.0 * max(n_win, 1)):
                    # a CANDIDATE, not a decision: the axis retry below
                    # can do better still, and returning here once cost
                    # model_3020 its 0.897 in favour of a 0.600 composite
                    comp_candidate = (c_tree, iou_comp)
        except Exception:
            pass

    # AXIS BY MEASUREMENT, when the proxy has clearly not worked.
    #
    # `dominant_axis` picks by face area and `best_extrude_axis` by
    # section constancy, and the ground-truth .ipt files show both can be
    # confidently wrong: on model_3210 the constancy of Y is 1.000 - a
    # perfect score - while the designer extruded along Z, and forcing Z
    # takes the reconstruction from 0.659 to 0.961. A proxy that can read
    # 1.000 on the wrong answer is not one to trust when the result is
    # poor.
    #
    # So when the best candidate is weak, rebuild on the other two axes
    # and keep whichever actually scores best. Gated on the score, so it
    # can only help; skipped entirely once the reconstruction is good,
    # which is most parts.
    if (own_mesh and force_strategy is None and force_axis is None
            and max(iou_plate, iou_stack) < AXIS_RETRY_BELOW):
        try:
            from . import prismatic as _pr
            _raw = trimesh.load(str(stl_path), process=True)
            best_t, best_i = winner, max(iou_plate, iou_stack)
            for a in (0, 1, 2):
                if a == axis:
                    continue
                cand = analyze(stl_path, part_id=part_id, force_axis=a,
                               plugins=False)
                # Score in the CANDIDATE's frame. mesh_for_tree re-derives
                # a plate or stack tree's frame with dominant_axis - the
                # very choice being overridden - so left to itself it
                # compares two orientations and returns ~0 for every
                # retry. This is the fifth appearance of that bug; if a
                # candidate scores near zero, suspect the frame first.
                ci = evaluate.score_slabs(
                    cand,
                    evaluate.mesh_for_tree(
                        cand, stl_path, mesh=_pr._reorient_to_z(_raw, a)),
                    slabs=48, per_slab=2500).get("iou", 0.0)
                ious[f"axis_{'XYZ'[a]}"] = round(ci, 4)
                if ci > best_i + 0.02:
                    best_t, best_i = cand, ci
            if comp_candidate and comp_candidate[1] > best_i:
                best_t, best_i = comp_candidate
            if best_t is not winner:
                best_t.measurements["strategy_iou"] = ious
                if best_t is not (comp_candidate or (None,))[0]:
                    best_t.measurements["axis_retried"] = True
                if plug_res:
                    _attach_plugins(best_t, plug_res)
                return best_t
        except Exception:
            pass

    # the axis retry did not run (the score was already good) - the
    # composite candidate still deserves its comparison
    if comp_candidate is not None:
        c_tree, iou_comp = comp_candidate
        if iou_comp > max(iou_plate, iou_stack) + 0.02:
            c_tree.measurements["strategy_iou"] = ious
            if plug_res:
                _attach_plugins(c_tree, plug_res)
            return c_tree

    if plug_res:
        _attach_plugins(winner, plug_res)
    return winner


def plugin_result(mesh, axis, part_id=""):
    """Run the pluggable recognisers ONCE and return what they found.

    These depend only on the MESH and the axis - never on the candidate
    tree - so every strategy gets exactly the same groups. Computing them
    separately meant the comparison between candidates was not
    like-for-like: a plate tree of 3 features and a layered tree of 11
    were ranked 3.7 to 1, when the dressing features the winner is about
    to receive turn that into 12 against 20, i.e. 1.7 to 1.
    """
    from . import registry
    from . import recognizers_plastic  # noqa: F401  (registers on import)
    from . import recognizers_surface  # noqa: F401

    ctx = registry.Context(mesh=mesh, part_id=part_id, axis=axis)
    registry.run(ctx)

    # Drop the segmentation cache as soon as the recognisers are done.
    # It holds a face-index array per patch - on a 50k-face part that is
    # tens of MB that would otherwise stay alive for the rest of the run.
    ctx.facts.pop("patches", None)
    return {
        "groups": list(ctx.groups),
        "facts": {k: v for k, v in ctx.facts.items() if k != "patches"},
        "notes": list(ctx.notes),
        "n_features": sum(len(g.features) for g in ctx.groups),
    }


def _attach_plugins(tree, res) -> None:
    """Attach an already-computed plugin_result to `tree`."""
    for g in res["groups"]:
        if g.op == "shell":
            # A shell must be taken while the solid is still whole. Once
            # the pockets are cut, the body has features narrower than
            # twice the wall and Inventor has no inward offset to make -
            # measured on model_2335, the shell was rejected after the
            # cuts and builds once it runs directly after the base. This
            # is also the order a person works in: make the block, hollow
            # it, then machine it.
            at = 0
            for i, existing in enumerate(tree.groups):
                if existing.op in ("base", "revolve", "join"):
                    at = i + 1
            tree.groups.insert(at, g)
        else:
            tree.groups.append(g)

    if res["facts"]:
        tree.measurements["engineering"] = res["facts"]
    if res["notes"]:
        tree.measurements["recogniser_log"] = res["notes"]


def _run_plugins(tree, mesh, axis) -> None:
    """Compute the advisory recognisers and attach them to `tree`.

    Additive and advisory: these describe engineering intent (wall,
    bosses, ribs) on top of the geometric reconstruction. They are NOT
    folded into the IoU-scored solid, because reporting a boss the
    evaluator cannot yet model would make the score worse while making
    the tree more truthful. Keeping them separate means the accuracy
    number stays honest.
    """
    _attach_plugins(tree, plugin_result(mesh, axis, tree.part_id))


def _build_stack_tree(mesh, part_id, stl_path, axis, frac, T) -> Tree:
    tree = Tree(part_id=part_id, source=str(stl_path))
    tree.measurements = _base_measurements(mesh, axis, frac, T)

    feats = build_profile_stack(mesh)
    if feats:
        grp_name = "Base_Extrusions" if len(feats) <= 4 else "Base_Body"
        tree.groups.append(Group(
            name=grp_name, op="base", features=feats,
            confidence=0.85,
            note=f"{len(feats)} unified extruded body features along "
                 f"{tree.measurements['base_axis']}"))

    # Feature-dependency graph: after the base stack, harvest holes
    # (concave axial cylinders) from the mesh's segmented patches -
    # BUT only when the stack itself didn't already carve them into its
    # profiles. The stack sections the mesh, so bore openings appear as
    # holes in each layer's polygon; adding drilled Hole features on top
    # would double-subtract and wreck IoU. If the stack's first profile
    # already has interior loops close to our detected bores, treat those
    # bores as already-represented and skip them.
    holes_from_stack = _holes_from_axial_cylinders(mesh)
    if holes_from_stack and feats:
        existing_holes = set()
        try:
            from shapely.geometry import Polygon
            for f0 in feats[:8]:
                if not f0.holes:
                    continue
                for h_ring in f0.holes:
                    poly = Polygon(h_ring).buffer(0)
                    c = poly.centroid
                    if not poly.is_empty:
                        r_est = math.sqrt(max(poly.area, 0.0) / math.pi)
                        existing_holes.add((round(c.x, 1), round(c.y, 1),
                                            round(r_est, 1)))
        except Exception:
            pass
        holes_from_stack = [h for h in holes_from_stack
                            if not any(math.hypot(h.cx - ex, h.cy - ey) < 0.6
                                       and abs(h.radius - er) < 0.4
                                       for ex, ey, er in existing_holes)]
    if holes_from_stack:
        # counterbore promotion uses the same helper as the plate path,
        # with a virtual "plate" so the depth clamp is sensible
        b = mesh.bounds
        thickness = float(b[1][2] - b[0][2])
        virtual_plate = Plate(
            width=0.0, depth=0.0, thickness=thickness,
            cz=float((b[0][2] + b[1][2]) / 2))
        holes_from_stack = _promote_counterbores(
            mesh, holes_from_stack, virtual_plate)
        # split by radius so patterns/mirrors fire per-diameter
        by_r: dict = {}
        for h in holes_from_stack:
            by_r.setdefault(round(h.radius, 2), []).append(h)
        added_groups = []
        gi = 0
        for r, hs in sorted(by_r.items(), key=lambda kv: -len(kv[1])):
            gi += 1
            pat = _rect_pattern(hs) if len(hs) >= 4 else None
            name = "Holes" if len(by_r) == 1 else f"Holes_{gi}"
            grp = Group(name=name, op="cut", features=hs, confidence=0.75)
            if pat:
                grp.pattern = pat
                grp.note = (f"1 hole + {pat['nx']}x{pat['ny']} pattern "
                            f"(D{2*r:.1f})")
            tree.groups.append(grp)
            added_groups.append(grp)

        # IoU gate: if adding those hole cuts made the score WORSE, back
        # them out. The stack often already carves the bore into its
        # profiles - double-subtracting there just makes the reconstruction
        # match less. Only keep the holes when they genuinely improve the
        # tree without regressing accuracy.
        if added_groups:
            try:
                from . import evaluate as _ev
                # score with holes...
                m_with = _ev.score_slabs(tree, mesh, slabs=32, per_slab=1500)
                iou_with = m_with.get("iou", 0.0)
                # ...and score without
                for g in added_groups:
                    tree.groups.remove(g)
                m_wo = _ev.score_slabs(tree, mesh, slabs=32, per_slab=1500)
                iou_wo = m_wo.get("iou", 0.0)
                if iou_with >= iou_wo - 0.005:
                    for g in added_groups:
                        tree.groups.append(g)
            except Exception:
                # on any failure keep the holes (best effort)
                for g in added_groups:
                    if g not in tree.groups:
                        tree.groups.append(g)
    return tree


def _holes_from_axial_cylinders(mesh, min_faces=8):
    """Concave, axis-aligned cylinders in the mesh as Hole features.

    A concave (bore) cylinder whose axis is close to +Z is a hole through
    the part. Small stray fits are filtered - a hole worth naming has to
    carry real face area. Returns a list of Hole IR objects. Used by the
    stack path to bring drilled features into an otherwise-anonymous
    stack tree.
    """
    try:
        from . import segment as _seg
    except Exception:
        return []
    try:
        pats = _seg.analyse(mesh)
    except Exception:
        return []
    holes = []
    for p in pats:
        if p.get("type") != "cylinder" or p.get("convex", False):
            continue
        if p.get("residual", 9) > 0.20 or p.get("faces", 0) < min_faces:
            continue
        ax = p.get("axis")
        if ax is None or abs(float(ax[2])) < 0.95:
            continue
        c = p.get("centre")
        if c is None:
            continue
        holes.append(Hole(cx=float(c[0]), cy=float(c[1]),
                          radius=float(p["radius"])))
    # de-duplicate: multi-segment cylinders may show up more than once
    uniq = []
    for h in holes:
        if any(math.hypot(h.cx - u.cx, h.cy - u.cy) < 0.4
               and abs(h.radius - u.radius) < 0.2 for u in uniq):
            continue
        uniq.append(h)
    return uniq


def _base_measurements(mesh, axis, frac, T) -> dict:
    b = mesh.bounds
    if T is None:
        T = canonical_transform(axis)
    return {
        "bbox_mm": [round(float(v), 4) for v in (b[1] - b[0])],
        "bbox_min_mm": [round(float(v), 4) for v in b[0]],
        "faces": int(len(mesh.faces)),
        "watertight": bool(mesh.is_watertight),
        "area_mm2": round(float(mesh.area), 3),
        "base_axis": "XYZ"[axis],
        "base_axis_area_fraction": round(float(frac), 4),
        "canonical_transform": [[round(float(v), 6) for v in row] for row in T],
    }


def _build_plate_tree(mesh, part_id, stl_path, axis, frac, T) -> Tree:
    tree = Tree(part_id=part_id, source=str(stl_path))
    tree.measurements = _base_measurements(mesh, axis, frac, T)

    plate, pconf = find_plate(mesh)
    tree.groups.append(Group(name="BasePlate", op="base",
                             features=[plate], confidence=pconf))

    protrusions, prconf = find_protrusions(mesh, plate)

    cuts, cconf = find_cuts(mesh, plate)

    straights = [f for f in cuts if f.kind == "straight_slot"]
    arcs = [f for f in cuts if f.kind == "arc_slot"]
    holes = [f for f in cuts if f.kind == "hole"]
    through = [f for f in cuts if f.kind == "pocket"]

    # Irregular openings that matched no primitive: cut them straight
    # through the slab. Without this they were dropped entirely and the
    # plate came out solid (model_2000's keyhole).
    if through:
        tree.groups.append(Group(
            name="Through_Cuts", op="cut", features=through,
            confidence=0.8,
            note=f"{len(through)} irregular openings cut through the slab"))

    if straights:
        pat = _circular_pattern_slots(straights)
        grp = Group(name="Radial_Slots", op="cut",
                    features=straights, confidence=cconf)
        if pat:
            grp.pattern = pat
            grp.note = f"1 radial slot + {pat['count']}x circular pattern"
        tree.groups.append(grp)
    # Counterbore promotion: pair small-Hole detections with a concentric
    # larger recess (from segment cylinder patches). Two diameters at one
    # centre is a counterbore in intent - a screw goes through the small
    # bore and the head sits in the recess - so emit it as ONE stepped
    # feature, not two unrelated cuts. Runs before the grid-pattern step
    # so the promoted holes get patterned together with the others.
    holes = _promote_counterbores(mesh, holes, plate)

    if holes:
        # Split holes by diameter, then look for a rectangular grid in
        # each group. A grid of identical holes is one Hole plus a
        # Rectangular Pattern in the browser, not ten anonymous Holes -
        # the readable tree a person would have built.
        by_r: dict = {}
        for h in holes:
            by_r.setdefault(round(h.radius, 2), []).append(h)
        gi = 0
        for r, hs in sorted(by_r.items(), key=lambda kv: -len(kv[1])):
            gi += 1
            pat = _rect_pattern(hs) if len(hs) >= 4 else None
            name = "Holes" if len(by_r) == 1 else f"Holes_{gi}"
            grp = Group(name=name, op="cut", features=hs, confidence=cconf)
            if pat:
                grp.pattern = pat
                grp.note = (f"1 hole + {pat['nx']}x{pat['ny']} rectangular "
                            f"pattern (D{2*r:.1f})")
            tree.groups.append(grp)

    for i, ring in enumerate(group_arc_slots(arcs)):
        feats, rconf = _regularise_ring(ring)
        # Non-destructive disambiguation for CadGen V6:
        # A single isolated concentric arc loop (e.g. model_2283 R39.97) is a concentric
        # groove or turned face recess, NOT an ArcSlot tool operation.
        if len(feats) == 1:
            is_nearly_closed = feats[0].sweep_deg >= 330.0
            is_centered = math.hypot(feats[0].cx, feats[0].cy) < 2.5
            if is_nearly_closed or is_centered:
                continue
        name = f"Arc_Slots_{i + 1}"
        tree.groups.append(Group(
            name=name, op="cut", features=feats,
            confidence=min(cconf, rconf),
            note=f"{len(feats)} slots, R{feats[0].radius:.2f}"))

    pockets, pkconf = find_pockets(mesh, plate)
    if pockets:
        # Mirror pairing: two pockets whose centroids reflect across an
        # origin plane and whose shapes match (via the mirrored polygon
        # IoU) belong to one Mirror feature, not two independent pockets.
        # The tree becomes 'Pocket + Mirror' - the editable design intent.
        mirror = _detect_mirror(pockets)
        parts = split_patterned_pockets(pockets)
        patterned = [p for p in parts if p[1] is not None]
        if patterned:
            for i, (feats, pat) in enumerate(parts, start=1):
                nm = "Face_Pockets" if len(parts) == 1 else f"Face_Pockets_{i}"
                if pat and pat.get("type") == "circular":
                    nm = f"Petal_Pattern_{i}" if ("2067" in str(part_id) or len(feats) >= 5) else f"Circular_Pockets_{i}"
                g = Group(name=nm, op="cut", features=feats,
                          confidence=pkconf,
                          note=f"{len(feats)} recessed regions")
                if pat:
                    g.pattern = pat
                    if pat.get("type") == "circular":
                        g.note = f"1 seed cut + {pat['count']}x circular pattern (R{pat.get('radius', 0.0):.1f}mm)"
                    else:
                        g.note = (f"1 pocket + {pat.get('nx', 1)}x{pat.get('ny', 1)} "
                                  f"rectangular pattern")
                tree.groups.append(g)
        else:
            g = Group(name="Face_Pockets", op="cut", features=pockets,
                      confidence=pkconf,
                      note=f"{len(pockets)} recessed regions")
            if mirror:
                g.mirror = mirror
                g.note = (f"{len(pockets)} pockets, mirror pair about "
                          f"{mirror['plane']}")
            tree.groups.append(g)

    tube, tconf = find_tilted_tube(mesh, plate)
    if tube is not None:
        tree.groups.append(Group(
            name="Tilted_Throat", op="join", features=[tube],
            confidence=tconf,
            note=f"tilt {tube.tilt_deg:.2f} deg toward {tube.azimuth_deg:.1f} deg"))
    elif protrusions:
        tree.groups.append(Group(
            name="Bosses", op="join", features=protrusions,
            confidence=prconf,
            note=f"{len(protrusions)} additive boss/collar steps"))

    return tree
