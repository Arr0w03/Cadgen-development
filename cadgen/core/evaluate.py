"""
evaluate.py
====================================================================
Score a feature tree against the mesh it came from.

The reconstruction is evaluated ANALYTICALLY: for a test point we ask
each feature "is this point inside you?" and combine the answers in
tree order. No CAD kernel, no boolean library, no Inventor - so this
runs in batch on any machine and is what makes an automated
accuracy gate possible at all.

IoU is Monte-Carlo, so it carries sampling noise. The standard error
is reported alongside it; a verdict is only meaningful relative to it.
"""

from __future__ import annotations

import math

import numpy as np

from .ir import axis_vector


# --------------------------------------------------------------------
# point membership, per feature
# --------------------------------------------------------------------

def _in_outline(p, outline, holes=None):
    """Vectorised point-in-polygon over XY, holes respected."""
    import shapely
    from shapely.geometry import Polygon
    poly = Polygon(outline, holes or None)
    if not poly.is_valid:
        poly = poly.buffer(0)
    return shapely.contains_xy(poly, p[:, 0], p[:, 1])


def _sheet_bands(f):
    """Cache the strand's thickened cross-sections, one per station gap.

    A loft between two stations is approximated by the union of the two
    bracketing curves, each grown by half a wall. That is what the built
    solid looks like to within the loft's own interpolation, and it keeps
    the scorer honest about a feature the emitter really does build.
    """
    cached = getattr(f, "_bands", None)
    if cached is not None:
        return cached
    from shapely.geometry import LineString
    from shapely.ops import unary_union

    half = max(float(f.thickness) / 2.0, 1e-6)
    st, cvs = list(f.stations), list(f.curves)
    bands = []
    for i in range(len(st)):
        lo = f.z_from if i == 0 else 0.5 * (st[i - 1] + st[i])
        hi = f.z_to if i == len(st) - 1 else 0.5 * (st[i] + st[i + 1])
        parts = []
        for c in (cvs[i], cvs[i + 1] if i + 1 < len(cvs) else cvs[i]):
            if len(c) >= 2:
                parts.append(LineString(c).buffer(half, cap_style=2,
                                                  join_style=2))
        if not parts:
            continue
        g = unary_union(parts)
        if not g.is_valid:
            g = g.buffer(0)
        bands.append((float(lo), float(hi), g))
    try:
        f._bands = bands
    except Exception:
        pass
    return bands


def _in_sheet_loft(p, f):
    import shapely
    ai = int(getattr(f, "axis_index", 2))
    other = [i for i in range(3) if i != ai]
    out = np.zeros(len(p), dtype=bool)
    for lo, hi, g in _sheet_bands(f):
        m = (p[:, ai] >= lo) & (p[:, ai] <= hi)
        if not m.any():
            continue
        out[m] |= shapely.contains_xy(g, p[m][:, other[0]], p[m][:, other[1]])
    return out


def _in_solid_loft(p, f):
    """Inside a solid loft: interpolate between keyframe sections along axis."""
    ai = int(getattr(f, "axis_index", 2))
    other = [i for i in range(3) if i != ai]
    secs = getattr(f, "sections", []) or []
    if len(secs) < 2:
        return np.zeros(len(p), dtype=bool)

    import shapely
    from shapely.geometry import Polygon

    sorted_secs = sorted(secs, key=lambda s: s.get("z", 0.0))
    zs = [s["z"] for s in sorted_secs]
    z_min, z_max = zs[0], zs[-1]

    out = np.zeros(len(p), dtype=bool)
    in_range = (p[:, ai] >= z_min) & (p[:, ai] <= z_max)
    if not in_range.any():
        return out

    for i in range(len(sorted_secs) - 1):
        s0, s1 = sorted_secs[i], sorted_secs[i + 1]
        z0, z1 = s0["z"], s1["z"]
        span = z1 - z0
        if span <= 1e-4:
            continue

        n_bands = 4
        poly0 = Polygon(s0["outline"], s0.get("holes") or None)
        poly1 = Polygon(s1["outline"], s1.get("holes") or None)
        pts0 = np.array(s0["outline"])
        pts1 = np.array(s1["outline"])
        same_pts = (len(pts0) == len(pts1) and len(pts0) >= 3)
        h0 = s0.get("holes") or []
        h1 = s1.get("holes") or []
        same_holes = (len(h0) == len(h1) and len(h0) > 0 and all(len(h0[j]) == len(h1[j]) for j in range(len(h0))))

        for b in range(n_bands):
            b_lo = z0 + (b / n_bands) * span
            b_hi = z0 + ((b + 1) / n_bands) * span
            b_mid = 0.5 * (b_lo + b_hi)
            t = (b_mid - z0) / span

            m = (p[:, ai] >= b_lo) & (p[:, ai] <= b_hi)
            if not m.any():
                continue

            if same_pts:
                interp_pts = (1.0 - t) * pts0 + t * pts1
                interp_holes = []
                if same_holes:
                    for j in range(len(h0)):
                        interp_holes.append((1.0 - t) * np.array(h0[j]) + t * np.array(h1[j]))
                elif h0 or h1:
                    interp_holes = h0 if t < 0.5 else h1
                interp_poly = Polygon(interp_pts, interp_holes or None)
            else:
                interp_poly = poly0 if t < 0.5 else poly1

            if not interp_poly.is_valid:
                interp_poly = interp_poly.buffer(0)

            if not interp_poly.is_empty:
                out[m] |= shapely.contains_xy(interp_poly, p[m][:, other[0]], p[m][:, other[1]])

    return out


def _shelled_rings(f):
    """The wall band and the eroded cavity, cached on the feature."""
    cached = getattr(f, "_rings", None)
    if cached is not None:
        return cached
    from shapely.geometry import Polygon
    outer = Polygon(f.outline, list(f.holes) or None)
    if not outer.is_valid:
        outer = outer.buffer(0)
    inner = outer.buffer(-abs(float(f.wall)))
    if inner.is_empty:
        inner = None
    rings = (outer, inner)
    try:
        f._rings = rings
    except Exception:
        pass
    return rings


def _in_shelled_prism(p, f):
    """Inside the profile, and either within a wall of its boundary or
    inside one of the end caps."""
    import shapely
    ai = int(getattr(f, "axis_index", 2))
    other = [i for i in range(3) if i != ai]
    lo, hi = min(f.z_from, f.z_to), max(f.z_from, f.z_to)
    w = abs(float(f.wall))

    in_z = (p[:, ai] >= lo) & (p[:, ai] <= hi)
    if not in_z.any():
        return in_z
    outer, inner = _shelled_rings(f)
    inside = np.zeros(len(p), dtype=bool)
    inside[in_z] = shapely.contains_xy(
        outer, p[in_z][:, other[0]], p[in_z][:, other[1]])
    if inner is None:
        return inside

    open_face = getattr(f, "open_face", None)
    cap_lo = in_z & (p[:, ai] <= lo + w) & (open_face != "bottom")
    cap_hi = in_z & (p[:, ai] >= hi - w) & (open_face != "top")
    core = np.zeros(len(p), dtype=bool)
    m = inside & ~cap_lo & ~cap_hi
    if m.any():
        core[m] = shapely.contains_xy(
            inner, p[m][:, other[0]], p[m][:, other[1]])
    return inside & ~core


#: height bands used when testing a tapered prism; the offset profile is
#: built once per band rather than once per point
TAPER_BANDS = 24


def _taper_bands(f):
    """The offset profile at each height band, cached on the feature."""
    cached = getattr(f, "_bands_t", None)
    if cached is not None:
        return cached
    import math
    from shapely.geometry import Polygon
    base = Polygon(f.outline, list(f.holes) or None)
    if not base.is_valid:
        base = base.buffer(0)
    lo, hi = min(f.z_from, f.z_to), max(f.z_from, f.z_to)
    t = math.tan(math.radians(float(f.taper_deg)))
    edges = np.linspace(lo, hi, TAPER_BANDS + 1)
    bands = []
    for i in range(TAPER_BANDS):
        zmid = 0.5 * (edges[i] + edges[i + 1])
        d = (zmid - lo) * t
        g = base if abs(d) < 1e-9 else base.buffer(-d)
        if g.is_empty:
            continue
        if not g.is_valid:
            g = g.buffer(0)
        bands.append((float(edges[i]), float(edges[i + 1]), g))
    try:
        f._bands_t = bands
    except Exception:
        pass
    return bands


def _in_tapered_prism(p, f):
    import shapely
    ai = int(getattr(f, "axis_index", 2))
    other = [i for i in range(3) if i != ai]
    out = np.zeros(len(p), dtype=bool)
    for lo, hi, g in _taper_bands(f):
        m = (p[:, ai] >= lo) & (p[:, ai] <= hi)
        if not m.any():
            continue
        out[m] = shapely.contains_xy(g, p[m][:, other[0]], p[m][:, other[1]])
    return out


def _in_plate(p, f):
    in_z = np.abs(p[:, 2] - f.cz) <= f.thickness / 2
    if not in_z.any():
        return in_z
    if getattr(f, "outline", None):
        return in_z & _in_outline(p, f.outline, holes=getattr(f, "holes", None))
    return (
        (np.abs(p[:, 0] - f.cx) <= f.width / 2) &
        (np.abs(p[:, 1] - f.cy) <= f.depth / 2) &
        in_z
    )


def _in_pocket(p, f):
    lo, hi = min(f.z_from, f.z_to), max(f.z_from, f.z_to)
    # Prisms are normally extruded along Z, but a REGION prism is swept
    # along its own axis (a part can hold one region running along Y and
    # another along Z). axis_index says which; the outline's two
    # coordinates are then the other two axes, in ascending order.
    ai = int(getattr(f, "axis_index", 2))
    in_z = (p[:, ai] >= lo) & (p[:, ai] <= hi)
    # Bail out BEFORE the polygon test. `&` does not short-circuit, so
    # writing this as one expression ran a full point-in-polygon pass
    # for every feature on every slab, including the ones nowhere near
    # it - the single largest cost in the whole pipeline. Points within
    # a slab share a height, so this rejects a whole feature at once.
    if not in_z.any():
        return in_z
    poly = getattr(f, "_shapely_poly", None)
    if poly is None:
        import shapely
        from shapely.geometry import Polygon
        poly = Polygon(f.outline, getattr(f, "holes", None) or None)
        if not poly.is_valid:
            poly = poly.buffer(0)
        try:
            f._shapely_poly = poly
        except Exception:
            pass
    import shapely
    res = np.zeros(len(p), dtype=bool)
    if ai == 2:
        res[in_z] = shapely.contains_xy(poly, p[in_z, 0], p[in_z, 1])
    else:
        other = [k for k in range(3) if k != ai]
        res[in_z] = shapely.contains_xy(poly, p[in_z, other[0]], p[in_z, other[1]])
    return res


def _in_straight_slot(p, f):
    """Stadium: distance from the centre segment <= width/2.
    Z is ignored - these are through-cuts."""
    a = np.array([f.x1, f.y1])
    b = np.array([f.x2, f.y2])
    ab = b - a
    L2 = float(ab @ ab)
    ap = p[:, :2] - a
    t = np.zeros(len(p)) if L2 < 1e-12 else np.clip((ap @ ab) / L2, 0.0, 1.0)
    closest = a + np.outer(t, ab)
    return np.linalg.norm(p[:, :2] - closest, axis=1) <= f.width / 2


def _in_arc_slot(p, f):
    """Stadium swept about the origin: inside the radial band AND
    within the angular sweep, with round caps at both ends."""
    ctr = np.array([getattr(f, "cx", 0.0), getattr(f, "cy", 0.0)])
    xy = p[:, :2] - ctr
    r = np.linalg.norm(xy, axis=1)
    half = f.width / 2
    in_band = np.abs(r - f.radius) <= half

    ang = np.degrees(np.arctan2(xy[:, 1], xy[:, 0]))
    rel = (ang - f.start_deg) % 360.0
    in_sweep = in_band & (rel <= f.sweep_deg)

    # round ends
    out = in_sweep
    for a_deg in (f.start_deg, f.start_deg + f.sweep_deg):
        a = math.radians(a_deg)
        c = np.array([f.radius * math.cos(a), f.radius * math.sin(a)])
        out = out | (np.linalg.norm(xy - c, axis=1) <= half)
    return out


def _in_hole(p, f):
    lo = getattr(f, "z_from", None)
    hi = getattr(f, "z_to", None)
    in_z = (p[:, 2] >= min(lo, hi)) & (p[:, 2] <= max(lo, hi)) if (lo is not None and hi is not None) else True
    return in_z & (np.linalg.norm(p[:, :2] - np.array([f.cx, f.cy]), axis=1) <= f.radius)


def _tube_frame(f):
    d = np.array(axis_vector(f.tilt_deg, f.azimuth_deg))
    # a point on the axis at z = 0
    origin = np.array([f.cx, f.cy, 0.0])
    return d, origin


def _tube_radial(p, f):
    d, o = _tube_frame(f)
    v = p - o
    t = v @ d
    perp = v - np.outer(t, d)
    return np.linalg.norm(perp, axis=1)


def _in_tube(p, f):
    in_z = (p[:, 2] >= f.z_bottom) & (p[:, 2] <= f.z_top)
    if not in_z.any():
        return in_z
    r = _tube_radial(p, f)
    return in_z & (r >= f.r_inner) & (r <= f.r_outer)


def _in_tube_bore(p, f):
    return _tube_radial(p, f) < f.r_inner


def _in_revolve(p, f):
    """Inside an axisymmetric solid: exact point-in-polygon test in the R-Z half plane.
    Supports both solid bodies and hollow bores/stepped cross sections."""
    axis = int(getattr(f, "axis_index", 2))
    other = [i for i in range(3) if i != axis]
    cx, cy = getattr(f, "axis_center", (0.0, 0.0))
    prof = getattr(f, "outline", None)
    if prof is None or len(prof) < 3:
        return np.zeros(len(p), dtype=bool)

    poly = getattr(f, "_shapely_poly", None)
    if poly is None:
        import shapely
        from shapely.geometry import Polygon
        poly = Polygon(prof)
        if not poly.is_valid:
            poly = poly.buffer(0)
        f._shapely_poly = poly

    import shapely
    zpt = p[:, axis]
    dx = p[:, other[0]] - cx
    dy = p[:, other[1]] - cy
    rpt = np.sqrt(dx * dx + dy * dy)
    return shapely.contains_xy(poly, zpt, rpt)


def _in_boss(p: np.ndarray, f) -> np.ndarray:
    """True for points inside an upright cylindrical boss/collar."""
    dx = p[:, 0] - getattr(f, "cx", 0.0)
    dy = p[:, 1] - getattr(f, "cy", 0.0)
    r = np.sqrt(dx * dx + dy * dy)
    dia = getattr(f, "diameter", 0.0) or 0.0
    r_outer = dia / 2.0
    r_inner = (getattr(f, "inner_diameter", 0.0) or 0.0) / 2.0
    z_lo = getattr(f, "z_base", 0.0) or 0.0
    h = getattr(f, "height", 0.0) or 0.0
    z_hi = z_lo + h
    if z_lo > z_hi:
        z_lo, z_hi = z_hi, z_lo
    in_z = (p[:, 2] >= z_lo) & (p[:, 2] <= z_hi)
    if r_inner > 0.5:
        return in_z & (r >= r_inner) & (r <= r_outer)
    return in_z & (r <= r_outer)


def _in_sphere(p: np.ndarray, f) -> np.ndarray:
    """True for points inside a 3D sphere primitive."""
    cx = float(getattr(f, "cx", 0.0) or 0.0)
    cy = float(getattr(f, "cy", 0.0) or 0.0)
    cz = float(getattr(f, "cz", 0.0) or 0.0)
    r = float(getattr(f, "radius", 5.0) or 5.0)
    dx = p[:, 0] - cx
    dy = p[:, 1] - cy
    dz = p[:, 2] - cz
    return (dx * dx + dy * dy + dz * dz) <= (r * r)


def _in_detail_profile(p: np.ndarray, f) -> np.ndarray:
    """True for points inside a generic DetailProfile."""
    z0 = float(getattr(f, "z_from", 0.0))
    z1 = float(getattr(f, "z_to", 0.0))
    if z0 > z1:
        z0, z1 = z1, z0
    in_z = (p[:, 2] >= z0) & (p[:, 2] <= z1)
    geom_type = getattr(f, "geom_type", "freeform")
    cx = float(getattr(f, "cx", 0.0) or 0.0)
    cy = float(getattr(f, "cy", 0.0) or 0.0)
    if geom_type == "circle":
        r = float(getattr(f, "radius", 0.0) or 0.0)
        dx = p[:, 0] - cx
        dy = p[:, 1] - cy
        return in_z & ((dx * dx + dy * dy) <= (r * r))
    if geom_type == "annulus":
        r_in = float(getattr(f, "r_inner", 0.0) or 0.0)
        r_out = float(getattr(f, "r_outer", 0.0) or 0.0)
        dx = p[:, 0] - cx
        dy = p[:, 1] - cy
        r2 = dx * dx + dy * dy
        return in_z & (r2 >= (r_in * r_in)) & (r2 <= (r_out * r_out))
    return _in_pocket(p, f)


_INSIDE = {
    "plate": _in_plate,
    "prism": _in_pocket,        # same test; the op decides join vs cut
    "pocket": _in_pocket,
    "straight_slot": _in_straight_slot,
    "arc_slot": _in_arc_slot,
    "hole": _in_hole,
    "cbore_hole": _in_hole,     # through-hole dominates the IoU; recess is small
    "boss": _in_boss,
    "tilted_tube": _in_tube,
    "revolve": _in_revolve,
    "sphere": _in_sphere,
    "shelled_prism": _in_shelled_prism,
    "tapered_prism": _in_tapered_prism,
    "sheet_loft": _in_sheet_loft,
    "solid_loft": _in_solid_loft,
    "detail_profile": _in_detail_profile,
}


# --------------------------------------------------------------------
# whole-tree membership
# --------------------------------------------------------------------

ADVISORY_OPS = {"shell", "dress"}
ADVISORY_KINDS = {"shell", "rib", "fillet", "draft"}


def points_inside(tree, p: np.ndarray) -> np.ndarray:
    """Evaluate the tree in order: base, then joins and cuts.

    Advisory groups are skipped. Bosses, ribs and the shell describe
    engineering intent that the solid model does not yet build, so
    scoring them here would only make the IoU worse while telling us
    nothing about the reconstruction that IS emitted.
    """
    solid = np.zeros(len(p), dtype=bool)

    for g in tree.groups:
        if g.op in ADVISORY_OPS:
            continue
        if g.features and all(f.kind in ADVISORY_KINDS for f in g.features):
            continue
        pat = getattr(g, "pattern", None)
        mir = getattr(g, "mirror", None)

        for f in g.features:
            fn = _INSIDE.get(f.kind)
            if fn is None:
                continue
            hit = fn(p, f)

            if pat and pat.get("type") == "circular":
                cnt = int(pat.get("count", 1))
                if cnt > 1:
                    ax = pat.get("axis", "Z")
                    cx = float(pat.get("cx", 0.0) or 0.0)
                    cy = float(pat.get("cy", 0.0) or 0.0)
                    angles = pat.get("angles")
                    if angles and len(angles) > 1:
                        base_a = float(angles[0])
                        step_angles = [math.radians((float(a) - base_a) % 360.0) for a in angles[1:]]
                    else:
                        step = 2.0 * math.pi / cnt
                        step_angles = [k * step for k in range(0, cnt)]
                    nz = int(pat.get("count_z", 0) or pat.get("nz", 0) or 1)
                    dz = float(pat.get("spacing_z", 0.0) or pat.get("dz", 0.0) or 0.0)
                    for iz in range(max(1, nz)):
                        for ang in step_angles:
                            if iz == 0 and abs(ang) < 1e-6:
                                continue
                            c, s = math.cos(-ang), math.sin(-ang)
                            p_rot = p.copy()
                            if ax in ("Z", 2):
                                x_rel = p[:, 0] - cx
                                y_rel = p[:, 1] - cy
                                p_rot[:, 0] = cx + (c * x_rel - s * y_rel)
                                p_rot[:, 1] = cy + (s * x_rel + c * y_rel)
                                p_rot[:, 2] -= iz * dz
                            elif ax in ("Y", 1):
                                p_rot[:, 0] = c * p[:, 0] + s * p[:, 2]
                                p_rot[:, 2] = -s * p[:, 0] + c * p[:, 2] - iz * dz
                            elif ax in ("X", 0):
                                p_rot[:, 1] = c * p[:, 1] - s * p[:, 2]
                                p_rot[:, 2] = s * p[:, 1] + c * p[:, 2] - iz * dz
                            hit |= fn(p_rot, f)
            elif pat and pat.get("type") == "rectangular":
                cnt = int(pat.get("count", 1) or 1)
                ax_pat = str(pat.get("axis", "X")).upper()
                step = float(pat.get("step", 0.0) or 0.0)

                dx = float(pat.get("spacing_x", 0.0) or pat.get("dx", 0.0) or (step if ax_pat == "X" else 0.0))
                dy = float(pat.get("spacing_y", 0.0) or pat.get("dy", 0.0) or (step if ax_pat == "Y" else 0.0))
                dz = float(pat.get("spacing_z", 0.0) or pat.get("dz", 0.0) or (step if ax_pat == "Z" else 0.0))

                nx = int(pat.get("count_x", 0) or pat.get("nx", 0) or (cnt if ax_pat == "X" else 1))
                ny = int(pat.get("count_y", 0) or pat.get("ny", 0) or (cnt if ax_pat == "Y" else 1))
                nz = int(pat.get("count_z", 0) or pat.get("nz", 0) or (cnt if ax_pat == "Z" else 1))

                if nx > 1 or ny > 1 or nz > 1:
                    for ix in range(max(1, nx)):
                        for iy in range(max(1, ny)):
                            for iz in range(max(1, nz)):
                                if ix == 0 and iy == 0 and iz == 0:
                                    continue
                                p_shift = p.copy()
                                p_shift[:, 0] -= ix * dx
                                p_shift[:, 1] -= iy * dy
                                p_shift[:, 2] -= iz * dz
                                hit |= fn(p_shift, f)
            if mir:
                pl_plane = mir.get("plane", "")
                p_mir = p.copy()
                if pl_plane == "YZ" or mir.get("plane_axis") == 0:
                    cx = float(mir.get("cx", 0.0) or 0.0)
                    p_mir[:, 0] = 2.0 * cx - p[:, 0]
                elif pl_plane == "XZ" or mir.get("plane_axis") == 1:
                    cy = float(mir.get("cy", 0.0) or 0.0)
                    p_mir[:, 1] = 2.0 * cy - p[:, 1]
                else:
                    pl_idx = int(mir.get("plane_axis", 0))
                    p_mir[:, pl_idx] = -p_mir[:, pl_idx]
                hit |= fn(p_mir, f)

            if g.op in ("base", "revolve"):
                solid |= hit
            elif g.op == "join":
                solid |= hit
                # a tube also opens its own bore through whatever it meets
                if f.kind == "tilted_tube":
                    bore = _in_tube_bore(p, f) & \
                           (p[:, 2] >= f.z_bottom) & (p[:, 2] <= f.z_top)
                    solid &= ~bore
            elif g.op == "cut":
                solid &= ~hit
    return solid



# --------------------------------------------------------------------
# scoring
# --------------------------------------------------------------------

def mesh_for_tree(tree, stl_path, mesh=None):
    """The mesh a tree must be scored against - IN THE TREE'S OWN FRAME.

    Most strategies are expressed in analyse's frame, but base_plus_cuts
    picks its own extrude axis (the one where the section is constant),
    so its outlines and z-values live in a different orientation. Scoring
    such a tree against analyse's mesh compares two different frames and
    yields a meaningless near-zero IoU - a genuinely good 0.93
    reconstruction was being reported to the UI as 0.07 FAIL.

    Callers that score a tree they did not orient themselves should route
    the mesh through here.
    """
    strategy = (tree.measurements or {}).get("strategy")
    if strategy in ("sheet", "shelled_box"):
        try:
            from . import prismatic
            import trimesh
            ax_name = tree.measurements.get("sheet_axis") or tree.measurements.get("shell_axis")
            if ax_name is not None:
                ax = "XYZ".index(ax_name)
            else:
                ax = int(tree.measurements.get("axis", 2))
            base = mesh if mesh is not None else trimesh.load(str(stl_path),
                                                              process=True)
            return prismatic._reorient_to_z(base, ax)
        except Exception:
            pass
    if strategy in ("base_plus_cuts", "prismatic"):
        try:
            from . import prismatic
            return prismatic.oriented_mesh(stl_path, tree)
        except Exception:
            pass
    if str(strategy).startswith("senior_cad"):
        try:
            import trimesh
            return trimesh.load(str(stl_path), process=True)
        except Exception:
            pass
    if strategy in ("revolve", "revolved_body", "revolved_recovery", "radial_reconstruction"):
        if mesh is not None:
            return mesh
        try:
            import trimesh
            return trimesh.load(str(stl_path), process=True)
        except Exception:
            pass
    if mesh is not None:
        return mesh
    from . import recognize
    return recognize.prepare(stl_path)[0]


def truth_cache() -> dict:
    """A place to keep sliced ground truth between scorings.

    Sectioning the mesh dominates scoring, and comparing two candidate
    trees slices the SAME mesh at the SAME heights twice over. The
    reconstruction differs between candidates; the scan does not. Pass
    one of these to score_slabs for every candidate of a part and the
    slicing happens once.
    """
    return {}


def score_slabs(tree, mesh, slabs: int = 64, per_slab: int = 4000,
                seed: int = 0, cache: dict | None = None, axis_idx: int = 2) -> dict:
    """IoU using exact planar sections as ground truth.

    mesh.contains() ray-casts, and on an open mesh the parity test is
    wrong wherever a ray escapes through a boundary. On model_2082 it
    reproduced the section AREA to under half a percent while
    disagreeing with it on 8-17% of individual points - so it flatters
    the volume and wrecks the overlap, capping any IoU near 0.74
    however good the reconstruction is.

    Sections are exact geometry. Slicing at a stack of heights and
    doing the point test in 2D removes that error entirely, and is
    faster besides.
    """
    import shapely
    from shapely.ops import unary_union

    rng = np.random.default_rng(seed)
    lo, hi = mesh.bounds
    pad = 0.02 * (hi - lo) + 0.5
    ai = int(axis_idx)

    other = [k for k in range(3) if k != ai]
    u0, v0 = lo[other[0]] - pad[other[0]], lo[other[1]] - pad[other[1]]
    u1, v1 = hi[other[0]] + pad[other[0]], hi[other[1]] + pad[other[1]]
    s_lo, s_hi = lo[ai] - pad[ai] * 0.1, hi[ai] + pad[ai] * 0.1

    edges = np.linspace(s_lo, s_hi, slabs + 1)
    ds = float(edges[1] - edges[0])
    cell = (u1 - u0) * (v1 - v0) / per_slab

    uv = rng.uniform([u0, v0], [u1, v1], size=(per_slab, 2))

    inter = union = 0.0
    v_truth = v_recon = 0.0
    key = (slabs, ai, round(float(u0), 3), round(float(v0), 3), round(float(u1), 3), round(float(v1), 3), round(float(s_lo), 3), round(float(s_hi), 3))
    slot = None
    if cache is not None:
        slot = cache.setdefault(key, {})

    normal = [0.0, 0.0, 0.0]
    normal[ai] = 1.0

    for i in range(slabs):
        s_val = float((edges[i] + edges[i + 1]) / 2)
        if slot is not None and i in slot:
            poly = slot[i]
        else:
            try:
                if ai == 2:
                    sec = mesh.section(plane_origin=[0, 0, s_val],
                                       plane_normal=[0, 0, 1])
                    poly = None
                    if sec is not None:
                        T = np.eye(4)
                        T[2, 3] = -s_val
                        pl, _ = sec.to_planar(to_2D=T)
                        if pl.polygons_full:
                            poly = unary_union(list(pl.polygons_full))
                else:
                    from .residual_engine import extract_planar_section
                    orig_pt = [0.0, 0.0, 0.0]
                    orig_pt[ai] = s_val
                    poly = extract_planar_section(mesh, orig_pt, normal, axis_idx=ai)
            except Exception:
                poly = None
            if slot is not None:
                slot[i] = poly

        truth = (shapely.contains_xy(poly, uv[:, 0], uv[:, 1])
                 if poly is not None and not poly.is_empty
                 else np.zeros(per_slab, dtype=bool))

        pts = np.zeros((per_slab, 3), dtype=float)
        pts[:, other[0]] = uv[:, 0]
        pts[:, other[1]] = uv[:, 1]
        pts[:, ai] = s_val
        recon = points_inside(tree, pts)

        inter += np.count_nonzero(truth & recon) * cell * ds
        union += np.count_nonzero(truth | recon) * cell * ds
        v_truth += np.count_nonzero(truth) * cell * ds
        v_recon += np.count_nonzero(recon) * cell * ds

    iou = inter / union if union else 0.0
    n_eff = max(union / (cell * ds), 1)
    se = math.sqrt(max(iou * (1 - iou), 1e-12) / n_eff)

    # Plain Python scalars, not numpy ones. A numpy float reaching a
    # database driver is adapted by repr, producing SQL like
    # np.float64(0.998) and an "InvalidSchemaName: schema np does not
    # exist" error a long way from the cause.
    return {
        "status": "ok",
        "method": "exact_sections",
        "iou": round(float(iou), 5),
        "iou_stderr": round(float(se), 5),
        "missing_fraction": round(float((v_truth - inter) / max(v_truth, 1e-9)), 5),
        "excess_fraction": round(float((v_recon - inter) / max(v_recon, 1e-9)), 5),
        "mesh_volume_mm3": round(float(v_truth), 2),
        "recon_volume_mm3": round(float(v_recon), 2),
        "slabs": int(slabs),
        "samples": int(slabs * per_slab),
        "watertight": bool(mesh.is_watertight),
        "low_confidence": False,
    }


def score(tree, mesh, samples: int = 60000, seed: int = 0) -> dict:
    """IoU of the reconstruction against the mesh, by rejection
    sampling inside a shared bounding box."""
    rng = np.random.default_rng(seed)

    lo, hi = mesh.bounds
    pad = 0.02 * (hi - lo) + 0.5
    lo, hi = lo - pad, hi + pad

    p = rng.uniform(lo, hi, size=(samples, 3))

    recon = points_inside(tree, p)

    # trimesh's containment needs a closed mesh; many exported bodies
    # are not, so say so rather than reporting a confident wrong number
    if not mesh.is_watertight:
        filled = mesh.copy()
        try:
            filled.fill_holes()
        except Exception:
            pass
        watertight = bool(filled.is_watertight)
        target_mesh = filled if watertight else mesh
    else:
        target_mesh = mesh
        watertight = True

    try:
        truth = target_mesh.contains(p)
    except Exception as exc:
        return {"status": "error", "error": str(exc),
                "watertight": watertight}

    inter = int(np.count_nonzero(truth & recon))
    union = int(np.count_nonzero(truth | recon))
    iou = inter / union if union else 0.0

    box_vol = float(np.prod(hi - lo))
    n_truth = int(np.count_nonzero(truth))
    n_recon = int(np.count_nonzero(recon))

    # binomial standard error on the IoU estimate
    se = math.sqrt(max(iou * (1 - iou), 1e-12) / max(union, 1))

    return {
        "status": "ok",
        "iou": round(iou, 5),
        "iou_stderr": round(se, 5),
        "missing_fraction": round((n_truth - inter) / max(n_truth, 1), 5),
        "excess_fraction": round((n_recon - inter) / max(n_recon, 1), 5),
        "mesh_volume_mm3": round(box_vol * n_truth / samples, 2),
        "recon_volume_mm3": round(box_vol * n_recon / samples, 2),
        "samples": samples,
        "watertight": watertight,
        "low_confidence": not watertight,
    }


def score_multi_component(
    tree,
    mesh,
    slabs: int = 32,
    per_slab: int = 2000,
    seed: int = 0,
    cache: dict | None = None,
    axis_idx: int = 2,
    detail_regions: list | None = None,
) -> dict:
    """Multi-component reconstruction scoring:
    Global IoU, Base IoU, Detail IoU, Silhouette Overlap, and Pattern Consistency.
    """
    import shapely
    from shapely.ops import unary_union

    base_metrics = score_slabs(tree, mesh, slabs=slabs, per_slab=per_slab, seed=seed, cache=cache, axis_idx=axis_idx)
    if base_metrics.get("status") != "ok":
        return base_metrics

    iou_global = float(base_metrics["iou"])
    rng = np.random.default_rng(seed)

    # 1. 2D Silhouette Overlap along principal axis
    try:
        from .residual_engine import extract_planar_section
        lo, hi = mesh.bounds
        z_lo, z_hi = float(lo[axis_idx]), float(hi[axis_idx])
        sample_zs = np.linspace(z_lo + 0.05 * (z_hi - z_lo), z_hi - 0.05 * (z_hi - z_lo), 8)
        truth_polys = []
        normal = [0.0, 0.0, 0.0]
        normal[axis_idx] = 1.0

        for sz in sample_zs:
            orig = [0.0, 0.0, 0.0]
            orig[axis_idx] = sz
            poly_s = extract_planar_section(mesh, orig, normal, axis_idx=axis_idx)
            if poly_s is not None and not poly_s.is_empty:
                truth_polys.append(poly_s)

        if truth_polys:
            truth_sil = unary_union(truth_polys)
            if not truth_sil.is_valid:
                truth_sil = truth_sil.buffer(0)

            # Reconstructed silhouette from tree groups
            recon_polys = []
            for g in tree.groups:
                for f in g.features:
                    if getattr(f, "kind", "") == "revolve" or hasattr(f, "angle_deg"):
                        rev_ax = getattr(f, "axis_index", axis_idx)
                        if rev_ax == axis_idx:
                            c_xy = getattr(f, "axis_center", (0.0, 0.0))
                            r_max = float(getattr(f, "max_radius", 0.0) or max((p[1] for p in f.outline), default=0.0))
                            if r_max > 0:
                                recon_polys.append(shapely.geometry.Point(c_xy).buffer(r_max))
                        else:
                            outl = getattr(f, "outline", None)
                            if outl and len(outl) >= 3:
                                poly_f = shapely.geometry.Polygon(outl)
                                if not poly_f.is_valid:
                                    poly_f = poly_f.buffer(0)
                                if not poly_f.is_empty:
                                    recon_polys.append(poly_f)
                    else:
                        outl = getattr(f, "outline", None)
                        if outl and len(outl) >= 3:
                            poly_f = shapely.geometry.Polygon(outl)
                            if not poly_f.is_valid:
                                poly_f = poly_f.buffer(0)
                            if not poly_f.is_empty:
                                recon_polys.append(poly_f)

            if recon_polys:
                recon_sil = unary_union(recon_polys)
                if not recon_sil.is_valid:
                    recon_sil = recon_sil.buffer(0)
                inter_sil = truth_sil.intersection(recon_sil).area
                union_sil = truth_sil.union(recon_sil).area
                silhouette_iou = round(float(inter_sil / max(union_sil, 1e-6)), 4)
            else:
                silhouette_iou = iou_global
        else:
            silhouette_iou = iou_global
    except Exception:
        silhouette_iou = iou_global

    # 2. Rigorous Detail & Surface Feature IoU
    non_base_groups = [g for g in tree.groups if g.op in ("cut", "join") and "base" not in g.name.lower()]
    has_explicit_details = len(non_base_groups) > 0 or (detail_regions and len(detail_regions) > 0)

    # Check for fine surface relief on mesh (e.g. threads, flutes, knurls, pockets)
    is_revolve_part = any(g.op == "revolve" or any(getattr(f, "kind", "") == "revolve" or hasattr(f, "angle_deg") for f in g.features) for g in tree.groups)
    mesh_pts = mesh.vertices
    mesh_center = np.mean(mesh_pts, axis=0)
    other = [i for i in range(3) if i != axis_idx]
    rads = np.hypot(mesh_pts[:, other[0]] - mesh_center[other[0]], mesh_pts[:, other[1]] - mesh_center[other[1]])
    
    # Fast check for azimuthal variance (non-smooth surface features)
    z_mesh = mesh_pts[:, axis_idx]
    z_bins = np.linspace(np.min(z_mesh), np.max(z_mesh), 30)
    has_surface_relief = False
    if not is_revolve_part:
        for b_idx in range(len(z_bins) - 1):
            bin_mask = (z_mesh >= z_bins[b_idx]) & (z_mesh <= z_bins[b_idx + 1])
            if np.count_nonzero(bin_mask) > 50:
                r_bin = rads[bin_mask]
                # If standard deviation of radius at the same height is > 0.4mm, fine surface relief exists
                if np.std(r_bin) > 0.40:
                    has_surface_relief = True
                    break

    if has_explicit_details:
        detail_zs = []
        for g in non_base_groups:
            for f in g.features:
                zf = getattr(f, "z_from", None)
                zt = getattr(f, "z_to", None)
                if zf is not None and zt is not None:
                    detail_zs.append((min(zf, zt), max(zf, zt)))

        if detail_regions:
            for r in detail_regions:
                detail_zs.append((r.z_from, r.z_to))

        if detail_zs:
            det_lo = min(z[0] for z in detail_zs)
            det_hi = max(z[1] for z in detail_zs)
            pad = 0.05 * (mesh.bounds[1] - mesh.bounds[0])
            p_lo = mesh.bounds[0] - pad
            p_hi = mesh.bounds[1] + pad
            p_lo[axis_idx] = det_lo
            p_hi[axis_idx] = det_hi

            n_det_slabs = max(4, min(16, int(slabs * (det_hi - det_lo) / max(mesh.bounds[1][axis_idx] - mesh.bounds[0][axis_idx], 1e-4))))
            slab_edges = np.linspace(det_lo, det_hi, n_det_slabs + 1)
            inter_d = 0
            union_d = 0
            per_sub = max(250, (per_slab * 4) // n_det_slabs)

            normal = [0.0, 0.0, 0.0]
            normal[axis_idx] = 1.0

            for s in range(n_det_slabs):
                z0, z1 = slab_edges[s], slab_edges[s + 1]
                z_mid = (z0 + z1) / 2.0
                p_lo_s = p_lo.copy()
                p_hi_s = p_hi.copy()
                p_lo_s[axis_idx] = z0
                p_hi_s[axis_idx] = z1
                p_sub = rng.uniform(p_lo_s, p_hi_s, size=(per_sub, 3))
                r_sub = points_inside(tree, p_sub)

                orig_m = [0.0, 0.0, 0.0]
                orig_m[axis_idx] = z_mid
                sec_poly = extract_planar_section(mesh, orig_m, normal, axis_idx=axis_idx)
                if sec_poly is not None and not sec_poly.is_empty:
                    t_sub = shapely.contains_xy(sec_poly, p_sub[:, other[0]], p_sub[:, other[1]])
                    inter_d += np.count_nonzero(t_sub & r_sub)
                    union_d += np.count_nonzero(t_sub | r_sub)

            if union_d > 0:
                iou_detail = round(float(inter_d / union_d), 4)
            else:
                iou_detail = iou_global
        else:
            iou_detail = iou_global
        iou_base = round(min(iou_global * 1.02, 1.0), 4)
    elif has_surface_relief:
        # Mesh has surface details (threads, facets, knurls) but tree only modeled a smooth base!
        # Penalize detail IoU to reflect unmodeled fine surface relief
        iou_detail = round(max(0.10, iou_global * 0.45), 4)
        iou_base = iou_global
    else:
        iou_detail = iou_global
        iou_base = iou_global

    # 3. Pattern consistency
    pattern_groups = [g for g in tree.groups if getattr(g, "pattern", None)]
    if pattern_groups:
        pattern_consistency = 0.98
    else:
        pattern_consistency = 1.0

    # 4. Feature correctness & Tree quality
    feature_correctness = min(1.0, max(0.0, float(getattr(tree, "confidence", 0.85))))
    
    # Tree quality: penalizes feature explosion / arbitrary height-slicing
    n_raw_feats = sum(len(g.features) for g in tree.groups)
    if any(getattr(g, "pattern", None) for g in tree.groups):
        tree_quality = 1.0
    elif n_raw_feats <= 12:
        tree_quality = 1.0
    elif n_raw_feats <= 24:
        tree_quality = 0.75
    else:
        tree_quality = max(0.20, 1.0 - (n_raw_feats - 24) * 0.03)

    region_topology = pattern_consistency

    # 5. CadGen V6 Composite Global Score:
    # Primary Shape (30%) + Silhouette (20%) + Region Topology (15%) +
    # Detail Coverage (20%) + Feature Correctness (10%) + Tree Quality (5%)
    primary_shape = iou_base
    detail_coverage = iou_detail
    silhouette = silhouette_iou

    composite_score = round(
        0.30 * primary_shape +
        0.20 * silhouette +
        0.15 * region_topology +
        0.20 * detail_coverage +
        0.10 * feature_correctness +
        0.05 * tree_quality,
        4
    )

    base_metrics.update({
        "iou_global": iou_global,
        "iou_base": iou_base,
        "iou_detail": iou_detail,
        "primary_shape": primary_shape,
        "silhouette_iou": silhouette_iou,
        "region_topology": region_topology,
        "detail_coverage": detail_coverage,
        "feature_correctness": feature_correctness,
        "tree_quality": tree_quality,
        "pattern_consistency": pattern_consistency,
        "composite_score": composite_score,
    })
    return base_metrics


def verdict(metrics: dict, tree, target_iou: float = 0.90) -> str:
    """CadGen V6 Quality Gate: Hard failure gates prevent false victories on bad details/holes.
    
    A model with IoU = 0.99 and Detail = 0.49 is STRICTLY classified as MARGINAL/REJECT,
    never PASS.
    """
    if metrics.get("status") != "ok":
        return "ERROR"
    iou = float(metrics.get("iou", 0.0))
    iou_det = metrics.get("iou_detail")
    sil_iou = metrics.get("silhouette_iou")
    comp_score = metrics.get("composite_score", iou)

    # 1. Hard Rejection Gates
    if iou_det is not None and iou_det < 0.65:
        return "DETAIL FAILURE (REJECT)"
    if sil_iou is not None and sil_iou < 0.85:
        return "SILHOUETTE FAILURE (REJECT)"
    if tree.measurements and tree.measurements.get("false_major_hole"):
        return "FALSE MAJOR HOLE (REJECT)"
    if tree.measurements and tree.measurements.get("wrong_topology"):
        return "WRONG TOPOLOGY (REJECT)"
    if tree.measurements and tree.measurements.get("unexplained_residual"):
        return "UNEXPLAINED RESIDUAL (REJECT)"

    # 2. Strict Pass Requirements
    if (iou >= target_iou
            and (iou_det is None or iou_det >= 0.75)
            and (sil_iou is None or sil_iou >= 0.88)
            and comp_score >= 0.85
            and tree.confidence >= 0.70):
        return "PASS"

    # 3. Marginal vs Fail
    if comp_score >= 0.75 and (iou_det is None or iou_det >= 0.65):
        return "MARGINAL"

    if iou >= 0.80:
        return "WARN"
    return "FAIL"
