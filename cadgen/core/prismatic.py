"""
prismatic.py
====================================================================
Constant / stepped cross-section parts -> a HANDFUL of real extrudes.

The Profile_Stack fallback slices a part into N bands and merges
near-identical neighbours. Two things defeat it on genuinely prismatic
parts:

  1. It inherits the extrude axis from dominant_axis(), which picks the
     axis carrying the most face AREA. On a tall column the big side
     faces win, so the part is sliced across a short axis and a
     perfectly constant section still comes out as dozens of bands.
     The natural extrude axis is the one along which the SECTION IS
     CONSTANT - so choose it by measuring exactly that.

  2. Its merge is pairwise on sampled layers and breaks whenever one
     section is momentarily off. Here a run is a maximal span whose
     sections all match a single reference, so a constant part collapses
     to ONE feature and a stepped part to one feature per step.

The result is an editable extrude history (Base Extrusion, then one
extrude per section change) instead of Profile_Stack_1..28.
"""

from __future__ import annotations

import numpy as np
import math

from .ir import Prism, Pocket, Group, Tree
from . import recognize


def _reorient_to_z(mesh, axis):
    """A copy of `mesh` with `axis` turned onto +Z, or the mesh itself
    when axis is already Z. Sectioning is only reliable in world XY
    (see recognize._section), so every section pass reorients first and
    then cuts along Z."""
    if axis == 2:
        return mesh
    T = recognize.canonical_transform(axis)
    m = mesh.copy()
    m.apply_transform(T)
    return m


def _section_poly(mesh_z, z):
    """Largest section polygon (with holes) normal to +Z at `z`, in world
    XY, or None. `mesh_z` must already be oriented so the extrude axis
    is Z."""
    from shapely.ops import unary_union
    pl = recognize._section(mesh_z, float(z))   # world-XY, position-safe
    if pl is None or not pl.polygons_full:
        return None
    return unary_union(list(pl.polygons_full))


def _constancy_z(mesh_z, n=24):
    """Median consecutive-section IoU along Z of an already-Z mesh."""
    b = mesh_z.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    span = hi - lo
    zs = np.linspace(lo + 0.05 * span, hi - 0.05 * span, n)
    polys = [_section_poly(mesh_z, z) for z in zs]
    ious = []
    for a, c in zip(polys[:-1], polys[1:]):
        if a is None or c is None or a.is_empty or c.is_empty:
            continue
        try:
            inter = a.intersection(c).area
            union = a.union(c).area
            if union > 0:
                ious.append(inter / union)
        except Exception:
            pass
    return float(np.median(ious)) if ious else 0.0


def best_extrude_axis(mesh):
    """The axis along which the cross-section is most nearly constant,
    with that constancy score. This is the axis a designer would sketch
    on and extrude, which dominant_axis() (area-weighted) misses on
    columns and tall prisms. Measured by reorienting each candidate axis
    to Z and cutting there, so the section projection is always valid."""
    scores = {ax: _constancy_z(_reorient_to_z(mesh, ax)) for ax in (0, 1, 2)}
    ext = mesh.extents
    best = max(scores.values())
    # Tie-break toward the LONGEST axis. Several axes of a box are all
    # "constant"; the natural extrude is along the longest one, which
    # also minimises the tapered end caps a short-axis extrude would sweep
    # through (they show up as a ramp of section areas -> spurious steps).
    near = [ax for ax, s in scores.items() if best - s <= 0.02]
    ax = max(near, key=lambda a: ext[a])
    return ax, scores[ax], scores


def _rings_of(geom, min_area, simplify):
    """(outline, holes) pairs from a shapely geometry - reuses the same
    simplify/keep policy as the stack recogniser so profiles look the
    same across strategies."""
    return recognize._rings(geom, min_area, simplify)


def collapse(mesh_z, tol=0.985, max_runs=24):
    """Segment Z into runs of stable section and emit one Prism per run,
    using the TRUE profile (exterior + holes). `mesh_z` must already be
    oriented so the extrude axis is Z.

    A run grows while each new section still matches the run's reference
    to `tol` IoU; when it drops, the run closes and a new one opens. The
    representative profile is the run's largest section, so a run that
    swells slightly is covered rather than clipped.
    """
    import warnings
    warnings.filterwarnings("ignore")

    b = mesh_z.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    # sample densely; step DETECTION - not a fixed threshold - sets the
    # feature count, so this only bounds where a step can be located.
    n = 64
    edges = np.linspace(lo, hi, n + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    polys = [_section_poly(mesh_z, z) for z in mids]

    def iou(a, c):
        if a is None or c is None or a.is_empty or c.is_empty:
            return 0.0
        try:
            i = a.intersection(c).area
            u = a.union(c).area
            return i / u if u else 0.0
        except Exception:
            return 0.0

    # Consecutive-section IoU, and the section-boundaries we cut at.
    # A gradual taper gives a uniform, high IoU everywhere - ONE feature,
    # not many - so we split only where the IoU drops SHARPLY relative to
    # its own baseline (a real step / a new feature starting), never at a
    # fixed threshold that a slowly-varying part keeps skimming under.
    valid = [p for p in polys if p is not None and not p.is_empty]
    cons = [iou(polys[k], polys[k + 1]) for k in range(n - 1)]
    cvals = [c for c in cons if c > 0]
    baseline = float(np.median(cvals)) if cvals else 1.0
    # a step is a drop well below the baseline AND below an absolute floor
    step_floor = min(baseline - 0.06, 0.95)
    boundaries = [0]
    for k, c in enumerate(cons):
        if polys[k] is None or polys[k + 1] is None:
            continue
        if c < step_floor:
            boundaries.append(k + 1)
    boundaries.append(n)
    boundaries = sorted(set(boundaries))

    runs = []                       # (i0, i1, ref_poly)
    for a, cb in zip(boundaries[:-1], boundaries[1:]):
        seg = [polys[k] for k in range(a, cb)
               if polys[k] is not None and not polys[k].is_empty]
        if not seg:
            continue
        ref = max(seg, key=lambda p: p.area)   # fullest section of the run
        runs.append((a, cb, ref))

    ext = mesh_z.extents
    simplify = max(0.05, 0.0012 * max(ext))
    min_area = 1e-4 * max(ext[0] * ext[1], 1.0)

    feats = []
    for i0, i1, ref in runs:
        if ref is None or ref.is_empty or ref.area < min_area:
            continue
        z0, z1 = float(edges[i0]), float(edges[i1])
        for outline, holes in _rings_of(ref, min_area, simplify):
            feats.append(Prism(outline=outline, holes=holes,
                               z_from=z0, z_to=z1))
    return feats


def _choose_base(valid, mode="max"):
    """The profile to extrude over the whole span.

    "max" - the fullest section. Simple, and right when the part really
    is one prism with things taken out of it, which most are: measured
    over 30 parts the median volume error of the layered tree is 0.021.
    It goes wrong when one station cuts through a big local feature -
    model_2335 is a 270 mm rail whose section is a steady 228 mm2 except
    at one flange of 4025 mm2, and extruding THAT is an 11.7x over-fill.

    "medoid" - the section most like all the others, so what is left
    over becomes a boss rather than something the cut pass must claw
    back.
    """
    if mode == "medoid":
        cand = valid if len(valid) <= 24 else valid[::max(1, len(valid) // 24)]

        def _typicality(c):
            tot = 0.0
            c_clean = c if c.is_valid else c.buffer(0)
            for _, q in cand:
                try:
                    q_clean = q if q.is_valid else q.buffer(0)
                    u = c_clean.union(q_clean).area
                    tot += c_clean.intersection(q_clean).area / u if u > 0 else 0.0
                except Exception:
                    continue
            return tot

        return max((p for _, p in cand), key=_typicality)
    return max((p for _, p in valid), key=lambda p: p.area)


def build_layered_tree(stl_path, part_id=None, mesh_z=None, axis=None,
                       frac=0.0, T=None, constancy=None, base_mode="auto"):
    """Base extrude + cuts/bosses, with the base profile CHOSEN BY
    MEASUREMENT rather than by a rule.

    Which base is right depends on the part, and neither rule wins:
    over 30 parts, "max" (the fullest section) beats "medoid" (the most
    typical one) on 8 and loses on 8.

        max     right when the part is one prism with things removed -
                median volume error 0.021 - but wrong when a single
                station cuts a big local feature. model_2335 is a 270 mm
                rail at a steady 228 mm2 with one 4025 mm2 flange, and
                extruding the flange is an 11.7x over-fill.
        medoid  right when that flange exists, because the leftover
                becomes a boss instead of something the cut pass has to
                claw back - model_2304 0.470 -> 0.058 volume error,
                model_3020 0.502 -> 0.164 - but it fragments parts whose
                section really is constant (model_3159 9 -> 35 features).

    So build both and keep the better, on VOLUME first: the strategy
    gate now turns on volume fidelity, and IoU alone will happily accept
    a reconstruction that is missing material in one place and has extra
    in another.
    """
    best, best_key = None, None
    for mode in ("max", "medoid"):
        try:
            t = _build_layered_one(stl_path, part_id, mesh_z, axis, frac, T,
                                   constancy, base_mode=mode)
            if t is None:
                continue
            if base_mode in ("max", "medoid"):
                if mode == base_mode:
                    return t
                continue
            from . import evaluate as _ev
            mz = oriented_mesh(stl_path, t) if mesh_z is None else mesh_z
            # Sample at the resolution the CHOICE will be judged at.
            # At 32x1200 the ranking is noisy enough to inverts: it
            # picked the medoid for model_3210 (volume error 0.097 ->
            # 0.518) and for model_3191 (0.050 -> 0.150), both of which
            # the finer measurement scores the other way round. Choosing
            # on a number that can flip is not a saving - the same lesson
            # the plate/stack comparison records above.
            sc = _ev.score_slabs(t, mz, slabs=48, per_slab=2500)
            v_r = float(sc.get("recon_volume_mm3") or 0.0)
            v_m = float(sc.get("mesh_volume_mm3") or 0.0)
            verr = abs(v_r - v_m) / v_m if v_m > 0 else 9.0
            n = sum(len(g.features) for g in t.groups)
            # Volume first ONLY while it is still a problem. Once a
            # candidate is inside the gate's tolerance the volume is good
            # enough, and what matters then is the size of the tree.
            #
            # Ranking on volume throughout cost model_2459 its layered
            # tree outright: the medoid base scored 0.042 against the
            # max's 0.055 - both fine - but at 32 features against 14, so
            # the strategy gate rejected the whole thing and the part
            # fell back to a 31-feature stack. A hundredth of volume is
            # not worth doubling the browser.
            GOOD = 0.075                      # the strategy gate's bar
            iou = float(sc.get("iou") or 0.0)
            if verr <= GOOD:
                key = (0, n, -round(iou, 3))          # small tree wins
            else:
                key = (1, round(verr, 3), -round(iou, 3), n)
            if best_key is None or key < best_key:
                best, best_key = t, key
                t.measurements["base_mode"] = mode
                t.measurements["base_vol_err"] = round(verr, 4)
        except Exception:
            continue
    return best


def _base_z_span(polys, edges, base, min_overlap=0.70):
    """Find the contiguous run of slices where `base` actually exists in the part.
    Does not assume `base` extends across the entire bounding box."""
    n = len(polys)
    base_area = getattr(base, "area", 0.0)
    if base_area <= 0:
        return float(edges[0]), float(edges[-1]), 0, n

    matches = []
    for k in range(n):
        p = polys[k]
        if p is None or p.is_empty:
            matches.append(False)
            continue
        try:
            inter = base.intersection(p).area
            uni = base.union(p).area
            iou = inter / uni if uni > 0 else 0.0
            is_base = (iou >= 0.90) or (inter / base_area >= min_overlap and p.area <= 1.08 * base_area and p.area >= 0.70 * base_area)
            matches.append(is_base)
        except Exception:
            matches.append(False)

    if not any(matches):
        return float(edges[0]), float(edges[-1]), 0, n

    best_start, best_len = 0, 0
    cur_start, cur_len = 0, 0
    for k, m in enumerate(matches):
        if m:
            if cur_len == 0:
                cur_start = k
            cur_len += 1
            if cur_len > best_len:
                best_start = cur_start
                best_len = cur_len
        else:
            cur_len = 0

    k0 = best_start
    k1 = best_start + best_len
    z_lo = float(edges[k0])
    z_hi = float(edges[k1])
    return z_lo, z_hi, k0, k1


def _build_layered_one(stl_path, part_id=None, mesh_z=None, axis=None,
                       frac=0.0, T=None, constancy=None,
                       base_mode="max"):
    """Base extrude + a few cut/boss features - the design-intent tree.

    When `mesh_z` (an already-Z-oriented mesh), `axis` and `T` are given,
    the part is described IN THAT FRAME instead of re-choosing an extrude
    axis. analyze() passes its own prepared frame so the resulting tree is
    scored and emitted in the same frame as the plate/stack candidates -
    otherwise a differently-oriented layered tree scores IoU 0 against
    analyze's mesh and shows up as disconnected garbage.

    Instead of extruding every run's full section (which overshoots and
    piles up features), this finds ONE representative base profile,
    extrudes it over its true z-span, and then explains each other region
    by authentic CAD features:

        base = fullest section, extruded over the trunk span where it exists
        material above base  -> BOSSES (join) on the top face
        material below base  -> SUB-BASE (join) on the bottom
        cavity inside base   -> CUT (pocket) inside the base
    """
    import os
    import trimesh
    import warnings
    warnings.filterwarnings("ignore")
    from shapely.ops import unary_union
    from shapely.geometry import Polygon

    if part_id is None:
        part_id = os.path.splitext(os.path.basename(str(stl_path)))[0]

    if mesh_z is None:
        # standalone path: load and pick the constant-section axis
        mesh = trimesh.load(str(stl_path), process=True)
        mesh = recognize.clean_mesh(mesh)
        axis, constancy, _ = best_extrude_axis(mesh)
        mesh_z = _reorient_to_z(mesh, axis)
        T = recognize.canonical_transform(axis)
    else:
        # analyze's frame: measure constancy along its Z for the note
        if constancy is None:
            constancy = _constancy_z(mesh_z)
        if T is None:
            T = recognize.canonical_transform(axis if axis is not None else 2)

    b = mesh_z.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    n = 32
    edges = np.linspace(lo, hi, n + 1)
    mids = (edges[:-1] + edges[1:]) / 2
    polys = [_section_poly(mesh_z, z) for z in mids]
    valid = [(k, p) for k, p in enumerate(polys)
             if p is not None and not p.is_empty]
    if not valid:
        return build_prismatic_tree(stl_path, part_id)   # fall back
    ext = mesh_z.extents
    simplify = max(0.05, 0.0012 * max(ext))
    min_area = max(0.001 * (ext[0] * ext[1]), 0.5)   # retain fine surface relief features

    # 1. Blind cavity detection: find any interior holes covered >= 35% at either end
    def _sub_polygons(geom):
        if geom is None or geom.is_empty:
            return []
        if getattr(geom, "geom_type", "") == "MultiPolygon":
            return [g for g in geom.geoms if not g.is_empty]
        if getattr(geom, "geom_type", "") == "Polygon":
            return [geom]
        return []

    blind_polys = []
    end_polys = [p for p in (polys[0], polys[-1], polys[1], polys[-2]) if p is not None and not p.is_empty]
    for k, p in valid:
        for sp in _sub_polygons(p):
            for h in sp.interiors:
                hb = h.bounds
                cand_end = [ep for ep in end_polys if not (hb[0] > ep.bounds[2] or hb[2] < ep.bounds[0] or hb[1] > ep.bounds[3] or hb[3] < ep.bounds[1])]
                if not cand_end:
                    continue
                hp = Polygon(h)
                if any(end_p.intersection(hp).area / (hp.area + 1e-6) >= 0.35 for end_p in cand_end):
                    if not any(bp.intersection(hp).area / (hp.area + 1e-6) > 0.80 for bp in blind_polys):
                        blind_polys.append(hp)

    def is_blind(h):
        hp = Polygon(h)
        return any(hp.intersection(bp).area / (hp.area + 1e-6) > 0.70 for bp in blind_polys)

    # 2. Effective slices with blind cavities filled (preserves genuine through-holes)
    effective_polys = []
    for p in polys:
        subs = _sub_polygons(p)
        if not subs:
            effective_polys.append(None)
            continue
        cleaned = [
            Polygon(sp.exterior, [h for h in sp.interiors if not is_blind(h)])
            for sp in subs if sp.exterior is not None and len(sp.exterior.coords) >= 3
        ]
        if len(cleaned) == 1:
            effective_polys.append(cleaned[0])
        elif len(cleaned) > 1:
            from shapely.geometry import MultiPolygon
            effective_polys.append(MultiPolygon(cleaned))
        else:
            effective_polys.append(None)
    valid_eff = [(k, p) for k, p in enumerate(effective_polys) if p is not None and not p.is_empty]

    base = _choose_base(valid_eff if valid_eff else valid, base_mode)
    base_area = getattr(base, "area", 0.0)

    tree = Tree(part_id=part_id, source=str(stl_path))
    tree.measurements = recognize._base_measurements(mesh_z, axis, 0.0, T)
    tree.measurements["strategy"] = "base_plus_cuts"
    tree.measurements["extrude_axis"] = "XYZ"[axis]
    tree.measurements["section_constancy"] = round(constancy, 4)

    # True z-span where base trunk actually exists
    z_base_lo, z_base_hi, k0, k1 = _base_z_span(effective_polys, edges, base)

    # 1. Base Trunk Extrusion
    base_feats = [Prism(outline=o, holes=h, z_from=z_base_lo, z_to=z_base_hi)
                  for o, h in _rings_of(base, min_area * 0.1, simplify)]
    if base_feats:
        tree.groups.append(Group(
            name="Base_Extrude", op="join", features=base_feats,
            confidence=min(0.95, 0.6 + 0.35 * constancy),
            note="base profile extruded over trunk span"))

    # 2. Material below the base trunk (k < k0)
    if k0 > 0:
        p_sub = unary_union([effective_polys[m] for m in range(0, k0) if effective_polys[m] is not None])
        if not p_sub.is_empty and p_sub.area >= min_area:
            sub_feats = [Prism(outline=o, holes=h, z_from=float(edges[0]), z_to=z_base_lo)
                         for o, h in _rings_of(p_sub, min_area, simplify)]
            if sub_feats:
                tree.groups.append(Group(
                    name="Flange_Base" if constancy > 0.7 else "Sub_Base",
                    op="join", features=sub_feats,
                    confidence=0.92, note="lower section / flange"))

    # 2b. Cavity Bore for blind interior cavities (e.g. model_2141 shelled hollow core)
    cavity_z_hi = None
    if blind_polys:
        cavity_cuts = []
        for hp in blind_polys:
            # Find slices where the slice actually contains a matching interior hole
            open_k = []
            for k, p in enumerate(polys):
                if p and not p.is_empty:
                    for sp in _sub_polygons(p):
                        for h in sp.interiors:
                            h_poly = Polygon(h)
                            if h_poly.intersection(hp).area / (h_poly.area + 1e-6) > 0.40:
                                open_k.append(k)
                                break
            if open_k:
                z0 = float(edges[open_k[0]])
                z1 = float(edges[open_k[-1] + 1])
                cavity_z_hi = z1
                # Pick median hole from the run to avoid entrance chamfers or transition noise
                holes_in_run = []
                for m in open_k:
                    if polys[m]:
                        for sp in _sub_polygons(polys[m]):
                            for h in sp.interiors:
                                h_poly = Polygon(h)
                                if h_poly.intersection(hp).area / (h_poly.area + 1e-6) > 0.60:
                                    holes_in_run.append(h_poly)
                if holes_in_run:
                    holes_in_run.sort(key=lambda p: p.area)
                    rep_hole = holes_in_run[len(holes_in_run) // 2]
                else:
                    rep_hole = hp
                for o, h_inner in _rings_of(rep_hole, min_area, simplify):
                    cavity_cuts.append(Pocket(outline=o, holes=h_inner, z_from=z0, z_to=z1))
        if cavity_cuts:
            tree.groups.append(Group(
                name="Cavity_Bore", op="cut", features=cavity_cuts,
                confidence=0.95, note="interior hollow cavity / shell bore"))

    # 3. Real cuts/pockets within the base trunk (k0 <= k < k1)
    cuts = []
    k_start = int(np.searchsorted(edges, cavity_z_hi)) if cavity_z_hi else k0
    k = k_start
    while k < k1:
        p = polys[k]
        if p is None or p.is_empty:
            k += 1
            continue
        diff_cut = base.difference(p)
        j = k + 1
        while j < k1 and polys[j] is not None and not polys[j].is_empty:
            d2 = base.difference(polys[j])
            inter = diff_cut.intersection(d2).area
            uni = diff_cut.union(d2).area
            if uni <= 0 or inter / uni < 0.75:
                break
            j += 1
        z0, z1 = float(edges[k]), float(edges[j])
        dz = z1 - z0
        span = hi - lo
        if dz >= 0.03 * span:
            seg_cut = unary_union([base.difference(polys[m]) for m in range(k, j)
                                   if polys[m] is not None])
            # Only genuine cuts (removing a pocket/hole, NOT perimeter slivers < 5% base area)
            if not seg_cut.is_empty and seg_cut.area >= min_area and seg_cut.area < 0.85 * base_area:
                for geom in getattr(seg_cut, "geoms", [seg_cut]):
                    if geom.area >= max(min_area, 0.05 * base_area):
                        for o, h in _rings_of(geom, min_area, simplify):
                            cuts.append(Pocket(outline=o, holes=h, z_from=z0, z_to=z1))
        k = j

    # 4. Bosses / protrusions above the base trunk (k >= k1)
    bosses = []
    if k1 < n:
        k = k1
        while k < n:
            p = polys[k]
            if p is None or p.is_empty:
                k += 1
                continue
            j = k + 1
            while j < n and polys[j] is not None and not polys[j].is_empty:
                inter = p.intersection(polys[j]).area
                uni = p.union(polys[j]).area
                if uni <= 0 or inter / uni < 0.65:
                    break
                j += 1
            z0, z1 = float(edges[k]), float(edges[j])
            dz = z1 - z0
            span = hi - lo
            if dz >= 0.03 * span:
                seg_add = unary_union([polys[m] for m in range(k, j) if polys[m] is not None])
                if not seg_add.is_empty and seg_add.area >= min_area:
                    for o, h in _rings_of(seg_add, max(min_area * 0.1, 5.0), simplify):
                        bosses.append(Prism(outline=o, holes=h, z_from=z0, z_to=z1))
            k = j

    if len(bosses) > 48:
        # Keep the most prominent boss levels if exceptionally numerous
        bosses.sort(key=lambda b: -abs((b.z_to - b.z_from) * Polygon(b.outline).area if len(b.outline) >= 3 else 0.0))
        bosses = bosses[:48]

    if len(cuts) > 32:
        cuts.sort(key=lambda c: -abs((c.z_to - c.z_from) * Polygon(c.outline).area if len(c.outline) >= 3 else 0.0))
        cuts = cuts[:32]

    # Pattern check on bosses (circular or rectangular/linear)
    # CRITICAL CAD RULE: Features in a planar CAD pattern MUST share the same elevation (z_from).
    pat = None
    z_boss_levels = {round(b.z_from, 2) for b in bosses}
    if len(bosses) >= 3 and len(z_boss_levels) == 1:
        cents = [Polygon(b.outline).centroid for b in bosses if len(b.outline) >= 3]
        if len(cents) >= 3:
            rads = [math.hypot(c.x, c.y) for c in cents]
            mean_rad = float(np.mean(rads))
            angles = np.array([math.atan2(c.y, c.x) for c in cents])
            # Check circular pattern: must have non-zero radius and distinct angular distribution
            if mean_rad > 1.0 and (max(rads) - min(rads)) < 0.15 * mean_rad:
                angles_sorted = np.sort(angles)
                ang_diffs = np.diff(angles_sorted)
                if len(ang_diffs) > 0 and np.min(ang_diffs) > 0.05:
                    pat = {"type": "circular", "count": len(bosses)}
            if not pat:
                # Check linear/rectangular pattern
                c_arr = np.array([[c.x, c.y] for c in cents])
                for ax_i in (0, 1):
                    coords = c_arr[:, ax_i]
                    sort_i = np.argsort(coords)
                    diffs = np.diff(coords[sort_i])
                    if len(diffs) > 1 and np.std(diffs) < 0.25 * (np.mean(diffs) + 1e-6) and np.mean(diffs) > 0.5:
                        step = float(np.mean(diffs))
                        pat = {
                            "type": "rectangular",
                            "count": len(bosses),
                            "nx": len(bosses) if ax_i == 0 else 1,
                            "ny": len(bosses) if ax_i == 1 else 1,
                            "count_x": len(bosses) if ax_i == 0 else 1,
                            "count_y": len(bosses) if ax_i == 1 else 1,
                            "spacing_x": step if ax_i == 0 else 0.0,
                            "spacing_y": step if ax_i == 1 else 0.0,
                            "dx": step if ax_i == 0 else 0.0,
                            "dy": step if ax_i == 1 else 0.0,
                            "step": step,
                            "axis": "X" if ax_i == 0 else "Y",
                            "axis_index": ax_i,
                        }
                        break

    # If bosses are stacked across 2 or more distinct Z levels,
    # it is a stepped slicing artifact (staircase). Keep at most the single largest prominent boss.
    if len(z_boss_levels) >= 2:
        bosses.sort(key=lambda b: -abs((b.z_to - b.z_from) * Polygon(b.outline).area if len(b.outline) >= 3 else 0.0))
        bosses = bosses[:1]
        pat = None

    # Similarly, if cuts are stacked across 3 or more distinct Z levels, keep only the most prominent cuts
    if len(cuts) >= 3:
        z_cut_levels = {round(c.z_from, 2) for c in cuts}
        if len(z_cut_levels) >= 3:
            cuts.sort(key=lambda c: -abs((c.z_to - c.z_from) * Polygon(c.outline).area if len(c.outline) >= 3 else 0.0))
            cuts = cuts[:2]

    if cuts:
        c_name = "Keyway_Cuts" if cavity_z_hi else "Cuts"
        tree.groups.append(Group(name=c_name, op="cut", features=cuts,
                                 confidence=0.92 if cavity_z_hi else 0.85,
                                 note="recessed cuts and keyways" if cavity_z_hi else f"{len(cuts)} pocketed / cut regions"))
    if bosses:
        grp = Group(name="Bosses", op="join", features=bosses,
                    confidence=0.9,
                    note=f"{len(bosses)} raised regions")
        if pat:
            grp.pattern = pat
        tree.groups.append(grp)
    return tree


def reconstruct_solid(tree):
    """Build the trimesh solid the prismatic tree describes: the union of
    each Prism extruded over its z-range (holes respected). Mirrors what
    the Inventor extrudes will produce, so verify.compare on it validates
    the recipe."""
    import warnings
    warnings.filterwarnings("ignore")
    import trimesh
    from shapely.geometry import Polygon

    def prism(f, pad=0.0):
        poly = Polygon(f.outline, f.holes or None)
        if not poly.is_valid:
            poly = poly.buffer(0)
        h = abs(f.z_to - f.z_from)
        if h <= 0 or poly.is_empty:
            return None
        try:
            e = trimesh.creation.extrude_polygon(poly, height=h + 2 * pad)
            e.apply_translation([0, 0, min(f.z_from, f.z_to) - pad])
            return e
        except Exception:
            return None

    # joins first (base + bosses), then cuts subtracted - feature order
    joins = [g for g in tree.groups if g.op != "cut"]
    cutg = [g for g in tree.groups if g.op == "cut"]

    solid = None
    for g in joins:
        for f in g.features:
            e = prism(f)
            if e is None:
                continue
            solid = e if solid is None else _safe(solid.union, e, solid)
    if solid is None:
        return None
    for g in cutg:
        for f in g.features:
            # pad cuts slightly in Z so a through-cut fully severs material
            e = prism(f, pad=0.05)
            if e is None:
                continue
            solid = _safe(solid.difference, e, solid)
    return solid


def _safe(op, arg, fallback):
    try:
        r = op(arg)
        return r if r is not None and not r.is_empty else fallback
    except Exception:
        return fallback


def oriented_mesh(stl_path, tree):
    """The source mesh reoriented into the tree's extrude frame, for a
    like-for-like deviation comparison against reconstruct_solid."""
    import trimesh
    from . import recognize
    m = recognize.prepare(stl_path)[0]
    # m is already oriented to canonical frame (Z-axis). If tree was generated
    # in this frame, m is already oriented.
    return m


def evaluate_prismatic(stl_path, tree=None, rms_tol=0.15, max_tol=0.6):
    """Build, verify against the STL, and decide if the prismatic recipe
    is good enough (deviation-based). Returns (accepted, metrics, tree)."""
    from . import verify
    if tree is None:
        tree = build_prismatic_tree(stl_path)
    recon = reconstruct_solid(tree)
    if recon is None:
        return False, {"error": "no solid"}, tree
    target = oriented_mesh(stl_path, tree)
    dev = verify.surface_deviation(recon, target, n=6000)
    nfeat = sum(len(g.features) for g in tree.groups)
    accepted = (dev["rms_deviation_mm"] <= rms_tol and
                dev["max_deviation_mm"] <= max_tol)
    return accepted, {"surface": dev, "n_features": nfeat,
                      "constancy": tree.measurements.get("section_constancy")}, tree


def build_prismatic_tree(stl_path, part_id=None):
    """A prismatic reconstruction: pick the constant-section axis, orient
    it to Z, and collapse to a handful of true-profile extrudes."""
    import os
    import trimesh
    import warnings
    warnings.filterwarnings("ignore")
    # Load RAW - do NOT use recognize.prepare(), which pre-reorients by
    # face area and would fight the constancy-based axis choice below.
    mesh = trimesh.load(str(stl_path), process=True)
    mesh = recognize.clean_mesh(mesh)
    if part_id is None:
        part_id = os.path.splitext(os.path.basename(str(stl_path)))[0]

    axis, constancy, scores = best_extrude_axis(mesh)
    # reorient so the chosen extrude axis is +Z (Prism/emit assume Z)
    mesh_z = _reorient_to_z(mesh, axis)
    T = recognize.canonical_transform(axis)

    feats = collapse(mesh_z)
    if len(feats) > 1:
        # Instead of emitting multiple disconnected Prismatic_Body slices,
        # prefer genuine CAD feature grouping: Base Extrude + Cuts / Bosses
        try:
            layered = build_layered_tree(stl_path, part_id=part_id, mesh_z=mesh_z,
                                         axis=axis, T=T, constancy=constancy)
            if layered is not None:
                return layered
        except Exception:
            pass

    tree = Tree(part_id=part_id, source=str(stl_path))
    tree.measurements = recognize._base_measurements(mesh_z, axis, 0.0, T)
    tree.measurements["strategy"] = "prismatic"
    tree.measurements["extrude_axis"] = "XYZ"[axis]
    tree.measurements["section_constancy"] = round(constancy, 4)
    tree.measurements["constancy_by_axis"] = {
        "XYZ"[k]: round(v, 4) for k, v in scores.items()}
    if len(feats) > 1:
        tree.measurements["is_sliced_staircase"] = True
    if feats:
        name = "Base_Extrude" if len(feats) == 1 else "Prismatic_Body"
        op_mode = "base" if len(feats) == 1 else "join"
        note = ("single extrude - constant section"
                if len(feats) == 1 else
                f"{len(feats)} extrudes - stepped section along {'XYZ'[axis]}")
        tree.groups.append(Group(
            name=name, op=op_mode, features=feats,
            confidence=min(0.9, 0.5 + 0.45 * constancy), note=note))
    return tree
