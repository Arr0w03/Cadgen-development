"""
refine.py
====================================================================
The correction loop.

Feature validation says which features are wrong. This tries specific
repairs on those features and KEEPS A REPAIR ONLY IF THE MEASURED
GLOBAL SCORE IMPROVES. Nothing is accepted on the theory that it ought
to help.

Every candidate repair is deterministic and cheap; there is no model
call in here. The loop exists so the system does not stop at the first
imperfect reconstruction, which is the whole point of the iteration
requirement - but "iterate" must not mean "churn", so a pass that
improves nothing ends the loop.
"""

from __future__ import annotations

import copy

import numpy as np

from . import evaluate, feature_validate


MIN_GAIN = 0.002        # ignore changes inside the sampling noise


def _score(tree, mesh, slabs=48, per_slab=2500) -> float:
    m = evaluate.score_slabs(tree, mesh, slabs=slabs, per_slab=per_slab)
    return float(m.get("iou") or 0.0)


def _quick(tree, mesh) -> float:
    """Cheap score for SEARCHING among candidates.

    Full-resolution scoring of every candidate made a single part take
    over a minute. Search cheaply, then confirm the winner properly -
    the same seed is used throughout so two quick scores are comparable
    to each other even though they are noisier in absolute terms.
    """
    return _score(tree, mesh, slabs=24, per_slab=1200)


# --------------------------------------------------------------------
# candidate repairs
# --------------------------------------------------------------------

def _drop_feature(tree, gi, fi):
    """Remove a feature outright.

    The most valuable repair in practice: a mis-recognised cut removes
    material that was never missing, and deleting it is strictly better
    than any amount of adjusting.
    """
    t = copy.deepcopy(tree)
    del t.groups[gi].features[fi]
    if not t.groups[gi].features:
        del t.groups[gi]
    return t


def _snap_z(tree, gi, fi, levels):
    """Snap a pocket/prism's z range onto the part's real levels."""
    t = copy.deepcopy(tree)
    f = t.groups[gi].features[fi]
    if not hasattr(f, "z_from") or levels is None or len(levels) < 2:
        return None
    z0, z1 = min(f.z_from, f.z_to), max(f.z_from, f.z_to)
    n0 = float(min(levels, key=lambda z: abs(z - z0)))
    n1 = float(min(levels, key=lambda z: abs(z - z1)))
    if abs(n0 - n1) < 1e-6 or (abs(n0 - z0) < 1e-9 and abs(n1 - z1) < 1e-9):
        return None
    f.z_from, f.z_to = n0, n1
    return t


def _grow_shrink(tree, gi, fi, factor):
    """Scale a pocket/prism outline about its own centroid."""
    t = copy.deepcopy(tree)
    f = t.groups[gi].features[fi]
    if not getattr(f, "outline", None):
        return None
    pts = np.asarray(f.outline, dtype=float)
    c = pts.mean(axis=0)
    f.outline = [[float(x), float(y)] for x, y in (c + (pts - c) * factor)]
    if getattr(f, "holes", None):
        newh = []
        for h in f.holes:
            hp = np.asarray(h, dtype=float)
            newh.append([[float(x), float(y)]
                         for x, y in (c + (hp - c) * factor)])
        f.holes = newh
    return t


def _resection(tree, mesh, gi, fi):
    """Re-cut a prism's outline from the mesh at its own mid-height.

    The repair the diagnosis actually asks for. A stack layer takes the
    largest section in its run as representative, so where the run
    covers changing geometry the outline is simply the wrong shape -
    the failures show as tens of mm3 MISSING with almost no excess.
    Scaling such an outline cannot fix it; re-measuring can.
    """
    from .recognize import _section, _rings

    t = copy.deepcopy(tree)
    f = t.groups[gi].features[fi]
    if f.kind not in ("prism", "pocket") or not getattr(f, "outline", None):
        return None

    z = (f.z_from + f.z_to) / 2.0
    pl = _section(mesh, z)
    if pl is None or not pl.polygons_full:
        return None

    from shapely.geometry import Polygon
    try:
        cur = Polygon(f.outline)
        if not cur.is_valid:
            cur = cur.buffer(0)
    except Exception:
        return None

    # keep the section region that actually overlaps this feature
    best, best_overlap = None, 0.0
    for poly in pl.polygons_full:
        try:
            ov = poly.intersection(cur).area
        except Exception:
            continue
        if ov > best_overlap:
            best, best_overlap = poly, ov
    if best is None or best_overlap <= 0:
        return None

    simplify = max(0.05, 0.0012 * float(max(mesh.extents[0], mesh.extents[1])))
    rings = _rings(best, min_area=1e-6, simplify=simplify)
    if not rings:
        return None
    outline, holes = rings[0]
    if len(outline) < 3:
        return None
    f.outline, f.holes = outline, holes
    return t


def _tune_sphere(tree, gi, fi, r_factor=1.0, dz=0.0):
    t = copy.deepcopy(tree)
    f = t.groups[gi].features[fi]
    if getattr(f, "radius", None):
        f.radius = round(float(f.radius * r_factor), 3)
    if dz != 0.0 and hasattr(f, "cz"):
        f.cz = round(float(f.cz + dz), 3)
    return t


def _candidates(tree, gi, fi, levels, mesh=None):
    f = tree.groups[gi].features[fi]
    # Never drop base bodies or key decorative/functional 3D primitives like spheres or lofts
    if f.kind not in ("plate", "sphere", "solid_loft", "tilted_tube"):
        yield "drop", _drop_feature(tree, gi, fi)

    if f.kind == "sphere":
        yield "shrink_sphere", _tune_sphere(tree, gi, fi, r_factor=0.92)
        yield "grow_sphere", _tune_sphere(tree, gi, fi, r_factor=1.08)

    # Backflip AI capability: if a Profile_Stack layer is underperforming,
    # test replacing the whole stepped stack with a continuous smooth SolidLoft
    if tree.groups[gi].name.startswith("Profile_Stack") and mesh is not None:
        try:
            from . import loft_engine
            ai = int(getattr(f, "axis_index", 2))
            loft_grp = loft_engine.fit_smooth_loft(mesh, axis=ai)
            if loft_grp is not None:
                t_loft = copy.deepcopy(tree)
                t_loft.groups[gi] = loft_grp
                t_loft.measurements["strategy"] = "solid_loft"
                yield "smooth_loft_upgrade", t_loft
        except Exception:
            pass

    if f.kind == "solid_loft" and mesh is not None:
        try:
            from . import loft_engine
            ai = int(getattr(f, "axis_index", 2))
            alt_grp = loft_engine.fit_smooth_loft(mesh, axis=ai)
            if alt_grp and alt_grp.features:
                t_alt = copy.deepcopy(tree)
                t_alt.groups[gi].features[fi] = alt_grp.features[0]
                yield "re-keyframe_loft", t_alt
        except Exception:
            pass

    if f.kind in ("pocket", "prism"):
        if mesh is not None:
            yield "resection", _resection(tree, mesh, gi, fi)
        yield "snap_z", _snap_z(tree, gi, fi, levels)
        yield "shrink", _grow_shrink(tree, gi, fi, 0.94)
        yield "grow", _grow_shrink(tree, gi, fi, 1.06)


# --------------------------------------------------------------------
# loop
# --------------------------------------------------------------------

def refine(tree, mesh, target_iou: float = 0.95, max_passes: int = 3,
           max_repairs: int = 8, verbose: bool = False) -> dict:
    """Validate, repair the worst features, keep only real gains."""
    from .recognize import _z_levels

    try:
        levels = [z for z, _ in _z_levels(mesh, min_area=10.0)]
    except Exception:
        levels = []

    best = copy.deepcopy(tree)
    start_iou = _score(best, mesh)
    log: list[dict] = []

    for p in range(max_passes):
        if start_iou >= target_iou and not log:
            break

        records = feature_validate.validate_tree(best, mesh)
        failing = [r for r in records
                   if r["status"] == "FAIL" and r["check"] == "geometric"]
        # worst first, and only features that actually cost us volume
        failing.sort(key=lambda r: (r.get("iou") if r.get("iou") is not None
                                    else 1.0))
        if not failing:
            break

        improved = False
        for r in failing[:max_repairs]:
            gi = next((i for i, g in enumerate(best.groups)
                       if g.name == r["group"]), None)
            if gi is None or r["index"] >= len(best.groups[gi].features):
                continue

            f = best.groups[gi].features[r["index"]]
            box = feature_validate.feature_bounds(f)
            if box is None:
                continue
            box = feature_validate._clip(box, mesh.bounds)

            # Judge a repair WHERE IT ACTS. Comparing whole-model IoU
            # cannot see a single feature: the gains here are 0.002-0.01
            # and the global sampling noise is about 0.01, so real fixes
            # and noise are indistinguishable. The local box is small,
            # so it can be sampled densely and cheaply.
            base_local = feature_validate.local_score(
                best, mesh, box, slabs=14, per_slab=2200)
            b_iou = base_local.get("iou")
            if b_iou is None:
                continue

            best_label, best_cand, best_local = None, None, b_iou
            for label, cand in _candidates(best, gi, r["index"], levels, mesh):
                if cand is None:
                    continue
                res = feature_validate.local_score(
                    cand, mesh, box, slabs=14, per_slab=2200)
                iou = res.get("iou")
                if iou is not None and iou > best_local + 0.02:
                    best_label, best_cand, best_local = label, cand, iou

            if best_cand is not None:
                log.append({"pass": p, "group": r["group"],
                            "index": r["index"], "kind": r["kind"],
                            "repair": best_label,
                            "local_from": round(b_iou, 4),
                            "local_to": round(best_local, 4)})
                if verbose:
                    print(f"    {best_label:7s} {r['group']}[{r['index']}] "
                          f"local {b_iou:.4f} -> {best_local:.4f}")
                best = best_cand
                improved = True

        if not improved:
            break

    # Confirm at full resolution. A gain found with the cheap score has
    # to survive a proper measurement, otherwise we would be reporting
    # sampling noise as an improvement.
    final_iou = _score(best, mesh) if log else start_iou
    if log and final_iou < start_iou:
        return {"tree": tree, "start_iou": round(start_iou, 5),
                "final_iou": round(start_iou, 5), "gain": 0.0,
                "repairs": [], "passes": 0,
                "note": "repairs rejected: no gain at full resolution"}

    return {
        "tree": best,
        "start_iou": round(start_iou, 5),
        "final_iou": round(final_iou, 5),
        "gain": round(final_iou - start_iou, 5),
        "repairs": log,
        "passes": len(log),
    }
