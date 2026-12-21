"""
shelled.py
====================================================================
Hollow parts as ONE extrusion plus a shell, the way they were made.

WHY

`Shell` appears in 85 of the corpus's 414 ground-truth trees - 21% of
parts - and the recogniser has never been able to express it. `evaluate`
treats a shell as advisory and never hollows anything, so a shell stated
separately cannot affect the score, and the reconstruction is forced to
carve the cavity out with pockets instead.

model_2335 is the case in full. Its ground truth is solid extrusions
totalling 1 405 805 mm3 shelled down to 93 128 - the shell removes 93.4%
of the material - and carving that with pockets recovered about half:
recon 52 463 against a 93 436 mm3 mesh, a 47% volume error that stood
through every other improvement this session.

THE RECIPE, MEASURED BEFORE IT WAS BUILT

Take the mesh's OUTER silhouette across the whole height, extrude it the
full height, and shell it at the measured wall:

    outer XY silhouette   23 141 mm2
    full-height solid      1 522 071 mm3   (built in Inventor)
    shelled at 1.6 mm        108 599 mm3   against a 92 901 mm3 mesh
                                            -> 16.9% off, against 47%

An earlier attempt at this failed and is worth distinguishing: it built
the outer form from PER-SECTION exteriors, which is a different and much
baggier shape, and scored 0.41. This uses the union of the silhouettes
over the full height - what the designer actually sketched once.
"""

from __future__ import annotations

import numpy as np


#: a part must be at least this hollow before a shell is worth trying
MAX_FILL_RATIO = 0.55

#: candidate open ends, tried and scored
OPEN_FACES = (None, "top", "bottom")


def fill_ratio(mesh, axis=2, n=24):
    """Material volume over the volume of its own silhouette.

    Near 1 the part is solid and a shell explains nothing; low means the
    inside is mostly missing, which is what a shell does.
    """
    from . import prismatic as P
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    mz = P._reorient_to_z(mesh, axis)
    b = mz.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    if hi - lo <= 1e-9:
        return 1.0
    solid = 0.0
    zs = np.linspace(lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo), n)
    dz = (zs[-1] - zs[0]) / max(len(zs) - 1, 1)
    for z in zs:
        p = P._section_poly(mz, float(z))
        if p is None or p.is_empty:
            continue
        outer = unary_union([Polygon(g.exterior)
                             for g in getattr(p, "geoms", [p])])
        solid += float(outer.area) * dz
    return float(mesh.volume) / solid if solid > 0 else 1.0


def silhouette(mesh_z, n=32, simplify=None):
    """The outer profile of the whole part, seen down the axis.

    The union of every section's exterior - the shape a single sketch
    would have to be for one extrusion to contain the part.
    """
    from . import prismatic as P
    from shapely.geometry import Polygon
    from shapely.ops import unary_union

    b = mesh_z.bounds
    lo, hi = float(b[0][2]), float(b[1][2])
    polys = []
    for z in np.linspace(lo + 0.02 * (hi - lo), hi - 0.02 * (hi - lo), n):
        p = P._section_poly(mesh_z, float(z))
        if p is None or p.is_empty:
            continue
        polys.append(unary_union([Polygon(g.exterior)
                                  for g in getattr(p, "geoms", [p])]))
    if not polys:
        return None
    u = unary_union(polys).buffer(0)
    u = max(getattr(u, "geoms", [u]), key=lambda q: q.area)
    if simplify is None:
        simplify = 0.004 * float(max(mesh_z.extents))
    return u.simplify(simplify)


def wall_of(mesh):
    """Wall thickness: the recogniser's ray-cast mode, else 2V/A."""
    try:
        from .recognizers_plastic import (wall_thickness_samples,
                                          dominant_mode)
        d = wall_thickness_samples(mesh, samples=3000)
        mode, share = dominant_mode(d)
        if mode and share >= 0.2:
            return float(mode)
    except Exception:
        pass
    a = float(mesh.area)
    return 2.0 * float(mesh.volume) / a if a > 0 else 0.0


def build_shelled_tree(stl_path, part_id=None, mesh=None, axis=None):
    """One extrusion + a shell, or None when that is not the story.

    The open end is CHOSEN BY MEASUREMENT - closed, open-top and
    open-bottom are each scored and the best kept - because which face
    was opened cannot be read off a mesh, and guessing it wrong costs a
    whole end cap.
    """
    import os
    import trimesh
    import warnings
    warnings.filterwarnings("ignore")
    from .ir import Tree, Group, ShelledPrism
    from . import recognize, prismatic, evaluate

    if mesh is None:
        mesh = trimesh.load(str(stl_path), process=True)
    if part_id is None:
        part_id = os.path.splitext(os.path.basename(str(stl_path)))[0]

    wall = wall_of(mesh)
    if wall <= 0:
        return None

    axes = (axis,) if axis is not None else (0, 1, 2)
    best, best_iou = None, -1.0
    for a in axes:
        try:
            if fill_ratio(mesh, a) > MAX_FILL_RATIO:
                continue
            mz = prismatic._reorient_to_z(mesh, a)
            out = silhouette(mz)
            if out is None or out.is_empty:
                continue
            b = mz.bounds
            lo, hi = float(b[0][2]), float(b[1][2])
            ring = [[round(float(x), 4), round(float(y), 4)]
                    for x, y in out.exterior.coords[:-1]]
            if not (3 <= len(ring) <= 400):
                continue
            holes = [[[round(float(x), 4), round(float(y), 4)]
                      for x, y in r.coords[:-1]] for r in out.interiors]

            T = recognize.canonical_transform(a)
            for face in OPEN_FACES:
                f = ShelledPrism(outline=ring, holes=holes, z_from=lo,
                                 z_to=hi, wall=wall, open_face=face,
                                 axis_index=2)
                t = Tree(part_id=part_id, source=str(stl_path))
                t.measurements = recognize._base_measurements(mz, a, 0.0, T)
                t.measurements["strategy"] = "shelled_box"
                t.measurements["shell_axis"] = "XYZ"[a]
                t.measurements["axis"] = a
                t.measurements["wall_mm"] = round(wall, 3)
                t.measurements["open_face"] = face or "none"
                t.groups.append(Group(
                    name="Shelled_Box", op="base", features=[f],
                    confidence=0.8,
                    note=f"silhouette extruded {hi - lo:.1f} mm, "
                         f"shelled to {wall:.2f} mm"
                         + (f", open {face}" if face else ", closed")))
                iou = evaluate.score_slabs(t, mz, slabs=48,
                                           per_slab=2500).get("iou", 0.0)
                if iou > best_iou:
                    best, best_iou = t, iou
        except Exception:
            continue
    if best is None:
        return None
    best.measurements["shelled_iou"] = round(best_iou, 4)
    return best
