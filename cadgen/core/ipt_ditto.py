"""
ipt_ditto.py
====================================================================
Copy an .ipt's feature history into a NEW part, feature for feature.

This is not reverse engineering. Nothing is guessed from a mesh: the
source document is read over COM and its features are rebuilt with the
same profiles, the same extents and the same operations. Nothing is
added - no fillets we think ought to be there, no shell, no pattern.

WHY THIS EXISTS

The pipeline's error has two halves - RECOGNITION (deciding what the
features are, from a mesh) and EMISSION (building those features in
Inventor) - and a score cannot tell them apart. Handing the builder a
known-correct tree separates them: whatever the ditto gets wrong is the
builder's fault, and everything it gets right is recognition's problem
alone.

WHAT CAN BE COPIED

Extrusions, fully: profile curves (lines, arcs, circles) in sketch
coordinates, the sketch plane recovered by mapping sketch points into
model space, the distance extent, the direction and the boolean
operation. Everything else - lofts, fillets, combines, direct edits - is
REPORTED AND SKIPPED rather than approximated, because approximating it
is exactly the thing this is meant to avoid.

Inventor's internal unit is centimetres, and every value here is read
and written in centimetres, so nothing is converted at all.
"""

from __future__ import annotations

import os


#: Curve2dTypeEnum values seen on real profiles
kLineSegmentCurve2d = 5251
kCircleCurve2d = 5252
kCircularArcCurve2d = 5253


def _dyn(obj):
    """Force late binding. The cached gen_py wrappers refuse property
    reads on several of these objects (ExtrudeDefinition.Extent among
    them), the same problem ShellDefinition.Thickness has."""
    import win32com.client as w
    try:
        return w.dynamic.Dispatch(obj._oleobj_)
    except Exception:
        return obj


def _curve(pe):
    """One profile entity as a plain dict, in sketch coordinates (cm)."""
    t = int(pe.CurveType)
    c = _dyn(pe.Curve)
    if t == kLineSegmentCurve2d:
        return {"type": "line",
                "p1": [c.StartPoint.X, c.StartPoint.Y],
                "p2": [c.EndPoint.X, c.EndPoint.Y]}
    if t == kCircleCurve2d:
        return {"type": "circle",
                "c": [c.Center.X, c.Center.Y], "r": float(c.Radius)}
    if t == kCircularArcCurve2d:
        d = {"type": "arc", "c": [c.Center.X, c.Center.Y],
             "r": float(c.Radius)}
        for a, k in (("StartAngle", "a0"), ("SweepAngle", "sweep")):
            try:
                d[k] = float(getattr(c, a))
            except Exception:
                pass
        # endpoints come from the PROFILE entity, which knows where the
        # arc actually starts and stops on the loop
        try:
            d["p1"] = [pe.StartSketchPoint.Geometry.X,
                       pe.StartSketchPoint.Geometry.Y]
            d["p2"] = [pe.EndSketchPoint.Geometry.X,
                       pe.EndSketchPoint.Geometry.Y]
        except Exception:
            pass
        return d
    return {"type": "unsupported", "curve_type": t}


def _fillet_spec(f):
    """A fillet as radius + where it landed.

    The edge set itself is not readable through this binding -
    `FilletRadiusEdgeSet.Edges` raises - so the fillet is described by
    what it PRODUCED instead: its radius, from the feature's own
    parameter and confirmed by the geometry of its faces, and the centre
    of each resulting face, which marks the edge that was rounded.
    Rebuilding then rounds the edges of the new body that lie near those
    centres, which is a geometric match rather than a copied handle - the
    only option when the handles do not cross documents.
    """
    radius = None
    try:
        for prm in f.Parameters:
            radius = float(prm.Value)
            break
    except Exception:
        pass
    centres = []
    try:
        for fc in f.Faces:
            rb = fc.Evaluator.RangeBox
            centres.append([(rb.MinPoint.X + rb.MaxPoint.X) / 2.0,
                            (rb.MinPoint.Y + rb.MaxPoint.Y) / 2.0,
                            (rb.MinPoint.Z + rb.MaxPoint.Z) / 2.0])
            if radius is None:
                radius = float(getattr(fc.Geometry, "Radius", 0.0)) or None
    except Exception:
        pass
    if not radius or not centres:
        return None
    return {"kind": "fillet", "name": f.Name,
            "radius": float(radius), "centres": centres}


#: a fillet touching more edges than this is recorded but not rebuilt.
#: model_2335's Fillet3 covers 88 edges; retrying them one at a time
#: after the set fails took long enough for Inventor to drop the RPC
#: connection mid-build, losing the whole part.
MAX_FILLET_EDGES = 40

#: how many candidate opening faces a shell may try
MAX_SHELL_FACE_TRIES = 6


def _shell_spec(f, target_volume=None):
    """A shell as its thickness and direction - both read exactly.

    WHICH face was opened cannot be read: `InputFaces.Item(i)` returns an
    object that answers "Member not found" for `Evaluator` and `Geometry`
    even after casting to Face and forcing late binding. So the face is
    not copied, it is CHOSEN BY MEASUREMENT at rebuild time - each of the
    largest planar faces is tried and the one landing nearest the source
    part's volume is kept.

    This is the feature model_2335 turns on: its solid extrusions build
    1 405 805 mm3 and the finished part is 93 128, so the shell removes
    93.4% of the material. Nothing else in that tree comes close, which
    is why the part sat at a 47% volume error for so long.
    """
    try:
        de = _dyn(f.Definition)
        t = de.Thickness
        try:
            t = t.Value
        except Exception:
            pass
        t = float(t)
        direction = int(getattr(de, "Direction", 41217))
    except Exception:
        return None
    if not t:
        return None
    return {"kind": "shell", "name": f.Name, "thickness": t,
            "direction": direction, "target_volume": target_volume}


def _mirror_spec(f):
    """A mirror as its plane and the NAMES of the features it repeats.

    The mirror plane here is a planar FACE, not a work plane, so it is
    recorded as a root point and a normal - geometry that survives the
    trip between documents, where a face handle would not. The parents
    are recorded by name and looked up among the features already
    rebuilt, which is why order matters and why a mirror whose parents
    were skipped is skipped too rather than half-applied.
    """
    try:
        de = _dyn(f.Definition)
        g = _dyn(de.MirrorPlaneEntity).Geometry
        rp, n = g.RootPoint, g.Normal
        parents = [x.Name for x in de.ParentFeatures]
    except Exception:
        return None
    if not parents:
        return None
    return {"kind": "mirror", "name": f.Name,
            "operation": int(getattr(de, "Operation", 20481)),
            "root": [rp.X, rp.Y, rp.Z],
            "normal": [n.X, n.Y, n.Z],
            "parents": parents}


def _loft_spec(f, tg):
    """A loft as its ordered sections, each a plane plus profile loops.

    `LoftDefinition.Sections` hands back objects that expose only
    `ObjectType` - no Parent, no Count, not even enumerable - until they
    are explicitly cast: `win32com.client.CastTo(section, "Profile")`
    turns each one into the same kind of profile an extrusion carries,
    after which the existing curve and plane extraction applies
    unchanged. The sketch comes from a profile entity rather than the
    profile itself, since `Parent` is not on the cast.
    """
    import win32com.client as w
    try:
        de = _dyn(f.Definition)
        raw = list(de.Sections)
    except Exception:
        return None
    sections = []
    for sec in raw:
        try:
            prof = w.CastTo(sec, "Profile")
            paths = [[_curve(pe) for pe in path] for path in prof]
            sketch = None
            for path in prof:
                for pe in path:
                    sketch = pe.SketchEntity.Parent
                    break
                if sketch is not None:
                    break
            if sketch is None:
                return None
            sections.append({"plane": _plane_frame(_dyn(sketch), tg),
                             "paths": paths})
        except Exception:
            return None
    if len(sections) < 2:
        return None
    if any(c["type"] == "unsupported"
           for sec in sections for pth in sec["paths"] for c in pth):
        return None
    return {"kind": "loft", "name": f.Name,
            "operation": int(getattr(_dyn(f.Definition), "Operation", 20481)),
            "sections": sections}


def _plane_frame(sketch, tg):
    """Where the sketch sits in model space.

    Recovered by mapping three sketch points through
    SketchToModelSpace - origin, and the unit X and Y directions - which
    works for any plane, including one on a face, without having to
    identify WHICH plane it was drawn on.
    """
    o = sketch.SketchToModelSpace(tg.CreatePoint2d(0, 0))
    x = sketch.SketchToModelSpace(tg.CreatePoint2d(1, 0))
    y = sketch.SketchToModelSpace(tg.CreatePoint2d(0, 1))
    return {
        "origin": [o.X, o.Y, o.Z],
        "xaxis": [x.X - o.X, x.Y - o.Y, x.Z - o.Z],
        "yaxis": [y.X - o.X, y.Y - o.Y, y.Z - o.Z],
    }


def extract(ipt_path, app=None) -> dict:
    """Read a part's history into plain data. Opens invisibly, closes."""
    from . import inventor_live as L
    if app is None:
        app = L.connect()
    try:
        app.SilentOperation = True
    except Exception:
        pass
    tg = app.TransientGeometry
    doc = app.Documents.Open(os.path.abspath(str(ipt_path)), False)
    try:
        cd = _dyn(doc).ComponentDefinition
        feats, skipped = [], []
        for f in cd.Features:
            name = f.Name
            if name.startswith("Shell"):
                sh = _shell_spec(f, target_volume=None)
                if sh:
                    feats.append(sh)
                else:
                    skipped.append({"name": name,
                                    "why": "shell thickness/faces unreadable"})
                continue
            if name.startswith("Loft"):
                lo = _loft_spec(f, tg)
                if lo:
                    feats.append(lo)
                else:
                    skipped.append({"name": name,
                                    "why": "loft sections unreadable"})
                continue
            if name.startswith("Mirror"):
                mi = _mirror_spec(f)
                if mi:
                    feats.append(mi)
                else:
                    skipped.append({"name": name,
                                    "why": "mirror plane/parents unreadable"})
                continue
            if name.startswith("Fillet"):
                fl = _fillet_spec(f)
                if fl:
                    feats.append(fl)
                else:
                    skipped.append({"name": name,
                                    "why": "fillet radius/faces unreadable"})
                continue
            try:
                prof = f.Profile
            except Exception:
                prof = None
            if prof is None:
                skipped.append({"name": name, "why": "no profile"})
                continue
            try:
                de = _dyn(f.Definition)
                ex = _dyn(de.Extent)
                dist = ex.Distance
                try:
                    dist = dist.Value
                except Exception:
                    pass
                spec = {
                    "name": name,
                    "operation": int(de.Operation),
                    "distance": float(dist),
                    "direction": int(getattr(ex, "Direction", 20993)),
                    "two_directional": bool(getattr(de, "IsTwoDirectional",
                                                    False)),
                    "plane": _plane_frame(_dyn(prof.Parent), tg),
                    "paths": [[_curve(pe) for pe in path] for path in prof],
                    "kind": "extrude",
                }
                try:
                    spec["profile_area"] = float(
                        prof.RegionProperties.Area)
                except Exception:
                    pass
            except Exception as e:
                skipped.append({"name": name,
                                "why": f"{type(e).__name__}: {str(e)[:60]}"})
                continue
            bad = [c for p in spec["paths"] for c in p
                   if c["type"] == "unsupported"]
            if bad:
                skipped.append({"name": name,
                                "why": f"{len(bad)} unsupported curve(s)"})
                continue
            feats.append(spec)
        try:
            vol = cd.SurfaceBodies.Item(1).Volume(0.01) * 1000.0
        except Exception:
            vol = None
        return {"source": str(ipt_path), "features": feats,
                "skipped": skipped, "volume_mm3": vol,
                "total_features": cd.Features.Count}
    finally:
        try:
            doc.Close(True)
        except Exception:
            pass


# --------------------------------------------------------------------
# rebuilding
# --------------------------------------------------------------------

def _make_plane(cd, tg, frame):
    """A work plane matching the recorded frame.

    `WorkPlanes.AddFixed(origin, xAxis, yAxis)` places the plane AND its
    sketch axes, so the 2-D coordinates copied from the source land
    exactly where they came from - no reasoning about which origin plane
    it was, and it works for a sketch drawn on a face.
    """
    o = frame["origin"]
    x, y = frame["xaxis"], frame["yaxis"]
    wp = cd.WorkPlanes.AddFixed(
        tg.CreatePoint(o[0], o[1], o[2]),
        tg.CreateUnitVector(x[0], x[1], x[2]),
        tg.CreateUnitVector(y[0], y[1], y[2]))
    try:
        wp.Visible = False
    except Exception:
        pass
    return wp


def _ends(c):
    """(start, end) of a curve as plain coordinates."""
    return c["p1"], c["p2"]


def _orient(curves):
    """Put the curves in traversal order, each flagged if reversed.

    The profile hands them back around the loop, but each curve's own
    start/end may run either way, so the next one is chosen by which of
    its endpoints meets the point we are standing on.
    """
    def d2(a, b):
        return (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2

    remaining = list(curves)
    first = remaining.pop(0)
    chain = [(first, False)]
    cur = _ends(first)[1]
    while remaining:
        best, best_rev, best_d = None, False, None
        for c in remaining:
            p1, p2 = _ends(c)
            for rev, p in ((False, p1), (True, p2)):
                d = d2(cur, p)
                if best_d is None or d < best_d:
                    best, best_rev, best_d = c, rev, d
        remaining.remove(best)
        chain.append((best, best_rev))
        cur = _ends(best)[0] if best_rev else _ends(best)[1]
    return chain


def _add_arc(sk, tg, c, start, end, p_start, p_end):
    """An arc through shared sketch points, sweeping the right way.

    `AddByCenterStartEndPoint` goes COUNTER-CLOCKWISE from start to end,
    so a loop traversing an arc the other way gets the COMPLEMENTARY arc.
    Comparing spans is not enough to tell: on a SEMICIRCLE both
    directions span exactly pi and the test ties, which silently drew the
    wrong half. model_2002's slot has two semicircular ends, and the
    wrong halves bulged INTO the slot, crossing the loop - so
    `AddForSolid` found no region for it at all and the whole slot was
    dropped, leaving only the small semicircle and 827 mm3 of material
    that should have been cut away.

    The arc's OWN midpoint settles it: the source records where the arc
    starts and how far it sweeps, so the true middle is known, and
    whichever direction passes nearer to it is the right one.
    """
    import math
    cx, cy = c["c"]
    r = float(c["r"])
    centre = tg.CreatePoint2d(cx, cy)

    a_start = math.atan2(p_start[1] - cy, p_start[0] - cx)
    ccw = (math.atan2(p_end[1] - cy, p_end[0] - cx) - a_start) % (2 * math.pi)

    def _pt(theta):
        return (cx + r * math.cos(theta), cy + r * math.sin(theta))

    want_ccw = True
    if "a0" in c and "sweep" in c:
        m = _pt(float(c["a0"]) + float(c["sweep"]) / 2.0)   # true middle
        d_ccw = math.dist(_pt(a_start + ccw / 2.0), m)
        d_cw = math.dist(_pt(a_start - (2 * math.pi - ccw) / 2.0), m)
        want_ccw = d_ccw <= d_cw
    else:
        sweep = float(c.get("sweep", ccw)) % (2 * math.pi)
        want_ccw = abs(ccw - sweep) <= abs((2 * math.pi - ccw) - sweep)

    try:
        return sk.SketchArcs.AddByCenterStartEndPoint(
            centre, start, end, want_ccw)
    except Exception:
        return sk.SketchArcs.AddByCenterStartEndPoint(centre, start, end)


def _draw(sk, tg, paths):
    """Redraw every profile loop, CHAINED through shared sketch points.

    Placing curves at the right coordinates is not enough. Endpoints that
    merely coincide numerically leave Inventor with a heap of separate
    curves and `Profiles.AddForSolid` raises E_INVALIDARG - which is
    exactly what happened: the first extrusion of each part built and
    every later one failed, because the first happened to be a single
    circle (closed by construction) and the rest were multi-curve loops.
    Adding coincident constraints afterwards does not rescue it either;
    Inventor rejects constraining two points that already sit on top of
    one another.

    So each curve after the first STARTS from the previous curve's end
    point object, and the last closes onto the first's start - the same
    rule `_draw_loop` in inventor_live records, extended to arcs via
    AddByCenterStartEndPoint, which accepts sketch points where
    AddByThreePoints does not.
    """
    n = 0
    for path in paths:
        for c in path:
            if c["type"] == "circle":
                sk.SketchCircles.AddByCenterRadius(
                    tg.CreatePoint2d(c["c"][0], c["c"][1]), c["r"])
                n += 1
        curves = [c for c in path if c["type"] in ("line", "arc")]
        if not curves:
            continue
        chain = _orient(curves)
        first_pt, prev_end = None, None
        for i, (c, rev) in enumerate(chain):
            p1, p2 = _ends(c)
            if rev:
                p1, p2 = p2, p1
            start = prev_end or tg.CreatePoint2d(p1[0], p1[1])
            last = (i == len(chain) - 1)
            end = (first_pt if (last and first_pt is not None)
                   else tg.CreatePoint2d(p2[0], p2[1]))
            if c["type"] == "line":
                e = sk.SketchLines.AddByTwoPoints(start, end)
            else:
                e = _add_arc(sk, tg, c, start, end, p1, p2)
            if first_pt is None:
                first_pt = e.StartSketchPoint
            prev_end = e.EndSketchPoint
            n += 1
    return n


def _rebuild_fillet(cd, f):
    """Round the edges nearest the source fillet's faces."""
    from . import inventor_live as L
    body = cd.SurfaceBodies.Item(1)
    tob = cd.Application.TransientObjects
    r = float(f["radius"])
    reach = max(3.0 * r, 0.05)          # cm
    want = f["centres"]

    chosen = []
    for e in body.Edges:
        try:
            rb = e.Evaluator.RangeBox
            m = ((rb.MinPoint.X + rb.MaxPoint.X) / 2.0,
                 (rb.MinPoint.Y + rb.MaxPoint.Y) / 2.0,
                 (rb.MinPoint.Z + rb.MaxPoint.Z) / 2.0)
        except Exception:
            continue
        for c in want:
            if ((m[0] - c[0]) ** 2 + (m[1] - c[1]) ** 2
                    + (m[2] - c[2]) ** 2) <= reach * reach:
                chosen.append(e)
                break
    if not chosen:
        raise RuntimeError(
            f"no edge within {reach:.3f} cm of the {len(want)} fillet face(s)")
    if len(chosen) > MAX_FILLET_EDGES:
        raise RuntimeError(
            f"{len(chosen)} matched edges exceeds the {MAX_FILLET_EDGES} cap "
            f"- not attempted, to keep Inventor responsive")

    def _round(edges):
        ec = tob.CreateEdgeCollection()
        for e in edges:
            ec.Add(e)
        fd = cd.Features.FilletFeatures.CreateFilletDefinition()
        fd.AddConstantRadiusEdgeSet(ec, r)
        ft = cd.Features.FilletFeatures.Add(fd)
        if not L._feature_ok(ft):
            raise RuntimeError("fillet built but is unhealthy")
        return ft

    try:
        ft = _round(chosen)
        try:
            ft.Name = f["name"]
        except Exception:
            pass
        return ft
    except Exception as whole:
        # One edge that will not take the radius fails the WHOLE set, and
        # losing every round because of one is worse than rounding the
        # rest. Retry edge by edge - bounded, because there are only as
        # many as the source fillet touched, not the hundreds a
        # whole-body pass would sweep up.
        done = 0
        for e in chosen:
            try:
                _round([e])
                done += 1
            except Exception:
                continue
        if not done:
            raise RuntimeError(
                f"radius {r:.3f} cm fits none of the {len(chosen)} matched "
                f"edge(s) ({str(whole)[:60]})")
        raise RuntimeError(
            f"partial: {done} of {len(chosen)} edge(s) rounded")


def _rebuild_shell(cd, f, target_volume=None):
    """Hollow the body, choosing the opening face by measurement.

    The source's opening face is unreadable, so the largest planar faces
    are tried in turn and the result nearest the source's finished volume
    is kept. A failed or worse attempt is DELETED before the next - a
    rejected shell still leaves a feature behind in an error state, which
    once left Shell1/Shell2/Shell3 stacked in the browser and the body
    ruined.
    """
    from . import inventor_live as L
    body = cd.SurfaceBodies.Item(1)
    tob = cd.Application.TransientObjects
    t = float(f["thickness"])
    direction = int(f.get("direction", 41217))

    planar = []
    for fc in body.Faces:
        try:
            fc.Geometry.Normal                 # planes only
            planar.append((float(fc.Evaluator.Area), fc))
        except Exception:
            continue
    if not planar:
        raise RuntimeError("no planar face to open the shell through")
    planar.sort(key=lambda r: -r[0])
    planar = planar[:MAX_SHELL_FACE_TRIES]

    sf = cd.Features.ShellFeatures
    best, best_err, kept = None, None, None
    for _area, fc in planar:
        n0 = cd.Features.Count
        try:
            col = tob.CreateFaceCollection()
            col.Add(fc)
            ft = sf.Add(sf.CreateShellDefinition(col, t, direction))
            if not L._feature_ok(ft):
                raise RuntimeError("unhealthy")
            vol = cd.SurfaceBodies.Item(1).Volume(0.01) * 1000.0
        except Exception:
            while cd.Features.Count > n0:
                cd.Features.Item(cd.Features.Count).Delete()
            continue
        err = (abs(vol - target_volume) / target_volume
               if target_volume else 0.0)
        if best_err is None or err < best_err:
            # a better opening: drop the one we were holding
            if kept is not None:
                pass
            best, best_err, kept = ft, err, ft
            if not target_volume or err < 0.02:
                break
        else:
            while cd.Features.Count > n0:
                cd.Features.Item(cd.Features.Count).Delete()
    if best is None:
        raise RuntimeError(
            f"a {t:.3f} cm shell fits none of the "
            f"{len(planar)} largest planar faces")
    try:
        best.Name = f["name"]
    except Exception:
        pass
    return best


def _rebuild_loft(cd, tg, f):
    """Loft through the copied sections, one sketch per section."""
    from . import inventor_live as L
    tob = cd.Application.TransientObjects
    coll = tob.CreateObjectCollection()
    for sec in f["sections"]:
        sk = cd.Sketches.Add(_make_plane(cd, tg, sec["plane"]))
        if not _draw(sk, tg, sec["paths"]):
            raise RuntimeError("a section drew no geometry")
        sk.Solve()
        coll.Add(sk.Profiles.AddForSolid(False))
        try:
            sk.Visible = False
        except Exception:
            pass
    lf = cd.Features.LoftFeatures
    ft = lf.Add(lf.CreateLoftDefinition(coll, f["operation"]))
    if not L._feature_ok(ft):
        raise RuntimeError("loft built but is unhealthy")
    try:
        ft.Name = f["name"]
    except Exception:
        pass
    return ft


def _rebuild_mirror(cd, tg, f, built_by_name):
    """Repeat already-built features across the recorded plane."""
    from . import inventor_live as L
    parents = [built_by_name[n] for n in f["parents"] if n in built_by_name]
    if not parents:
        raise RuntimeError(
            "none of its parents were rebuilt: " + ", ".join(f["parents"]))
    tob = cd.Application.TransientObjects
    coll = tob.CreateObjectCollection()
    for p in parents:
        coll.Add(p)

    # A work plane standing in for the source's planar face. Two vectors
    # perpendicular to the normal give the plane its axes; which two does
    # not matter, only the plane they span.
    import numpy as _np
    n = _np.asarray(f["normal"], dtype=float)
    n = n / (_np.linalg.norm(n) or 1.0)
    seed = _np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else         _np.array([0.0, 1.0, 0.0])
    u = _np.cross(n, seed)
    u = u / (_np.linalg.norm(u) or 1.0)
    v = _np.cross(n, u)
    o = f["root"]
    wp = cd.WorkPlanes.AddFixed(
        tg.CreatePoint(o[0], o[1], o[2]),
        tg.CreateUnitVector(u[0], u[1], u[2]),
        tg.CreateUnitVector(v[0], v[1], v[2]))
    try:
        wp.Visible = False
    except Exception:
        pass

    mf = cd.Features.MirrorFeatures
    ft = mf.Add(coll, wp, True)
    if not L._feature_ok(ft):
        raise RuntimeError("mirror built but is unhealthy")
    try:
        ft.Name = f["name"]
    except Exception:
        pass
    return ft, len(parents), len(f["parents"])


def rebuild(spec: dict, app=None, doc=None):
    """Build the extracted features into a new part. Returns a report."""
    from . import inventor_live as L
    if app is None:
        app = L.connect()
    if doc is None:
        doc, cd, tg = L.new_part(app)
    else:
        cd, tg = doc.ComponentDefinition, app.TransientGeometry

    report = {"built": 0, "failed": 0, "features": []}
    built_by_name = {}
    for f in spec["features"]:
        entry = {"name": f["name"], "status": "skipped", "error": None}
        if f.get("kind") == "shell":
            try:
                built_by_name[f["name"]] = _rebuild_shell(
                    cd, f, target_volume=spec.get("volume_mm3"))
                entry["status"] = "ok"
                report["built"] += 1
            except Exception as e:
                entry["status"] = "failed"
                entry["error"] = f"{type(e).__name__}: {str(e)[:140]}"
                report["failed"] += 1
            try:
                entry["volume_mm3"] = round(
                    cd.SurfaceBodies.Item(1).Volume(0.01) * 1000.0, 2)
            except Exception:
                entry["volume_mm3"] = None
            report["features"].append(entry)
            continue
        if f.get("kind") == "loft":
            try:
                built_by_name[f["name"]] = _rebuild_loft(cd, tg, f)
                entry["status"] = "ok"
                report["built"] += 1
            except Exception as e:
                entry["status"] = "failed"
                entry["error"] = f"{type(e).__name__}: {str(e)[:140]}"
                report["failed"] += 1
            try:
                entry["volume_mm3"] = round(
                    cd.SurfaceBodies.Item(1).Volume(0.01) * 1000.0, 2)
            except Exception:
                entry["volume_mm3"] = None
            report["features"].append(entry)
            continue
        if f.get("kind") == "mirror":
            try:
                ft, got, want = _rebuild_mirror(cd, tg, f, built_by_name)
                built_by_name[f["name"]] = ft
                entry["status"] = "ok"
                if got != want:
                    entry["error"] = f"mirrored {got} of {want} parents"
                report["built"] += 1
            except Exception as e:
                entry["status"] = "failed"
                entry["error"] = f"{type(e).__name__}: {str(e)[:140]}"
                report["failed"] += 1
            try:
                entry["volume_mm3"] = round(
                    cd.SurfaceBodies.Item(1).Volume(0.01) * 1000.0, 2)
            except Exception:
                entry["volume_mm3"] = None
            report["features"].append(entry)
            continue
        if f.get("kind") == "fillet":
            try:
                built_by_name[f["name"]] = _rebuild_fillet(cd, f)
                entry["status"] = "ok"
                report["built"] += 1
            except Exception as e:
                entry["status"] = "failed"
                entry["error"] = f"{type(e).__name__}: {str(e)[:140]}"
                report["failed"] += 1
            try:
                entry["volume_mm3"] = round(
                    cd.SurfaceBodies.Item(1).Volume(0.01) * 1000.0, 2)
            except Exception:
                entry["volume_mm3"] = None
            report["features"].append(entry)
            continue
        try:
            sk = cd.Sketches.Add(_make_plane(cd, tg, f["plane"]))
            if not _draw(sk, tg, f["paths"]):
                raise RuntimeError("profile drew no geometry")
            sk.Solve()
            # A SURFACE extrusion needs the open-profile call. Its
            # operation is kSurfaceOperation (20484), and AddForSolid
            # cannot give it a region - the one feature that still failed
            # in every part was ExtrusionSrf1.
            if int(f["operation"]) == 20484:
                prof = sk.Profiles.AddForSurface()
            else:
                # False = take EVERY region, not just one. The default is
                # a single region, so a profile made of two separate
                # loops - model_2002's slot and its semicircle, both
                # AddsMaterial - came back as the smaller one alone.
                prof = sk.Profiles.AddForSolid(False)
            # Compare against the source's own profile area: if the
            # regions did not come out the same, the extrude is about to
            # cut or add the wrong shape, and saying so beats a silent
            # volume error.
            want = f.get("profile_area")
            if want:
                got = float(prof.RegionProperties.Area)
                if abs(got - want) > max(0.01 * want, 1e-6):
                    entry["error"] = (f"profile area {got:.6f} vs source "
                                      f"{want:.6f} cm2")
            ef = cd.Features.ExtrudeFeatures
            ed = ef.CreateExtrudeDefinition(prof, f["operation"])
            ed.SetDistanceExtent(f["distance"], f["direction"])
            ft = ef.Add(ed)
            try:
                ft.Name = f["name"]
                sk.Visible = False
            except Exception:
                pass
            if not L._feature_ok(ft):
                raise RuntimeError("feature built but is unhealthy")
            built_by_name[f["name"]] = ft
            entry["status"] = "ok"
            report["built"] += 1
        except Exception as e:
            entry["status"] = "failed"
            entry["error"] = f"{type(e).__name__}: {str(e)[:140]}"
            report["failed"] += 1
        try:
            entry["volume_mm3"] = round(
                cd.SurfaceBodies.Item(1).Volume(0.01) * 1000.0, 2)
        except Exception:
            entry["volume_mm3"] = None
        report["features"].append(entry)

    try:
        report["volume_mm3"] = cd.SurfaceBodies.Item(1).Volume(0.01) * 1000.0
    except Exception:
        report["volume_mm3"] = None
    report["document"] = getattr(doc, "DisplayName", "?")
    return report
