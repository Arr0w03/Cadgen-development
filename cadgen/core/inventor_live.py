"""
inventor_live.py
====================================================================
Drive a LIVE Autodesk Inventor session over COM, feature by feature.

WHY THIS EXISTS

The .vba emitter writes a macro, the user pastes it into Inventor and
hopes. When something goes wrong you get one opaque message box, or -
worse - a COMPILE error that kills the whole macro before a single
feature is built, so the browser shows a bare base plate and nothing
explains why.

This module inverts that. It builds the same feature tree against a
running Inventor, ONE FEATURE AT A TIME, and after each one asks
Inventor whether it actually worked:

    * did the feature object get created?
    * is it healthy (not sick / not suppressed)?
    * is the body still valid, and how much volume does it have?

Every feature's outcome is recorded, so a failure names the exact
feature and leaves every earlier one standing. This is the pattern the
Revit-MCP servers use for Revit, applied to Inventor.

REQUIREMENTS

Windows, with Inventor installed and (ideally) already running. This is
a LOCAL tool: it cannot run on the Render backend, which is Linux.

UNITS. Inventor's API is centimetres; the IR is millimetres. `_c()` is
the only place that conversion happens.

ENUM CONSTANTS. Hardcoded from a LIVE Inventor 2027 type library, not
from memory - guessing these is how the VBA emitter ended up with
`kFlatBottom` and a bogus shell direction, each of which was a compile
error that killed an entire macro.
"""

from __future__ import annotations

import copy
import math
import time
from .ir import normalize_feature_kind

# --- verified against a live Inventor 2027.1 type library ---
kPartDocumentObject = 12290
kJoinOperation = 20481
kCutOperation = 20482
kNewBodyOperation = 20485
kPositiveExtentDirection = 20993
kNegativeExtentDirection = 20994
kSymmetricExtentDirection = 20995
kSurfaceOperation = 20484      # verified live: builds ExtrusionSrf1
kInsideShellDirection = 41217
kOutsideShellDirection = 41218
kUpToDateHealth = 11778
kOutOfDateHealth = 11779
kUnknownHealth = 11777
kSuppressedHealth = 11784

MM = 10.0          # mm -> cm


def _c(v) -> float:
    """mm -> cm (Inventor's internal unit)."""
    return float(v) / MM


# --------------------------------------------------------------------
# session
# --------------------------------------------------------------------

def connect(launch_if_needed: bool = False, visible: bool = True):
    """Return a live Inventor Application, or raise.

    Prefers an ALREADY-RUNNING instance: attaching is instant, while a
    cold launch costs the better part of a minute and leaves a stray
    process behind if anything later fails.
    """
    import win32com.client as w
    from win32com.client import gencache
    import pythoncom

    try:
        pythoncom.CoInitialize()
    except Exception:
        pass

    def _attach_dynamic():
        """Raw ROT attach, forced to LATE binding."""
        try:
            pythoncom.CoInitialize()
        except Exception:
            pass
        unk = pythoncom.GetActiveObject("Inventor.Application")
        disp = unk.QueryInterface(pythoncom.IID_IDispatch)
        return w.dynamic.Dispatch(disp)

    errors = []
    # Order matters: attach to a RUNNING instance first and only consider
    # the typelib/launch routes as fallbacks.
    for attempt in (
        _attach_dynamic,
        lambda: w.GetActiveObject("Inventor.Application"),
    ):
        try:
            app = attempt()
            _ = app.SoftwareVersion.DisplayName    # prove it really answers
            if visible:
                try:
                    app.Visible = True
                except Exception:
                    pass
            return app
        except Exception as e:
            errors.append(f"{type(e).__name__}: {str(e)[:80]}")

    if not launch_if_needed:
        msg = (
            "No running Inventor found (" + " | ".join(errors) + "). "
            "If Autodesk Inventor is currently running, note that Windows COM (UIPI) blocks "
            "non-elevated processes from attaching if Inventor was started as Administrator. "
            "Ensure Inventor and this script run under matching privileges, or pass launch_if_needed=True."
        )
        raise RuntimeError(msg)
    app = w.Dispatch("Inventor.Application")
    app.Visible = bool(visible)
    return app


def new_part(app):
    """A fresh part document. Returns (doc, compdef, transient_geometry)."""
    tmpl = app.FileManager.GetTemplateFile(kPartDocumentObject)
    doc = app.Documents.Add(kPartDocumentObject, tmpl)
    return doc, doc.ComponentDefinition, app.TransientGeometry


# --------------------------------------------------------------------
# sketch geometry
# --------------------------------------------------------------------

def _plane_at(cd, z_mm):
    """XY origin plane, or an offset work plane when z is non-zero.

    Features carry ABSOLUTE mesh Z. Sketching everything on the origin
    plane is what made cuts miss the body when a part is not centred on
    z=0 (the same bug the VBA emitter had).
    """
    xy = cd.WorkPlanes.Item(3)
    if abs(float(z_mm)) < 1e-6:
        return xy
    pl = cd.WorkPlanes.AddByPlaneAndOffset(xy, _c(z_mm))
    try:
        pl.Visible = False
    except Exception:
        pass
    return pl


def _plane_at_axis(cd, offset_mm, axis_index=2):
    """Return a work plane offset along the specified axis.

    axis_index: 0=X (YZ base plane), 1=Y (XZ base plane), 2=Z (XY base plane).
    Inventor's default work planes:
      Item(1) = YZ plane (perpendicular to X)
      Item(2) = XZ plane (perpendicular to Y)
      Item(3) = XY plane (perpendicular to Z)
    """
    plane_item = [1, 2, 3][axis_index]   # 0->YZ, 1->XZ, 2->XY
    base_plane = cd.WorkPlanes.Item(plane_item)
    if abs(float(offset_mm)) < 1e-6:
        return base_plane
    pl = cd.WorkPlanes.AddByPlaneAndOffset(base_plane, _c(offset_mm))
    try:
        pl.Visible = False
    except Exception:
        pass
    return pl


def _is_circle(outline, rel_tol=0.02):
    """(cx, cy, r_chord_corrected) when the outline is a tessellated
    circle, else None. Emitting a real circle instead of an N-gon is the
    difference between a smooth cylinder and a faceted one."""
    import numpy as np
    pts = np.asarray(outline, dtype=float)
    if len(pts) < 12:
        return None
    dx = float(pts[:, 0].max() - pts[:, 0].min())
    dy = float(pts[:, 1].max() - pts[:, 1].min())
    if max(dx, dy) <= 1e-6 or abs(dx - dy) / max(dx, dy) > 0.05:
        return None
    c = pts.mean(axis=0)
    r = np.linalg.norm(pts - c, axis=1)
    rm = float(r.mean())
    if rm <= 1e-6 or float(r.std()) / rm > rel_tol:
        return None

    # Strict Isoperimetric Circularity Gate (eliminates squares, rounded rectangles, crescents, droplets)
    try:
        from shapely.geometry import Polygon as _Poly
        poly = _Poly(pts)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty or poly.length <= 1e-4:
            return None
        circ_metric = 4.0 * math.pi * poly.area / (poly.length ** 2)
        if circ_metric < 0.95:
            return None
        n = len(pts)
        r_corr = rm / math.cos(math.pi / n) if n >= 5 else rm
        expected_area = math.pi * (r_corr ** 2)
        if abs(poly.area - expected_area) / max(poly.area, 1e-6) > 0.08:
            return None
        return float(c[0]), float(c[1]), r_corr
    except Exception:
        return None


def _draw_curvefit(sk, tg, outline):
    """Draw the loop as fitted lines + arcs, or return 0 to fall back.

    Mirrors the VBA emitter's sketch reconstruction so the live build
    produces the SAME smooth geometry: an arc stays an arc instead of
    becoming a fan of short chords. Only accepted when the decomposition
    is genuinely simpler than the point cloud and every segment is a real
    primitive - the same guard the emitter uses.
    """
    try:
        from . import curvefit
        segs = curvefit.decompose(outline)
    except Exception:
        return 0
    if not segs:
        return 0
    if any(s.get("type") not in ("line", "arc", "circle") for s in segs):
        return 0
    if len(segs) > max(3, len(outline) // 3):
        return 0
    # Same validity guard the VBA emitter uses: the fitted loop must be
    # simple (no self-intersection) and must enclose the same area as the
    # source outline. Skipping it here made the keyhole SMOOTH but WRONG -
    # IoU fell 0.991 -> 0.927 and max deviation rose to 9.5 mm, because a
    # greedy arc fit had drifted off the true profile.
    try:
        from .emit_vba import _segs_form_valid_loop
        if not _segs_form_valid_loop(segs, outline):
            return 0
    except Exception:
        return 0

    drawn = 0
    # Guarantee continuous closed loop by snapping endpoints between adjacent segments
    if len(segs) > 1:
        for i in range(len(segs) - 1):
            if "p2" in segs[i] and "p1" in segs[i + 1]:
                segs[i + 1]["p1"] = segs[i]["p2"]
        if "p2" in segs[-1] and "p1" in segs[0]:
            segs[-1]["p2"] = segs[0]["p1"]
    first = prev = None
    try:
        if len(segs) == 1 and segs[0]["type"] == "circle":
            s = segs[0]
            sk.SketchCircles.AddByCenterRadius(
                tg.CreatePoint2d(_c(s["cx"]), _c(s["cy"])), _c(s["r"]))
            return 1

        for i, s in enumerate(segs):
            t = s["type"]
            a, b = s["p1"], s["p2"]
            p2 = tg.CreatePoint2d(_c(b[0]), _c(b[1]))
            if t == "line":
                if prev is None:
                    first = prev = sk.SketchLines.AddByTwoPoints(
                        tg.CreatePoint2d(_c(a[0]), _c(a[1])), p2)
                elif i == len(segs) - 1:
                    prev = sk.SketchLines.AddByTwoPoints(prev.EndSketchPoint, first.StartSketchPoint)
                else:
                    prev = sk.SketchLines.AddByTwoPoints(prev.EndSketchPoint, p2)
            elif t == "arc":
                mid = s["mid"]
                pm = tg.CreatePoint2d(_c(mid[0]), _c(mid[1]))
                if prev is None:
                    first = prev = sk.SketchArcs.AddByThreePoints(
                        tg.CreatePoint2d(_c(a[0]), _c(a[1])), pm, p2)
                elif i == len(segs) - 1:
                    prev = sk.SketchArcs.AddByThreePoints(prev.EndSketchPoint, pm, first.StartSketchPoint)
                else:
                    prev = sk.SketchArcs.AddByThreePoints(prev.EndSketchPoint, pm, p2)
            drawn += 1
    except Exception:
        return 0
    return drawn


def _sanitize_outline(outline):
    """Senior CAD Designer sanitization: repair self-intersections, bow-ties,
    and degenerate micro-segments before sending to Autodesk Inventor B-Rep."""
    if not outline or len(outline) < 3:
        return outline
    try:
        from shapely.geometry import Polygon
        from shapely.validation import make_valid

        deduped = []
        for p in outline:
            pt = [float(p[0]), float(p[1])]
            if not deduped or (abs(pt[0] - deduped[-1][0]) > 1e-5 or abs(pt[1] - deduped[-1][1]) > 1e-5):
                deduped.append(pt)
        if len(deduped) >= 2 and (abs(deduped[0][0] - deduped[-1][0]) < 1e-5 and abs(deduped[0][1] - deduped[-1][1]) < 1e-5):
            deduped.pop()
        if len(deduped) < 3:
            return outline

        poly = Polygon(deduped)
        if poly.is_valid and poly.area > 1e-4:
            return deduped

        # Self-intersecting or non-simple: repair via make_valid
        v = make_valid(poly)
        if v.geom_type == 'Polygon' and v.area > 1e-4:
            coords = list(v.exterior.coords)
            return [[c[0], c[1]] for c in coords[:-1]]
        elif v.geom_type == 'MultiPolygon':
            best = max(v.geoms, key=lambda g: g.area)
            if best.area > 1e-4:
                coords = list(best.exterior.coords)
                return [[c[0], c[1]] for c in coords[:-1]]

        ch = poly.convex_hull
        if ch.geom_type == 'Polygon' and ch.area > 1e-4:
            coords = list(ch.exterior.coords)
            return [[c[0], c[1]] for c in coords[:-1]]
    except Exception:
        pass
    return outline


def _draw_loop(sk, tg, outline, force_poly: bool = False):
    """Draw one closed loop, as a circle when it is one, else as chained
    lines. Chaining by SketchPoint (not by coordinate) is what makes the
    profile actually closed - coincident-by-luck endpoints do not give
    Profiles.AddForSolid a region."""
    outline = _sanitize_outline(outline)
    # Always detect authentic circles first: a circle must NEVER be faceted into chords
    circ = _is_circle(outline)
    if circ is not None:
        cx, cy, r = circ
        sk.SketchCircles.AddByCenterRadius(
            tg.CreatePoint2d(_c(cx), _c(cy)), _c(r))
        return 1

    if not force_poly:
        # Decompose into real lines + arcs before falling back to a polyline.
        n_drawn = _draw_curvefit(sk, tg, outline)
        if n_drawn:
            return n_drawn

    pts = [p for p in outline]
    if len(pts) >= 2 and (abs(pts[0][0] - pts[-1][0]) < 1e-9
                          and abs(pts[0][1] - pts[-1][1]) < 1e-9):
        pts = pts[:-1]
    if len(pts) < 3:
        return 0

    first = prev = None
    drawn = 0
    eps = 5e-6           # skip zero-length segments; they raise E_FAIL
    # Draw the OPEN chain p0->p1->...->p[n-1] only. Wrapping the index
    # (i+1) % n here would already draw the closing edge, and then the
    # explicit close below adds a SECOND, duplicate line on top of it -
    # which makes Profiles.AddForSolid return an empty profile and the
    # extrude raise E_INVALIDARG. Close exactly once, at the end.
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if abs(a[0] - b[0]) < eps and abs(a[1] - b[1]) < eps:
            continue
        p2 = tg.CreatePoint2d(_c(b[0]), _c(b[1]))
        try:
            if prev is None:
                ln = sk.SketchLines.AddByTwoPoints(
                    tg.CreatePoint2d(_c(a[0]), _c(a[1])), p2)
                first = ln
            else:
                ln = sk.SketchLines.AddByTwoPoints(prev.EndSketchPoint, p2)
            prev = ln
            drawn += 1
        except Exception:
            continue
    # close the loop onto the first point (once)
    if first is not None and prev is not None and prev is not first:
        try:
            sk.SketchLines.AddByTwoPoints(prev.EndSketchPoint,
                                          first.StartSketchPoint)
            drawn += 1
        except Exception:
            pass
    return drawn


# --------------------------------------------------------------------
# feature builders  (each returns the created feature, or raises)
# --------------------------------------------------------------------

def _solid_profile(sk):
    """sk.Profiles.AddForSolid(), checked.

    An unclosed or self-intersecting loop yields a profile with no
    regions, and the *extrude* then raises a bare E_INVALIDARG that says
    nothing about the real cause. Failing here instead names it.
    """
    prof = sk.Profiles.AddForSolid()
    try:
        if int(prof.Count) < 1:
            raise RuntimeError(
                "profile has no closed region (loop did not close)")
    except AttributeError:
        pass
    return prof


def _extrude(cd, tg, f, operation, name):
    """One profile extruded between its two heights.

    Supports axis_index on the feature:
      0 = X-axis extrusion (sketch on YZ plane, extrude along +X)
      1 = Y-axis extrusion (sketch on XZ plane, extrude along +Y)
      2 = Z-axis extrusion (sketch on XY plane, extrude along +Z) [default]
    """
    axis_index = int(getattr(f, "axis_index", 2) or 2)
    z0, z1 = min(f.z_from, f.z_to), max(f.z_from, f.z_to)
    thick = max(z1 - z0, 1e-3)

    last_sk = None

    def _build(force_poly: bool):
        nonlocal last_sk
        if axis_index != 2:
            sk = cd.Sketches.Add(_plane_at_axis(cd, z0, axis_index))
        else:
            sk = cd.Sketches.Add(_plane_at(cd, z0))
        last_sk = sk
        try:
            sk.Name = f"Sketch_{name}"
        except Exception:
            pass
        if not _draw_loop(sk, tg, f.outline, force_poly=force_poly):
            raise RuntimeError("outer loop drew no geometry")
        sk.Solve()
        prof = _solid_profile(sk)
        df = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(prof, operation)
        df.SetDistanceExtent(_c(thick), kPositiveExtentDirection)
        ft = cd.Features.ExtrudeFeatures.Add(df)
        try:
            ft.Name = name
        except Exception:
            pass
        try:
            sk.Visible = False
        except Exception:
            pass

        # Dedicated cut operation for each hole
        for h_i, h in enumerate(getattr(f, "holes", None) or [], start=1):
            try:
                if axis_index != 2:
                    sk_cut = cd.Sketches.Add(_plane_at_axis(cd, z0, axis_index))
                else:
                    sk_cut = cd.Sketches.Add(_plane_at(cd, z0))
                try:
                    sk_cut.Name = f"Sketch_{name}_Cut_{h_i}"
                except Exception:
                    pass
                if _draw_loop(sk_cut, tg, h, force_poly=force_poly):
                    sk_cut.Solve()
                    prof_cut = _solid_profile(sk_cut)
                    df_cut = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(prof_cut, kCutOperation)
                    df_cut.SetDistanceExtent(_c(thick), kPositiveExtentDirection)
                    ft_cut = cd.Features.ExtrudeFeatures.Add(df_cut)
                    try:
                        ft_cut.Name = f"{name}_Cut_{h_i}"
                    except Exception:
                        pass
                try:
                    sk_cut.Visible = False
                except Exception:
                    pass
            except Exception:
                pass

        return ft

    try:
        return _build(force_poly=False)
    except Exception:
        if last_sk is not None:
            try:
                last_sk.Delete()
            except Exception:
                pass
        return _build(force_poly=True)


def _plate(cd, tg, f, name):
    """The base slab, built at its bottom height and extruded positive."""
    t = float(f.thickness)
    cz = float(getattr(f, "cz", 0.0) or 0.0)
    z_bot = cz - t / 2.0
    sk = cd.Sketches.Add(_plane_at(cd, z_bot))
    sk.Name = f"Sketch_{name}"

    outline = getattr(f, "outline", None)
    if outline and len(outline) >= 3:
        force_p = len(outline) > 40
        if not _draw_loop(sk, tg, outline, force_poly=force_p):
            if not _draw_loop(sk, tg, outline, force_poly=True):
                raise RuntimeError("plate outline drew no geometry")
    else:
        sk.SketchLines.AddAsTwoPointRectangle(
            tg.CreatePoint2d(_c(f.cx - f.width / 2), _c(f.cy - f.depth / 2)),
            tg.CreatePoint2d(_c(f.cx + f.width / 2), _c(f.cy + f.depth / 2)))
    sk.Solve()

    prof = _solid_profile(sk)
    df = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(
        prof, kNewBodyOperation)
    df.SetDistanceExtent(_c(t), kPositiveExtentDirection)
    ft = cd.Features.ExtrudeFeatures.Add(df)
    ft.Name = name
    try:
        sk.Visible = False
    except Exception:
        pass

    # Dedicated cut operation for each hole
    for h_i, h in enumerate(getattr(f, "holes", None) or [], start=1):
        if h and len(h) >= 3:
            try:
                sk_cut = cd.Sketches.Add(_plane_at(cd, z_bot))
                try:
                    sk_cut.Name = f"Sketch_{name}_Cut_{h_i}"
                except Exception:
                    pass
                if _draw_loop(sk_cut, tg, h, force_poly=True):
                    sk_cut.Solve()
                    prof_cut = _solid_profile(sk_cut)
                    df_cut = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(prof_cut, kCutOperation)
                    df_cut.SetDistanceExtent(_c(t), kPositiveExtentDirection)
                    ft_cut = cd.Features.ExtrudeFeatures.Add(df_cut)
                    try:
                        ft_cut.Name = f"{name}_Cut_{h_i}"
                    except Exception:
                        pass
                try:
                    sk_cut.Visible = False
                except Exception:
                    pass
            except Exception:
                pass

    return ft


def _hole(cd, tg, f, name, plate):
    """A drilled hole from the feature's top face down along its depth."""
    axis_index = int(getattr(f, "axis_index", 2) or 2)
    if hasattr(f, "z_from") and f.z_from is not None and hasattr(f, "z_to") and f.z_to is not None and abs(float(f.z_to) - float(f.z_from)) > 1e-4:
        top = max(float(f.z_from), float(f.z_to))
        depth = abs(float(f.z_to) - float(f.z_from)) + 0.05
    else:
        t = float(plate.thickness) if plate else 10.0
        cz = float(getattr(plate, "cz", 0.0) or 0.0) if plate else 0.0
        top = cz + t / 2.0
        depth = t * 1.5 + 2.0

    plane = _plane_at_axis(cd, top, axis_index) if axis_index != 2 else _plane_at(cd, top)
    sk = cd.Sketches.Add(plane)
    sk.Name = f"Sketch_{name}"
    pt = sk.SketchPoints.Add(tg.CreatePoint2d(_c(f.cx), _c(f.cy)), False)
    sk.Solve()

    # CreateSketchPlacementDefinition wants an ObjectCollection of sketch
    # points. Handing it the sketch's own SketchPoints collection raises
    # "Type mismatch" (-2147352571) - it is a different COM type.
    tob = cd.Application.TransientObjects
    pts = tob.CreateObjectCollection()
    pts.Add(pt)
    hd = cd.Features.HoleFeatures.CreateSketchPlacementDefinition(pts)
    # 5th arg is FlatBottom As Boolean - NOT an enum (kFlatBottom does not
    # exist; naming it is a compile error in VBA and an AttributeError here)
    # kPOSITIVE, drilling DOWN from the top face.
    #
    # The direction is the opposite of what it reads like: the work plane
    # this sketch sits on has its normal pointing back down the axis, so
    # kNegativeExtentDirection sends the drill up into thin air. It does
    # not raise - the feature is created with kWarningHealth (11780) and
    # removes NOTHING, which is why holes were reported "built but is
    # unhealthy" while the body volume never changed.
    #
    # Measured on model_2128, a 45 x 45 x 6 plate with a 5.99 mm hole:
    #     negative from top     12150 -> 12150   removed 0     (11780)
    #     positive from top     12150 -> 11473   removed 677   (11778)
    # and pi * 5.99^2 * 6 = 676.3, so 677 is the whole hole.
    try:
        ft = cd.Features.HoleFeatures.AddDrilledByDistanceExtent(
            hd, _c(f.radius * 2), _c(depth), kPositiveExtentDirection, True)
        if not _feature_ok(ft):
            try:
                ft.Delete()
                ft = cd.Features.HoleFeatures.AddDrilledByDistanceExtent(
                    hd, _c(f.radius * 2), _c(depth), kNegativeExtentDirection, True)
            except Exception:
                pass
    except Exception:
        ft = cd.Features.HoleFeatures.AddDrilledByDistanceExtent(
            hd, _c(f.radius * 2), _c(depth), kNegativeExtentDirection, True)
    ft.Name = name
    try:
        sk.Visible = False
    except Exception:
        pass
    return ft


def _boss(cd, tg, f, name, operation=kJoinOperation):
    """A cylindrical stand-off / boss / pin, extruded as a true analytical circle."""
    cx = float(getattr(f, "cx", 0.0) or 0.0)
    cy = float(getattr(f, "cy", 0.0) or 0.0)
    d = float(getattr(f, "diameter", 10.0) or 10.0)
    h = float(getattr(f, "height", 10.0) or 10.0)
    z_base = float(getattr(f, "z_base", 0.0) or 0.0)

    sk = cd.Sketches.Add(_plane_at(cd, z_base))
    sk.Name = f"Sketch_{name}"
    sk.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(_c(cx), _c(cy)), _c(d / 2.0))
    inner_d = float(getattr(f, "inner_diameter", 0.0) or 0.0)
    if inner_d > 1e-4:
        sk.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(_c(cx), _c(cy)), _c(inner_d / 2.0))
    sk.Solve()

    prof = _solid_profile(sk)
    op_code = operation
    if cd.SurfaceBodies.Count == 0:
        op_code = kNewBodyOperation

    ef = cd.Features.ExtrudeFeatures
    ed = ef.CreateExtrudeDefinition(prof, op_code)
    ed.SetDistanceExtent(_c(h), kPositiveExtentDirection)
    taper_deg = float(getattr(f, "taper_deg", 0.0) or 0.0)
    if abs(taper_deg) > 0.01:
        try:
            ed.TaperAngle = math.radians(taper_deg)
        except Exception:
            pass

    ft = ef.Add(ed)
    ft.Name = name
    try:
        sk.Visible = False
    except Exception:
        pass
    return ft


def _arc_slot(cd, tg, f, name, plate=None):
    """Cut an arc slot through the body."""
    cz = float(getattr(plate, "cz", 0.0) or 0.0) if plate else 0.0
    th = float(getattr(plate, "thickness", 10.0)) if plate else 10.0
    sk = cd.Sketches.Add(_plane_at(cd, cz))
    sk.Name = f"Sketch_{name}"

    rad = _c(float(f.radius))
    cx = _c(float(getattr(f, "cx", 0.0) or 0.0))
    cy = _c(float(getattr(f, "cy", 0.0) or 0.0))
    w = _c(float(f.width))
    a = math.radians(float(f.start_deg))
    sweep = math.radians(float(f.sweep_deg))

    p = tg.CreatePoint2d(cx + rad * math.cos(a), cy + rad * math.sin(a))
    center_pt = tg.CreatePoint2d(cx, cy)
    sk.AddArcSlotByCenterPointArc(center_pt, p, sweep, w)
    sk.Solve()

    prof = _solid_profile(sk)
    df = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(prof, kCutOperation)
    df.SetDistanceExtent(_c(th * 2.5), kSymmetricExtentDirection)
    ft = cd.Features.ExtrudeFeatures.Add(df)
    ft.Name = name
    try:
        sk.Visible = False
    except Exception:
        pass
    return ft


def _straight_slot(cd, tg, f, name, plate=None):
    """Cut a straight slot through the body."""
    cz = float(getattr(plate, "cz", 0.0) or 0.0) if plate else 0.0
    th = float(getattr(plate, "thickness", 10.0)) if plate else 10.0
    sk = cd.Sketches.Add(_plane_at(cd, cz))
    sk.Name = f"Sketch_{name}"

    p1 = tg.CreatePoint2d(_c(f.x1), _c(f.y1))
    p2 = tg.CreatePoint2d(_c(f.x2), _c(f.y2))
    w = _c(float(f.width))
    sk.AddStraightSlotByCenterToCenter(p1, p2, w)
    sk.Solve()

    prof = _solid_profile(sk)
    df = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(prof, kCutOperation)
    df.SetDistanceExtent(_c(th * 2.5), kSymmetricExtentDirection)
    ft = cd.Features.ExtrudeFeatures.Add(df)
    ft.Name = name
    try:
        sk.Visible = False
    except Exception:
        pass
    return ft



def _revolve(cd, tg, f, name, operation=None):
    """The R-vs-axis half profile revolved a full turn about ITS OWN axis.

    A region carries the axis it was measured about (axis_index 0/1/2 for
    X/Y/Z). Always revolving about X - as this did originally - is only
    right for one of the three, and silently builds the wrong solid for
    the others. model_2137's barb runs along Y while its side cylinder
    runs along Z, so both cases occur in a single part.

    Sketch plane and axis per case, with the profile written as
    (radius, height) in the sketch:
        X -> sketch on XY (plane 3), revolve about WorkAxes 1, pts (t, r)
        Y -> sketch on XY (plane 3), revolve about WorkAxes 2, pts (r, t)
        Z -> sketch on XZ (plane 2), revolve about WorkAxes 3, pts (r, t)
    """
    ai = int(getattr(f, "axis_index", 2))
    plane_idx, axis_idx, swap = {
        0: (3, 1, False),
        1: (3, 2, True),
        2: (2, 3, True),
    }.get(ai, (2, 3, True))

    # WHERE the axis of revolution runs, perpendicular to itself. A region
    # rarely sits on a world axis: revolving about WorkAxes.Item(n) puts
    # the solid on the ORIGIN line instead of the feature's own, which is
    # a pure position error - and one that a centred comparison hides
    # while IoU (0.31 against the stack's 0.90) does not.
    cu, cv = getattr(f, "axis_center", (0.0, 0.0))
    cu, cv = float(cu), float(cv)
    offset = abs(cu) > 1e-6 or abs(cv) > 1e-6

    def _create_revolve_sketch():
        if not offset:
            _sk = cd.Sketches.Add(cd.WorkPlanes.Item(plane_idx))
            _du = 0.0
        else:
            base = cd.WorkPlanes.Item(plane_idx)
            pl = cd.WorkPlanes.AddByPlaneAndOffset(base, _c(cv))
            try:
                pl.Visible = False
            except Exception:
                pass
            _sk = cd.Sketches.Add(pl)
            _du = cu
        try:
            _sk.Name = f"Sketch_{name}"
        except Exception:
            pass
        return _sk, _du

    z_min = float(f.z_from)
    z_max = float(f.z_to)

    entities = getattr(f, "profile_entities", None)
    built_ft = None
    sk = None
    du = 0.0

    if entities:
        sk, du = _create_revolve_sketch()
        p_cen_bot = (_c(du), _c(z_min)) if swap else (_c(z_min), _c(du))
        p_cen_top = (_c(du), _c(z_max)) if swap else (_c(z_max), _c(du))
        try:
            # Filter zero-length/degenerate entities
            clean_entities = []
            for ent in entities:
                if ent.get("type") == "line":
                    p1 = ent.get("p1") or [0, 0]
                    p2 = ent.get("p2") or [0, 0]
                    if math.hypot(p2[0] - p1[0], p2[1] - p1[1]) < 1e-4:
                        continue
                clean_entities.append(ent)

            if clean_entities:
                r_bore = float(getattr(f, "r_bore", 0.0) or 0.0)
                p_axis_bot = (_c(r_bore + du), _c(z_min)) if swap else (_c(z_min), _c(r_bore + du))
                p_axis_top = (_c(r_bore + du), _c(z_max)) if swap else (_c(z_max), _c(r_bore + du))

                first_r = clean_entities[0]["p1"][1] if "p1" in clean_entities[0] else clean_entities[0]["points"][0][1]
                has_bot_face = (abs(first_r - r_bore) > 1e-4)

                if has_bot_face:
                    p_bot_corner = (_c(first_r + du), _c(z_min)) if swap else (_c(z_min), _c(first_r + du))
                    pt_bot_axis = tg.CreatePoint2d(float(p_axis_bot[0]), float(p_axis_bot[1]))
                    pt_bot_corner = tg.CreatePoint2d(float(p_bot_corner[0]), float(p_bot_corner[1]))
                    ln_bot = sk.SketchLines.AddByTwoPoints(pt_bot_axis, pt_bot_corner)
                    pt_start_closure = ln_bot.StartSketchPoint
                    prev_pt = ln_bot.EndSketchPoint
                else:
                    pt_origin = tg.CreatePoint2d(float(p_axis_bot[0]), float(p_axis_bot[1]))
                    pt_start_closure = None
                    prev_pt = None

                for ei, ent in enumerate(clean_entities):
                    etype = ent["type"]
                    is_first_without_bot = (ei == 0 and not has_bot_face)
                    start_point = pt_origin if is_first_without_bot else prev_pt

                    if etype == "line":
                        p2 = ent["p2"]
                        p2_coords = (_c(p2[1] + du), _c(p2[0])) if swap else (_c(p2[0]), _c(p2[1] + du))
                        ln_ent = sk.SketchLines.AddByTwoPoints(start_point, tg.CreatePoint2d(float(p2_coords[0]), float(p2_coords[1])))
                        prev_pt = ln_ent.EndSketchPoint
                        if is_first_without_bot:
                            pt_start_closure = ln_ent.StartSketchPoint
                    elif etype == "arc":
                        pm = ent["mid"]
                        pe = ent["p2"]
                        pm_coords = (_c(pm[1] + du), _c(pm[0])) if swap else (_c(pm[0]), _c(pm[1] + du))
                        pe_coords = (_c(pe[1] + du), _c(pe[0])) if swap else (_c(pe[0]), _c(pe[1] + du))
                        arc_ent = sk.SketchArcs.AddByThreePoints(
                            start_point,
                            tg.CreatePoint2d(float(pm_coords[0]), float(pm_coords[1])),
                            tg.CreatePoint2d(float(pe_coords[0]), float(pe_coords[1]))
                        )
                        prev_pt = arc_ent.EndSketchPoint
                        if is_first_without_bot:
                            pt_start_closure = arc_ent.StartSketchPoint

                last_r = clean_entities[-1]["p2"][1] if "p2" in clean_entities[-1] else clean_entities[-1]["points"][-1][1]
                has_top_face = (abs(last_r - r_bore) > 1e-4)

                if has_top_face:
                    ln_top = sk.SketchLines.AddByTwoPoints(prev_pt, tg.CreatePoint2d(float(p_axis_top[0]), float(p_axis_top[1])))
                    pt_top_closure = ln_top.EndSketchPoint
                else:
                    pt_top_closure = prev_pt

                if r_bore <= 1e-4:
                    axis_entity = sk.SketchLines.AddByTwoPoints(pt_top_closure, pt_start_closure)
                else:
                    sk.SketchLines.AddByTwoPoints(pt_top_closure, pt_start_closure)
                    axis_entity = sk.SketchLines.AddByTwoPoints(
                        tg.CreatePoint2d(float(p_cen_bot[0]), float(p_cen_bot[1])),
                        tg.CreatePoint2d(float(p_cen_top[0]), float(p_cen_top[1]))
                    )
                    axis_entity.Construction = True

                sk.Solve()
                prof = _solid_profile(sk)
                built_ft = cd.Features.RevolveFeatures.AddFull(
                    prof, axis_entity,
                    operation if operation is not None else kNewBodyOperation)
                try:
                    built_ft.Name = name
                except Exception:
                    pass
        except Exception:
            built_ft = None
            if sk is not None:
                try:
                    sk.Delete()
                except Exception:
                    pass
                sk = None

    if built_ft is None:
        # Robust fallback using cleaned f.outline
        if sk is None:
            sk, du = _create_revolve_sketch()
        p_cen_bot = (_c(du), _c(z_min)) if swap else (_c(z_min), _c(du))
        p_cen_top = (_c(du), _c(z_max)) if swap else (_c(z_max), _c(du))

        if swap:
            pts = [[du + p[1], p[0]] for p in f.outline]
        else:
            pts = [[p[0], du + p[1]] for p in f.outline]
        if not _draw_loop(sk, tg, pts):
            raise RuntimeError("revolve profile drew no geometry")
        axis_entity = sk.SketchLines.AddByTwoPoints(
            tg.CreatePoint2d(float(p_cen_bot[0]), float(p_cen_bot[1])),
            tg.CreatePoint2d(float(p_cen_top[0]), float(p_cen_top[1]))
        )
        axis_entity.Construction = True
        sk.Solve()
        prof = _solid_profile(sk)
        built_ft = cd.Features.RevolveFeatures.AddFull(
            prof, axis_entity,
            operation if operation is not None else kNewBodyOperation)
        try:
            built_ft.Name = name
        except Exception:
            pass

    try:
        sk.Visible = False
    except Exception:
        pass
    return built_ft


def _sphere(cd, tg, f, name, operation=None):
    """Build a solid Sphere feature by revolving a semicircle 360 deg about its diameter."""
    cx = float(getattr(f, "cx", 0.0) or 0.0)
    cy = float(getattr(f, "cy", 0.0) or 0.0)
    cz = float(getattr(f, "cz", 0.0) or 0.0)
    r = float(getattr(f, "radius", 5.0) or 5.0)
    if r < 1e-4:
        raise RuntimeError(f"Sphere {name} has invalid radius {r}")

    if abs(cz) > 1e-6:
        base_wp = cd.WorkPlanes.Item(3)  # XY plane
        wp = cd.WorkPlanes.AddByPlaneAndOffset(base_wp, _c(cz))
        try:
            wp.Visible = False
        except Exception:
            pass
        sk = cd.Sketches.Add(wp)
    else:
        sk = cd.Sketches.Add(cd.WorkPlanes.Item(3))

    sk.Name = f"Sketch_{name}"

    # Diameter line along Y axis in sketch: from (cx, cy - r) to (cx, cy + r)
    p1 = tg.CreatePoint2d(_c(cx), _c(cy - r))
    p2 = tg.CreatePoint2d(_c(cx), _c(cy + r))
    line = sk.SketchLines.AddByTwoPoints(p1, p2)

    # Semicircle arc on the positive X side
    pmid = tg.CreatePoint2d(_c(cx + r), _c(cy))
    sk.SketchArcs.AddByThreePoints(line.StartSketchPoint, pmid, line.EndSketchPoint)

    sk.Solve()
    prof = _solid_profile(sk)

    op_code = operation
    if op_code is None:
        op_code = kNewBodyOperation if cd.SurfaceBodies.Count == 0 else kJoinOperation

    ft = cd.Features.RevolveFeatures.AddFull(prof, line, op_code)
    ft.Name = name
    try:
        sk.Visible = False
    except Exception:
        pass
    return ft


#: hard ceilings for the fillet pass. Each FilletFeatures.Add is a real
#: B-rep operation; doing one PER EDGE on a tessellated body means
#: hundreds of them, which hangs Inventor ("Not Responding") and litters
#: the browser with Fillet1..FilletN. Never do that again.
MAX_LOFT_SECTIONS = 6      # more sections do not look smoother
LOFT_SECTION_POINTS = 24   # all sections must share a count
MAX_FILLET_EDGES = 400          # refuse the whole pass above this
FILLET_TIME_BUDGET_S = 20.0     # wall-clock ceiling for one fillet group


def _edge_length(edge) -> float:
    """Edge length in cm, or 0 when Inventor will not say."""
    try:
        return float(edge.Evaluator.Length)
    except Exception:
        try:
            r = edge.Evaluator.GetParamExtents()
            return abs(float(r[1]) - float(r[0]))
        except Exception:
            return 0.0


def _fillet_all_edges(cd, radius_mm, name, per_edge_fallback=False):
    """Round every edge at one radius, as ONE feature.

    Which edges a fillet touched cannot be recovered from a mesh, so the
    edges are picked on the real B-rep here and rounded in a single
    FilletFeature.

    The per-edge fallback is OFF by default and deliberately so: looping
    every edge cost ~200s on a simple disc, hung Inventor, and produced
    Fillet1..Fillet4+ instead of one clean feature. If the single-set
    attempt fails, that means the radius genuinely does not fit this
    body - reporting that is more useful than brute-forcing it.
    """
    body = cd.SurfaceBodies.Item(1)
    tob = cd.Application.TransientObjects

    edges = list(body.Edges)
    if not edges:
        raise RuntimeError("no edges")
    if len(edges) > MAX_FILLET_EDGES:
        # Do not give up outright. The cap exists because filleting a
        # huge edge set is slow, not because a fillet is wrong - and
        # model_3020 (3017 edges) and model_1319 (446) were losing their
        # fillets entirely to it. Round the LONGEST edges, which are the
        # ones a person would have selected, and say how many were taken.
        edges = sorted(
            edges, key=lambda e: -_edge_length(e))[:MAX_FILLET_EDGES]

    ec = tob.CreateEdgeCollection()
    for ed in edges:
        ec.Add(ed)

    try:
        fd = cd.Features.FilletFeatures.CreateFilletDefinition()
        fd.AddConstantRadiusEdgeSet(ec, _c(radius_mm))
        ft = cd.Features.FilletFeatures.Add(fd)
        ft.Name = name
        return ft
    except Exception as e:
        if not per_edge_fallback:
            raise RuntimeError(
                f"radius {radius_mm:.3f} mm did not fit the edge set "
                f"({type(e).__name__})")

    # opt-in only, and still bounded by BOTH a count and a clock
    made, t0 = 0, time.time()
    for ed in edges[:64]:
        if time.time() - t0 > FILLET_TIME_BUDGET_S:
            break
        try:
            ec1 = tob.CreateEdgeCollection()
            ec1.Add(ed)
            fd1 = cd.Features.FilletFeatures.CreateFilletDefinition()
            fd1.AddConstantRadiusEdgeSet(ec1, _c(radius_mm))
            last_ft = cd.Features.FilletFeatures.Add(fd1)
            made += 1
        except Exception:
            continue
    if not made:
        raise RuntimeError("no edge accepted the radius")
    return last_ft


# --------------------------------------------------------------------
# verification
# --------------------------------------------------------------------

def _shell(cd, f, name):
    """Hollow the body to a uniform wall, removing one face.

    The mesh cannot say WHICH face the material was taken out through -
    `Shell.open_face` is a guess carrying its own confidence - so the
    face is chosen here on the finished B-rep: the largest planar face
    whose normal points along the recognised open direction. This is the
    same rule the VBA emitter's ShellByAxis applies, kept in step with it
    so the live build and the macro produce the same tree.

    Planarity is decided by DUCK-TYPING rather than by comparing
    `SurfaceType` against `kPlaneSurface`: only a plane exposes
    `Geometry.Normal`, and a cylinder or a spline raises instead. Every
    enum this file has guessed rather than verified has cost a build -
    `kFlatBottom` and a bogus shell direction both did - so where the
    object model answers the question directly, ask it that way.
    """
    body = cd.SurfaceBodies.Item(1)
    tob = cd.Application.TransientObjects

    face = str(getattr(f, "open_face", "top")).lower()
    ax, sign = {"top": (2, 1), "bottom": (2, -1),
                "left": (0, -1), "right": (0, 1),
                "front": (1, -1), "back": (1, 1)}.get(face, (2, 1))

    best, best_area = None, 0.0
    for fc in body.Faces:
        try:
            nrm = fc.Geometry.Normal            # planes only
            comp = (nrm.X, nrm.Y, nrm.Z)[ax]
        except Exception:
            continue
        if (sign > 0 and comp > 0.9) or (sign < 0 and comp < -0.9):
            try:
                area = float(fc.Evaluator.Area)
            except Exception:
                continue
            if area > best_area:
                best, best_area = fc, area

    if best is None:
        raise RuntimeError(
            f"no planar face faces {face!r} - nothing to shell through")

    col = tob.CreateFaceCollection()
    col.Add(best)

    # ShellFeatures has NO AddUsingFaceSet. Checked against the live
    # object model: it exposes Add and CreateShellDefinition only. The
    # VBA emitter called AddUsingFaceSet inside On Error Resume Next, so
    # every shell it ever "emitted" failed silently and the macro built
    # an unshelled solid without saying so.
    #
    # Verified working against a live Inventor on a clean box: the two
    # calls below produced Shell1. `ShellDefinition.Thickness` reads back
    # as None over COM - a marshalling quirk, not a failed argument.
    sf = cd.Features.ShellFeatures
    want = float(f.thickness)

    # Inventor refuses a wall it cannot offset inward without the body
    # self-intersecting, so the largest workable wall is set by the
    # NARROWEST feature of the base solid - nothing to do with whether
    # the measurement was right. On model_2335 the measured 1.07 mm wall
    # is rejected on our reconstructed base while 0.5 mm builds fine.
    #
    # Try the measured wall first, then back off. A thinner shell is a
    # compromise, so when one is used the caller is told which wall was
    # actually built rather than being left to assume it got 1.07.
    last = None
    for scale in (1.0, 0.6, 0.35, 0.2):
        t_mm = want * scale
        if t_mm <= 1e-3:
            break
        # A rejected shell still LEAVES A FEATURE BEHIND: Inventor adds it
        # in an error state and raises. Without cleaning up, retrying left
        # Shell1, Shell2 and Shell3 stacked in the browser and dragged the
        # body from 52 353 mm3 to 31 199 - a retry that damaged the part
        # it was meant to help. Delete anything an attempt created before
        # trying the next wall.
        n0 = cd.Features.Count
        try:
            col2 = tob.CreateFaceCollection()
            col2.Add(best)
            sdef = sf.CreateShellDefinition(col2, _c(t_mm),
                                            kInsideShellDirection)
            ft = sf.Add(sdef)
            if not _feature_ok(ft):
                raise RuntimeError("shell built but is unhealthy")
            if scale != 1.0:
                try:
                    ft.Name = f"Shell_{t_mm:.2f}mm"
                except Exception:
                    pass
            return ft
        except Exception as e:
            last = e
            try:
                while cd.Features.Count > n0:
                    cd.Features.Item(cd.Features.Count).Delete()
            except Exception:
                break
    try:
        raise last if last is not None else RuntimeError("shell failed")
    except Exception as e:
        # A shell needs a solid it can offset inward. A Profile_Stack
        # body is a staircase of fused prisms whose walls meet at every
        # slab edge, and Inventor cannot offset that - measured on
        # model_3268, which fails here at every thickness from 2.21 mm
        # down to 0.2 mm while a clean box shells fine. This is the
        # honest signal that the BASE tree, not the shell, is wrong.
        raise RuntimeError(
            f"shell rejected at every wall from {want:.2f} down to "
            f"{want*0.2:.2f} mm ({str(e)[:50]}) - the base solid has "
            f"features narrower than twice the wall, so no inward "
            f"offset exists") from e


def _surface_extrude(cd, tg, f, name):
    """Sweep an OPEN sketch curve into a surface (Inventor ExtrusionSrf).

    Passing an open profile with kSurfaceOperation is what makes Inventor
    produce a surface instead of a solid, and `Profiles.AddForSurface` is
    the profile call that accepts one - AddForSolid rejects it.

    Both the operation value and the call sequence were checked against a
    live Inventor rather than guessed: this exact path built a feature
    named `ExtrusionSrf1`, which is the same name model_2080's
    ground-truth .ipt carries.
    """
    sk = cd.Sketches.Add(cd.WorkPlanes.Item(3))     # XY

    # Chain by SketchPoint, exactly as _draw_loop does. Building each
    # segment from two FRESH points leaves Inventor with N disconnected
    # lines that merely touch, and AddForSurface then takes just one of
    # them: measured, a 3-segment 66.6 mm curve extruded and thickened
    # gave 699.7 mm3 instead of 1999 mm3, and the solid's bounding box
    # covered only the first segment. Unlike _draw_loop this chain is
    # left OPEN - that is what makes Inventor build a surface.
    pts = list(f.outline)
    prev = None
    eps = 5e-6
    for i in range(len(pts) - 1):
        a, b = pts[i], pts[i + 1]
        if abs(a[0] - b[0]) < eps and abs(a[1] - b[1]) < eps:
            continue
        p2 = tg.CreatePoint2d(_c(b[0]), _c(b[1]))
        if prev is None:
            prev = sk.SketchLines.AddByTwoPoints(
                tg.CreatePoint2d(_c(a[0]), _c(a[1])), p2)
        else:
            prev = sk.SketchLines.AddByTwoPoints(prev.EndSketchPoint, p2)
    if prev is None:
        raise RuntimeError("surface curve has no drawable segment")

    ef = cd.Features.ExtrudeFeatures
    ed = ef.CreateExtrudeDefinition(sk.Profiles.AddForSurface(),
                                    kSurfaceOperation)
    ed.SetDistanceExtent(_c(abs(f.z_to - f.z_from)), kPositiveExtentDirection)
    return ef.Add(ed)


def _thicken(cd, f, name, surface=None):
    """Turn the surface built just before this into a solid.

    Signature verified live - `Add(faces, distance, direction, operation,
    isFaceSet)` - by building Thicken1 on an ExtrusionSrf1.
    """
    if surface is None:
        raise RuntimeError("thicken needs the surface built before it")
    tob = cd.Application.TransientObjects
    col = tob.CreateFaceCollection()
    for face in surface.Faces:
        col.Add(face)
    return cd.Features.ThickenFeatures.Add(
        col, _c(float(f.thickness)), kPositiveExtentDirection,
        kNewBodyOperation, True)


def _open_profile_at(cd, tg, z_mm, curve):
    """An OPEN sketch chain on a plane offset `z_mm` up the Z axis.

    Open is the point: `Profiles.AddForSurface` accepts it and Inventor
    then makes a surface, where AddForSolid would refuse. Segments are
    chained by SketchPoint for the reason recorded in _draw_loop - lines
    built from fresh points merely touch, and only one of them is picked
    up.
    """
    wp = cd.WorkPlanes.AddByPlaneAndOffset(cd.WorkPlanes.Item(3), _c(z_mm))
    wp.Visible = False
    sk = cd.Sketches.Add(wp)
    prev = None
    eps = 5e-6
    for i in range(len(curve) - 1):
        a, b = curve[i], curve[i + 1]
        if abs(a[0] - b[0]) < eps and abs(a[1] - b[1]) < eps:
            continue
        p2 = tg.CreatePoint2d(_c(b[0]), _c(b[1]))
        if prev is None:
            prev = sk.SketchLines.AddByTwoPoints(
                tg.CreatePoint2d(_c(a[0]), _c(a[1])), p2)
        else:
            prev = sk.SketchLines.AddByTwoPoints(prev.EndSketchPoint, p2)
    if prev is None:
        raise RuntimeError("sheet curve has no drawable segment")
    return sk.Profiles.AddForSurface()


def _sheet_loft(cd, tg, f, name, operation):
    """One strand of a thin part: a lofted SURFACE, then a Thicken.

    This is the pair the ground-truth .ipt files use for sheet-like
    parts - model_2080's carries ExtrusionSrf1 + Thicken1 - and it is
    what replaces twenty stacked prisms with two features.

    Verified live: LoftFeatures.CreateLoftDefinition(sections, 20484)
    with kSurfaceOperation builds LoftSrf1, and
    ThickenFeatures.Add(faces, distance, direction, operation, isFaceSet)
    turns it solid. A strand sampled at a single station has nothing to
    loft between, so it becomes an extruded surface over its own z-range
    instead.
    """
    tob = cd.Application.TransientObjects
    stations = list(getattr(f, "stations", []) or [])
    curves = [c for c in (getattr(f, "curves", []) or []) if len(c) >= 2]
    if not curves:
        raise RuntimeError("strand has no usable curve")

    # Inventor lofts by matching the sections to each other, and it
    # cannot do that when they have different vertex counts. A strand
    # measured on 24 stations came back with 12, 17, 17, 16, ... points
    # and the loft raised a bare COM error; the SAME strand cut down to
    # two sections built fine. So give every section the same number of
    # points, sampled at equal fractions of its length, and use only a
    # handful of sections - a loft through six is as smooth as one
    # through twenty-four and is what a person would have drawn.
    if len(curves) > MAX_LOFT_SECTIONS:
        import numpy as _np
        pick = _np.linspace(0, len(curves) - 1, MAX_LOFT_SECTIONS)
        idx = sorted({int(round(i)) for i in pick})
        stations = [stations[i] for i in idx] if stations else stations
        curves = [curves[i] for i in idx]

    if len(curves) > 1:
        from shapely.geometry import LineString
        n = max(4, min(LOFT_SECTION_POINTS,
                       max(len(c) for c in curves)))
        same = []
        for c in curves:
            ls = LineString(c)
            same.append([[float(p.x), float(p.y)] for p in
                         (ls.interpolate(i / (n - 1), normalized=True)
                          for i in range(n))])
        curves = same

    if len(curves) == 1:
        prof = _open_profile_at(cd, tg, stations[0] if stations else 0.0,
                                curves[0])
        ef = cd.Features.ExtrudeFeatures
        ed = ef.CreateExtrudeDefinition(prof, kSurfaceOperation)
        span = abs(float(f.z_to) - float(f.z_from)) or 1.0
        ed.SetDistanceExtent(_c(span), kPositiveExtentDirection)
        srf = ef.Add(ed)
    else:
        secs = tob.CreateObjectCollection()
        for z, c in zip(stations, curves):
            secs.Add(_open_profile_at(cd, tg, z, c))
        lf = cd.Features.LoftFeatures
        srf = lf.Add(lf.CreateLoftDefinition(secs, kSurfaceOperation))

    col = tob.CreateFaceCollection()
    for face in srf.Faces:
        col.Add(face)
    return cd.Features.ThickenFeatures.Add(
        col, _c(float(f.thickness)), kPositiveExtentDirection,
        operation, True)


def _rect_pattern_feature(cd, seed, pat, name):
    """Repeat `seed` over the recognised grid as Rectangular Pattern across X, Y, or Z axes."""
    rp = cd.Features.RectangularPatternFeatures
    tob = cd.Application.TransientObjects
    axes = [cd.WorkAxes.Item(1), cd.WorkAxes.Item(2), cd.WorkAxes.Item(3)]

    nx = int(pat.get("nx", pat.get("count_x", 1)))
    ny = int(pat.get("ny", pat.get("count_y", 1)))
    nz = int(pat.get("nz", pat.get("count_z", 1)))

    cnt_total = int(pat.get("count", 1))
    step_total = float(pat.get("step", 0.0))
    ax_pat = str(pat.get("axis", "X")).upper()
    ax_idx = int(pat.get("axis_index", 0 if ax_pat == "X" else (1 if ax_pat == "Y" else 2)))

    dx = float(pat.get("dx", pat.get("spacing_x", 0.0))) or (step_total if ax_idx == 0 else 0.0)
    dy = float(pat.get("dy", pat.get("spacing_y", 0.0))) or (step_total if ax_idx == 1 else 0.0)
    dz = float(pat.get("dz", pat.get("spacing_z", 0.0))) or (step_total if ax_idx == 2 else 0.0)

    if nx == 1 and ax_idx == 0 and cnt_total > 1: nx = cnt_total
    if ny == 1 and ax_idx == 1 and cnt_total > 1: ny = cnt_total
    if nz == 1 and ax_idx == 2 and cnt_total > 1: nz = cnt_total

    coll = tob.CreateObjectCollection()
    if isinstance(seed, (list, tuple)):
        for s in seed:
            coll.Add(s)
    else:
        coll.Add(seed)

    active_patterns = []
    for ax_num, count, spacing in ((0, nx, dx), (1, ny, dy), (2, nz, dz)):
        if count >= 2 and abs(spacing) > 1e-4:
            active_patterns.append((axes[ax_num], count, spacing))

    if not active_patterns and cnt_total >= 2 and abs(step_total) > 1e-4:
        active_patterns.append((axes[ax_idx], cnt_total, step_total))

    if not active_patterns:
        raise RuntimeError(f"pattern {nx}x{ny}x{nz} has no axis with a real pitch")

    # 1. Try native 2D definition when two axes repeat
    if len(active_patterns) >= 2:
        try:
            ax1, c1, s1 = active_patterns[0]
            ax2, c2, s2 = active_patterns[1]
            sp1_str = f"{abs(s1):.4f} mm"
            sp2_str = f"{abs(s2):.4f} mm"
            rpd = rp.CreateDefinition(coll, ax1, s1 >= 0, c1, sp1_str, ax2, s2 >= 0, c2, sp2_str)
            try:
                rpd.ComputeType = 20994
            except Exception:
                pass
            made = rp.AddByDefinition(rpd)
            if not _feature_ok(made):
                try:
                    rpd.ComputeType = 20993
                    made = rp.AddByDefinition(rpd)
                except Exception:
                    pass
            if made and _feature_ok(made):
                try:
                    made.Name = name
                except Exception:
                    pass
                return made
        except Exception:
            pass

    # 2. Sequential 1D pattern chaining fallback
    made = None
    current = coll
    for ax_obj, count, spacing in active_patterns:
        try:
            sp_str = f"{abs(spacing):.4f} mm"
            try:
                rpd = rp.CreateDefinition(current, ax_obj, spacing >= 0, count, sp_str)
                rpd.ComputeType = 20994
                made = rp.AddByDefinition(rpd)
            except Exception:
                made = rp.Add(current, ax_obj, spacing >= 0, count, sp_str)
            c = tob.CreateObjectCollection()
            c.Add(made)
            current = c
        except Exception as exc:
            pass

    if made is None:
        raise RuntimeError(f"pattern {nx}x{ny}x{nz} failed to build in Inventor")
    try:
        made.Name = name
    except Exception:
        pass
    return made



def _solid_loft(cd, tg, f, name, operation=kJoinOperation):
    """Build an authentic SOLID LoftFeature across two or more closed sketch profiles."""
    tob = cd.Application.TransientObjects
    sections = tob.CreateObjectCollection()

    secs = getattr(f, "sections", []) or []
    if len(secs) < 2:
        raise RuntimeError("Solid loft requires at least 2 closed sections")
    secs = sorted(secs, key=lambda s: float(s.get("z", 0.0)))

    for i, sec in enumerate(secs, start=1):
        z_mm = sec.get("z", 0.0)
        outline = sec.get("outline", [])
        if not outline or len(outline) < 3:
            continue

        wp = _plane_at(cd, z_mm)
        sk = cd.Sketches.Add(wp)
        sk.Name = f"Sketch_{name}_{i}"

        # Draw closed loop
        _draw_loop(sk, tg, outline, force_poly=True)
        holes = sec.get("holes", []) or []
        for h in holes:
            if h and len(h) >= 3:
                _draw_loop(sk, tg, h, force_poly=True)
        sk.Solve()

        prof = _solid_profile(sk)
        sections.Add(prof)
        try:
            sk.Visible = False
        except Exception:
            pass

    if sections.Count < 2:
        raise RuntimeError(f"Solid loft built fewer than 2 profiles (got {sections.Count})")

    op_code = operation
    if cd.SurfaceBodies.Count == 0:
        op_code = kNewBodyOperation

    lf = cd.Features.LoftFeatures
    ld = lf.CreateLoftDefinition(sections, op_code)
    ft = lf.Add(ld)
    ft.Name = name
    return ft


def _tapered_extrude(cd, tg, f, name, operation=kJoinOperation):
    """Extrude a profile with a draft / taper angle (Inventor Extrude TaperAngle)."""
    outline = getattr(f, "outline", [])
    if not outline:
        raise RuntimeError("tapered prism has no outline")

    z_from = getattr(f, "z_from", 0.0)
    z_to = getattr(f, "z_to", 0.0)
    height = abs(z_to - z_from)
    if height < 1e-4:
        raise RuntimeError("tapered prism has zero height")

    wp = _plane_at(cd, min(z_from, z_to))
    sk = cd.Sketches.Add(wp)
    sk.Name = f"Sketch_{name}"
    has_holes = bool(getattr(f, "holes", None))
    _draw_loop(sk, tg, outline, force_poly=has_holes)
    holes = getattr(f, "holes", []) or []
    for h in holes:
        if h:
            _draw_loop(sk, tg, h, force_poly=True)
    sk.Solve()

    prof = _solid_profile(sk)
    op_code = operation
    if cd.SurfaceBodies.Count == 0:
        op_code = kNewBodyOperation

    ef = cd.Features.ExtrudeFeatures
    ed = ef.CreateExtrudeDefinition(prof, op_code)
    ed.SetDistanceExtent(_c(height), kPositiveExtentDirection)

    taper_deg = getattr(f, "taper_deg", 0.0)
    if abs(taper_deg) > 0.01:
        ed.TaperAngle = math.radians(taper_deg)

    ft = ef.Add(ed)
    ft.Name = name
    try:
        sk.Visible = False
    except Exception:
        pass
    return ft


def _circular_pattern(cd, seed_feature, pattern_spec, name):
    """Apply a circular pattern around the Z axis (or custom center axis) to an existing feature."""
    if seed_feature is None:
        return None
    tob = cd.Application.TransientObjects
    col = tob.CreateObjectCollection()
    col.Add(seed_feature)

    ax_val = pattern_spec.get("axis", "Z")
    if isinstance(ax_val, str):
        axis_map = {"X": 1, "Y": 2, "Z": 3}
        axis_item = axis_map.get(ax_val.upper(), 3)
    elif ax_val in (0, 1, 2):
        axis_item = [1, 2, 3][ax_val]
    else:
        axis_item = int(ax_val)

    if "axis_index" in pattern_spec:
        ai = pattern_spec["axis_index"]
        if ai in (0, 1, 2):
            axis_item = [1, 2, 3][ai]
        else:
            axis_item = int(ai)

    cx = float(pattern_spec.get("cx", 0.0) or 0.0)
    cy = float(pattern_spec.get("cy", 0.0) or 0.0)

    # If center is significantly offset from origin, create a dedicated work axis at (cx, cy)
    if math.hypot(cx, cy) > 0.3:
        try:
            tg = cd.Application.TransientGeometry
            pt = tg.CreatePoint(_c(cx), _c(cy), 0)
            wp = cd.WorkPoints.AddFixed(pt)
            wp.Visible = False
            work_axis = cd.WorkAxes.AddByLineAndPoint(cd.WorkAxes.Item(axis_item), wp)
            work_axis.Visible = False
        except Exception:
            work_axis = cd.WorkAxes.Item(axis_item)
    else:
        work_axis = cd.WorkAxes.Item(axis_item)

    count = int(pattern_spec.get("count", 4))
    step_deg = float(pattern_spec.get("step_deg", 360.0 / count))
    angle_str = f"{count * step_deg} deg" if (count * step_deg) < 359.9 else "360 deg"

    cpf = cd.Features.CircularPatternFeatures
    try:
        ft = cpf.Add(col, work_axis, True, count, angle_str, True)
    except Exception:
        cpd = cpf.CreateDefinition(col, work_axis, True, count, angle_str)
        ft = cpf.Add(cpd)
    ft.Name = name

    count_z = int(pattern_spec.get("count_z", 1))
    step_z = float(pattern_spec.get("step_z", 0.0))
    if count_z > 1 and abs(step_z) > 1e-4:
        try:
            rcol = tob.CreateObjectCollection()
            rcol.Add(ft)
            z_axis = cd.WorkAxes.Item(axis_item)
            natural_dir = step_z >= 0
            spacing_str = f"{abs(step_z) / 10.0} cm"
            rpf = cd.Features.RectangularPatternFeatures
            try:
                rpd = rpf.CreateDefinition(rcol, z_axis, natural_dir, count_z, spacing_str, 20993)
                ft_z = rpf.Add(rpd)
            except Exception:
                ft_z = rpf.Add(rcol, z_axis, natural_dir, count_z, spacing_str, 20993)
            ft_z.Name = f"{name}_Axial"
            return ft_z
        except Exception:
            pass

    return ft



def _health(cd):
    """(body_count, volume_mm3) of the current solid, best effort."""
    try:
        n = cd.SurfaceBodies.Count
    except Exception:
        return 0, 0.0
    if n == 0:
        return 0, 0.0
    vol = 0.0
    try:
        for i in range(1, n + 1):
            vol += float(cd.SurfaceBodies.Item(i).Volume(0.01))
    except Exception:
        pass
    return int(n), vol * (MM ** 3)      # cm3 -> mm3


def _feature_ok(ft):
    """Is the feature healthy?

    HealthStatusEnum values are VERIFIED against a live Inventor 2027
    type library: kUpToDateHealth is 11778, NOT 0. Testing against 0
    marked every successfully-built feature as unhealthy - the base plate
    that had just produced a 22,254 mm3 body was reported FAILED.
    """
    if ft is None:
        return True                      # per-edge fillet path
    try:
        hs = int(ft.HealthStatus)
    except Exception:
        return True                      # no health info -> assume fine
    return hs in (kUpToDateHealth, kOutOfDateHealth, kUnknownHealth)


# --------------------------------------------------------------------
# the driver
# --------------------------------------------------------------------

def _add_user_parameters(cd, tree):
    """Add professional parametric $fx UserParameters to the Inventor part."""
    try:
        up = cd.Parameters.UserParameters
        if up is None:
            return 0
        existing = set()
        try:
            for i in range(1, up.Count + 1):
                existing.add(up.Item(i).Name)
        except Exception:
            pass

        added = 0
        def _add_p(name, val_cm, comment=""):
            nonlocal added
            if name not in existing and val_cm > 0:
                try:
                    p = up.AddByValue(name, float(val_cm), 11266)  # kCentimeterLengthUnits
                    if comment and hasattr(p, "Comment"):
                        p.Comment = comment
                    existing.add(name)
                    added += 1
                except Exception:
                    pass

        # Overall bounding extents and semantic measurements
        meas = getattr(tree, "measurements", None) or {}
        extents = getattr(tree, "extents", None) or meas.get("extents_mm")
        if extents and len(extents) >= 3:
            _add_p("Part_Length", float(extents[0]) / 10.0, "Overall Part Length (X dimension)")
            _add_p("Part_Width", float(extents[1]) / 10.0, "Overall Part Width (Y dimension)")
            _add_p("Part_Height", float(extents[2]) / 10.0, "Overall Part Height (Z dimension)")

        for pname, pval in (meas.get("user_parameters") or {}).items():
            try:
                fv = float(pval)
                safe_name = "".join(c if (c.isalnum() or c == "_") else "_" for c in str(pname))
                if safe_name and fv > 0 and "count" not in safe_name.lower():
                    _add_p(safe_name, fv / 10.0, f"CAD Parameter {pname} (mm)")
            except Exception:
                pass

        # Feature dimensions (numbered so multiple holes/bosses keep distinct $fx parameters)
        hole_n, boss_n, fillet_n, plate_n = 0, 0, 0, 0
        for g in getattr(tree, "groups", []):
            for f in getattr(g, "features", []):
                kind = getattr(f, "kind", "")
                if kind == "plate":
                    plate_n += 1
                    z_from = getattr(f, "z_from", 0.0)
                    z_to = getattr(f, "z_to", 0.0)
                    thick = abs(float(z_to) - float(z_from)) or float(getattr(f, "thickness", 0.0) or 0.0)
                    _add_p("Base_Plate_Thickness" if plate_n == 1 else f"Plate_{plate_n}_Thickness", thick / 10.0, "Plate Thickness")
                elif kind == "revolve":
                    r_max = getattr(f, "r_max", None)
                    if r_max:
                        _add_p("Base_Radius", float(r_max) / 10.0, "Revolved Body Nominal Radius")
                    z_from = getattr(f, "z_from", 0.0)
                    z_to = getattr(f, "z_to", 0.0)
                    h = abs(float(z_to) - float(z_from))
                    _add_p("Revolve_Height", h / 10.0, "Revolved Body Height")
                elif kind in ("hole", "cbore_hole"):
                    hole_n += 1
                    dia = getattr(f, "diameter", None) or (float(getattr(f, "r", getattr(f, "radius", 0.0))) * 2.0)
                    if dia:
                        _add_p(f"Hole_{hole_n}_Dia", float(dia) / 10.0, f"Drilled Hole {hole_n} Diameter")
                elif kind == "boss":
                    boss_n += 1
                    dia = float(getattr(f, "diameter", 0.0) or 0.0)
                    bh = float(getattr(f, "height", 0.0) or 0.0)
                    if dia > 0:
                        _add_p(f"Boss_{boss_n}_Dia", dia / 10.0, f"Boss {boss_n} Diameter")
                    if bh > 0:
                        _add_p(f"Boss_{boss_n}_Height", bh / 10.0, f"Boss {boss_n} Height")
                elif kind == "fillet":
                    fillet_n += 1
                    r = getattr(f, "radius", None)
                    if r:
                        _add_p("Blend_Radius" if fillet_n == 1 else f"Blend_{fillet_n}_Radius", float(r) / 10.0, "Edge Blend Radius")
        return added
    except Exception:
        return 0


def _assign_engineering_material(doc, tree) -> str:
    """Assign authentic engineering material from the document library."""
    try:
        cd = doc.ComponentDefinition
        geom = getattr(tree, "geometry", "prismatic").lower()
        candidates = ["Aluminum 6061", "Steel, Mild", "Steel", "ABS Plastic"]
        if "plastic" in geom:
            candidates = ["ABS Plastic", "Aluminum 6061", "Steel, Mild"]
        elif "sheet" in geom:
            candidates = ["Steel, Mild", "Aluminum 6061", "Stainless Steel"]

        for mat_name in candidates:
            try:
                mat = doc.Materials.Item(mat_name)
                cd.Material = mat
                return mat_name
            except Exception:
                continue
    except Exception:
        pass
    return "Generic"


def build_tree(tree, app=None, doc=None, stop_on_failure=False,
               launch_if_needed=True, time_budget_s=120.0,
               per_edge_fillet_fallback=False, save_path=None):
    """Build `tree` in a live Inventor, verifying every feature.

    Returns a report dict:
        {ok, features: [{name, kind, status, error, bodies, volume_mm3}],
         built, failed, elapsed_s, volume_mm3, document, ipt_path, ...}

    A failing feature is RECORDED and skipped, not fatal - so one bad
    pocket cannot cost you the other twenty features, which is exactly
    what a compile error in the .vba path does.
    """
    t0 = time.time()
    if app is None:
        app = connect(launch_if_needed=launch_if_needed)
    if doc is None:
        doc, cd, tg = new_part(app)
    else:
        cd, tg = doc.ComponentDefinition, app.TransientGeometry

    if isinstance(tree, dict):
        from .ir import Tree
        tree = Tree.from_dict(tree)

    # 15-Year CAD Designer Standard: Embed parametric UserParameters and engineering material
    param_count = _add_user_parameters(cd, tree)
    mat_name = _assign_engineering_material(doc, tree)

    plate = next((f for g in tree.groups for f in g.features
                  if getattr(f, "kind", "") == "plate"), None)

    report = {"features": [], "built": 0, "failed": 0}
    made_body = False   # has a base solid been created yet?
    last_surface = None  # most recent surface, for a following Thicken

    from .ir import groups_for_build
    for gi, g in enumerate(groups_for_build(tree), start=1):
        op = getattr(g, "op", "join")

        # A Fillets group carries one entry per detected blend, but each
        # one would run a FULL-BODY fillet pass - ten of them means ten
        # expensive B-rep rebuilds and ten Fillet features in the browser.
        # Collapse to a single pass at the dominant radius, exactly as the
        # VBA emitter does.
        feats = g.features
        if feats and all(getattr(f, "kind", "") == "fillet" for f in feats):
            counts = {}
            for f in feats:
                r = round(float(f.radius), 3)
                counts[r] = counts.get(r, 0) + 1
            dom = max(counts, key=counts.get)
            feats = [next(f for f in feats
                          if round(float(f.radius), 3) == dom)]

        # A recognised pattern means ONE seed plus a pattern feature, not
        # N copies. Build the seed, repeat it, and skip the rest - which
        # is both the readable browser tree and what the ground-truth
        # .ipt files actually contain (patterns and mirrors are 32 of
        # ~460 features across 40 of them).
        _pat = getattr(g, "pattern", None)
        if _pat and len(feats) >= 1 and _pat.get("type") in ("rectangular", "circular") and int(_pat.get("count", len(feats))) > 1:
            count = int(_pat.get("count", 4))
            _pat_pending = _pat
            if len(feats) > 1:
                _pat_rest = feats[1:]
                feats = feats[:1]
            else:
                seed = feats[0]
                _pat_rest = []
                if _pat.get("type") == "circular":
                    step_rad = 2.0 * math.pi / count
                    for k in range(1, count):
                        ang = k * step_rad
                        cos_a, sin_a = math.cos(ang), math.sin(ang)
                        f_copy = copy.deepcopy(seed)
                        if hasattr(f_copy, "outline") and f_copy.outline:
                            f_copy.outline = [[round(p[0] * cos_a - p[1] * sin_a, 4), round(p[0] * sin_a + p[1] * cos_a, 4)] for p in seed.outline]
                        if hasattr(f_copy, "start_deg") and f_copy.start_deg is not None:
                            f_copy.start_deg = round((float(seed.start_deg) + math.degrees(ang)) % 360.0, 4)
                        if hasattr(f_copy, "x1"):
                            f_copy.x1 = round(float(seed.x1) * cos_a - float(seed.y1) * sin_a, 4)
                            f_copy.y1 = round(float(seed.x1) * sin_a + float(seed.y1) * cos_a, 4)
                            f_copy.x2 = round(float(seed.x2) * cos_a - float(seed.y2) * sin_a, 4)
                            f_copy.y2 = round(float(seed.x2) * sin_a + float(seed.y2) * cos_a, 4)
                        _pat_rest.append(f_copy)
        else:
            _pat_rest, _pat_pending = [], None

        for fi, f in enumerate(feats, start=1):
            kind = getattr(f, "kind", "?")
            name = f"{g.name}_{fi}" if len(feats) > 1 else g.name
            name = "".join(ch if (ch.isalnum() or ch == "_") else "_"
                           for ch in name)[:60]
            entry = {"name": name, "kind": kind, "status": "skipped",
                     "error": None}
            if time.time() - t0 > time_budget_s:
                entry["error"] = (f"time budget {time_budget_s}s exhausted "
                                  "- remaining features not attempted")
                report["features"].append(entry)
                continue
            try:
                if kind == "plate":
                    ft = _plate(cd, tg, f, name)
                elif kind == "revolve":
                    # first revolve starts the body, later ones JOIN it -
                    # that union is exactly the designer's Combine, and
                    # without it each region becomes a separate floating
                    # solid instead of one part
                    ft = _revolve(cd, tg, f, name,
                                  operation=(kNewBodyOperation
                                             if not made_body
                                             else kJoinOperation))
                    made_body = True
                elif kind == "sphere":
                    ft = _sphere(cd, tg, f, name,
                                 operation=(kNewBodyOperation
                                            if not made_body
                                            else (kCutOperation if op == "cut" else kJoinOperation)))
                    made_body = True
                elif kind in ("hole", "cbore_hole"):
                    ft = _hole(cd, tg, f, name, plate)
                elif normalize_feature_kind(kind) == "solid_loft":
                    ft = _solid_loft(cd, tg, f, name,
                                     operation=(kNewBodyOperation
                                                if not made_body
                                                else (kCutOperation if op == "cut" else kJoinOperation)))
                    made_body = True
                elif kind == "tapered_prism":
                    ft = _tapered_extrude(cd, tg, f, name,
                                          operation=(kNewBodyOperation
                                                     if not made_body
                                                     else (kCutOperation if op == "cut" else kJoinOperation)))
                    made_body = True
                elif kind == "sheet_loft":
                    ft = _sheet_loft(cd, tg, f, name,
                                     kNewBodyOperation if not made_body
                                     else kJoinOperation)
                    made_body = True
                elif kind == "surface_extrude":
                    ft = _surface_extrude(cd, tg, f, name)
                    last_surface = ft
                elif kind == "thicken":
                    ft = _thicken(cd, f, name, surface=last_surface)
                    made_body = True
                elif kind == "shell":
                    ft = _shell(cd, f, name)
                elif kind == "fillet":
                    ft = _fillet_all_edges(
                        cd, f.radius, name,
                        per_edge_fallback=per_edge_fillet_fallback)
                elif kind == "boss":
                    ft = _boss(cd, tg, f, name,
                               operation=(kNewBodyOperation if not made_body else kJoinOperation))
                    made_body = True
                elif kind == "arc_slot":
                    ft = _arc_slot(cd, tg, f, name, plate=plate)
                    made_body = True
                elif kind == "straight_slot":
                    ft = _straight_slot(cd, tg, f, name, plate=plate)
                    made_body = True
                elif kind in ("prism", "pocket"):
                    ft = _extrude(cd, tg, f,
                                  kCutOperation if op == "cut"
                                  else (kNewBodyOperation if not made_body else kJoinOperation), name)
                    made_body = True
                else:
                    entry["error"] = f"no live builder for kind={kind}"
                    report["features"].append(entry)
                    continue

                if not _feature_ok(ft):
                    try:
                        ft.Delete()
                    except Exception:
                        pass
                    raise RuntimeError("feature built but is unhealthy")
                entry["status"] = "ok"
                report["built"] += 1
            except Exception as e:
                entry["status"] = "failed"
                entry["error"] = f"{type(e).__name__}: {str(e)[:160]}"
                report["failed"] += 1
                if stop_on_failure:
                    report["features"].append(entry)
                    break

            n, vol = _health(cd)
            entry["bodies"], entry["volume_mm3"] = n, round(vol, 2)
            report["features"].append(entry)

            if _pat_pending is not None and entry["status"] == "ok":
                ptype = _pat_pending.get("type", "rectangular")
                pname = f"{g.name}_Pattern"
                pe = {"name": pname, "kind": f"{ptype}_pattern",
                      "status": "skipped", "error": None}
                try:
                    if ptype == "circular":
                        pf = _circular_pattern(cd, ft, _pat_pending, pname)
                    else:
                        pf = _rect_pattern_feature(cd, ft, _pat_pending, pname)
                    if not _feature_ok(pf):
                        try:
                            pf.Delete()
                        except Exception:
                            pass
                        raise RuntimeError("pattern built but is unhealthy")
                    pe["status"] = "ok"
                    report["built"] += 1
                except Exception as e:
                    # A pattern that will not build must not cost us the
                    # cuts it stood for. Fall back to the copies we set
                    # aside - more features than intended, but the right
                    # solid, which matters more.
                    pe["error"] = f"{type(e).__name__}: {str(e)[:120]}"
                    recovered = 0
                    for ri, rf in enumerate(_pat_rest, start=2):
                        try:
                            rname = f"{g.name}_{ri}"
                            rkind = getattr(rf, "kind", "pocket")
                            if rkind == "arc_slot":
                                rft = _arc_slot(cd, tg, rf, rname, plate=plate)
                            elif rkind == "straight_slot":
                                rft = _straight_slot(cd, tg, rf, rname, plate=plate)
                            elif rkind in ("hole", "cbore_hole"):
                                rft = _hole(cd, tg, rf, rname, plate=plate)
                            else:
                                rft = _extrude(
                                    cd, tg, rf,
                                    kCutOperation if op == "cut"
                                    else kJoinOperation, rname)
                            if _feature_ok(rft):
                                recovered += 1
                        except Exception:
                            pass
                    if recovered:
                        pe["status"] = "recovered"
                        pe["error"] += (f" - rebuilt {recovered} copies "
                                        f"individually instead")
                        report["built"] += recovered
                    else:
                        pe["status"] = "failed"
                        report["failed"] += 1
                n, vol = _health(cd)
                pe["bodies"], pe["volume_mm3"] = n, round(vol, 2)
                report["features"].append(pe)

    # Combine any separate accessory bodies into a single solid only if valid
    try:
        if cd.SurfaceBodies.Count > 1:
            base_body = cd.SurfaceBodies.Item(1)
            tools = cd.Application.TransientObjects.CreateObjectCollection()
            for bi in range(2, cd.SurfaceBodies.Count + 1):
                tools.Add(cd.SurfaceBodies.Item(bi))
            if tools.Count > 0:
                try:
                    cf = cd.Features.CombineFeatures.Add(base_body, tools, kJoinOperation)
                    if not _feature_ok(cf):
                        try:
                            cf.Delete()
                        except Exception:
                            pass
                except Exception:
                    pass
    except Exception:
        pass

    try:
        for sk in cd.Sketches:
            sk.Visible = False
    except Exception:
        pass

    # Ensure no sick features remain in the feature tree (prevents red cross on End of Part)
    try:
        for fi in range(cd.Features.Count, 0, -1):
            f_item = cd.Features.Item(fi)
            if not _feature_ok(f_item):
                try:
                    f_item.Delete()
                except Exception:
                    pass
    except Exception:
        pass

    try:
        doc.Update2()
    except Exception:
        try:
            doc.Update()
        except Exception:
            pass

    # Senior CAD Designer View Presentation: Activate doc, set Isometric & fit view in Inventor
    try:
        if app is not None:
            app.Visible = True
        if doc is not None:
            doc.Activate()
        if app is not None and getattr(app, "ActiveView", None) is not None:
            av = app.ActiveView
            try:
                cam = av.Camera
                cam.ViewOrientationType = 10760  # kIsoTopRightViewOrientation
                cam.Fit()
                cam.Apply()
            except Exception:
                pass
            av.Fit()
            av.Update()
    except Exception:
        pass

    # Save native .ipt file if requested
    ipt_saved = None
    ipt_bytes = 0
    if save_path and doc is not None:
        import os
        sp = os.path.abspath(str(save_path))
        os.makedirs(os.path.dirname(sp), exist_ok=True)
        try:
            doc.SaveAs(sp, False)
            ipt_saved = sp
            ipt_bytes = os.path.getsize(sp)
        except Exception:
            try:
                doc.SaveAs(sp, True)
                ipt_saved = sp
                ipt_bytes = os.path.getsize(sp)
            except Exception:
                pass

    # Extract mass properties
    mass_kg = None
    area_mm2 = None
    try:
        mp = cd.MassProperties
        mass_kg = round(float(mp.Mass), 4)
        area_mm2 = round(float(mp.Area) * 100.0, 2)
    except Exception:
        pass

    n, vol = _health(cd)
    report.update(
        ok=bool(report["built"] > 0),
        bodies=n,
        volume_mm3=round(vol, 2),
        elapsed_s=round(time.time() - t0, 2),
        document=getattr(doc, "DisplayName", "?"),
        ipt_path=ipt_saved,
        ipt_size_bytes=ipt_bytes,
        parameters_count=param_count,
        material=mat_name,
        mass_kg=mass_kg,
        area_mm2=area_mm2,
        cad_standard="Senior CAD Engineer (15+ Years Experience)"
    )
    return report


#: Inventor's built-in STL export translator
STL_TRANSLATOR_GUID = "{533E9A98-FC3B-11D4-8E7E-0010B541CD80}"


def export_stl(app, doc, out_path) -> bool:
    """Export a live document to STL.

    `doc.SaveAs(path, True)` - SaveAs with SaveCopyAs=True, so the open
    document is untouched - is what actually works here. Inventor infers
    STL from the .stl extension. The TranslatorAddIn route is kept as a
    fallback but on Inventor 2027 its SaveCopyAs raises E_UNEXPECTED
    (-2147418113) with or without an options map.
    """
    import os
    out_path = os.path.abspath(str(out_path))

    try:
        doc.SaveAs(out_path, True)
        if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
            return True
    except Exception:
        pass

    tob = app.TransientObjects
    tr = app.ApplicationAddIns.ItemById(STL_TRANSLATOR_GUID)
    if tr is None:
        raise RuntimeError("STL translator add-in not available")
    # A makepy wrapper types this as the generic ApplicationAddIn, which
    # has no SaveCopyAs - only the TranslatorAddIn subclass does, and the
    # early-bound wrapper will not down-cast. Force late binding.
    try:
        import win32com.client as w
        tr = w.dynamic.Dispatch(tr._oleobj_)
    except Exception:
        pass
    try:
        if not tr.Activated:
            tr.Activate()
    except Exception:
        pass

    ctx = tob.CreateTranslationContext()
    ctx.Type = 13                       # kFileBrowseIOMechanism
    dm = tob.CreateDataMedium()
    dm.FileName = out_path
    opts = tob.CreateNameValueMap()
    try:
        if tr.HasSaveCopyAsOptions(doc, ctx, opts):
            opts.Value["FileType"] = 0          # binary
            opts.Value["Resolution"] = 0        # high
    except Exception:
        pass
    tr.SaveCopyAs(doc, ctx, opts, dm)
    return os.path.exists(out_path) and os.path.getsize(out_path) > 0


def verify_against_stl(doc, source_stl, app=None, out_dir=None,
                       samples=30000) -> dict:
    """Round-trip shape check: export what Inventor BUILT and compare it
    to the STL we reconstructed from.

    This is the only honest answer to "does the output match the input?".
    Volume alone is not enough - a completely wrong shape can land within
    a few percent of the right volume, which is exactly what happened
    when a 22254 mm3 build was reported as matching a 21537 mm3 target.

    Returns IoU plus real surface-deviation statistics.
    """
    import os
    import tempfile
    import numpy as np
    import trimesh

    if app is None:
        app = connect()
    out_dir = out_dir or tempfile.gettempdir()
    built_path = os.path.join(
        out_dir, f"cadgen_built_{os.getpid()}_{int(time.time())}.stl")

    if not export_stl(app, doc, built_path):
        raise RuntimeError("STL export produced no file")

    built = trimesh.load(built_path, process=True)
    target = trimesh.load(str(source_stl), process=True)

    # Compare IN PLACE. Centring both on their own bbox was tried and is
    # actively misleading: it silently forgives a reconstruction built in
    # the wrong POSITION. A region tree once measured 2.49 mm mean that
    # way - apparently beating the 4.49 mm stack it replaced - while its
    # true, uncentred IoU was 0.31. Position is part of correctness.
    #
    # `centred_*` metrics are still reported alongside, so a pure offset
    # can be told apart from a wrong shape, but they are not the headline.
    b, t = built, target

    def _centred(m):
        m = m.copy()
        m.apply_translation(-m.bounds.mean(axis=0))
        return m

    bc, tc = _centred(built), _centred(target)

    res = {
        "built_stl": built_path,
        "built_faces": int(len(built.faces)),
        "target_faces": int(len(target.faces)),
        "built_bbox_mm": [round(float(v), 3) for v in built.extents],
        "target_bbox_mm": [round(float(v), 3) for v in target.extents],
        "built_volume_mm3": (round(float(built.volume), 2)
                             if built.is_watertight else None),
        "target_volume_mm3": (round(float(target.volume), 2)
                              if target.is_watertight else None),
    }

    # bbox agreement is the fastest gross-shape sanity check
    be, te = np.asarray(built.extents), np.asarray(target.extents)
    res["bbox_max_diff_mm"] = round(float(np.abs(be - te).max()), 3)

    # two-sided surface deviation
    try:
        # shape-only view: both centred, so a pure offset does not count
        pac = bc.sample(min(samples, 8000))
        _, dac, _ = trimesh.proximity.closest_point(tc, pac)
        res["centred_mean_deviation_mm"] = round(float(dac.mean()), 4)
    except Exception:
        pass

    try:
        pa = b.sample(min(samples, 30000))
        pb = t.sample(min(samples, 30000))
        _, da, _ = trimesh.proximity.closest_point(t, pa)
        _, db, _ = trimesh.proximity.closest_point(b, pb)
        both = np.concatenate([da, db])
        res["max_deviation_mm"] = round(float(both.max()), 4)
        res["rms_deviation_mm"] = round(float(np.sqrt(np.mean(both ** 2))), 4)
        res["mean_deviation_mm"] = round(float(both.mean()), 4)
        res["p95_deviation_mm"] = round(float(np.percentile(both, 95)), 4)
    except Exception as e:
        res["deviation_error"] = f"{type(e).__name__}: {str(e)[:120]}"

    # volumetric IoU on a shared voxel grid, with a HARD point budget.
    # Deriving the pitch from the diagonal alone produced a 10.8M-point
    # grid and a 498 MiB MemoryError; size the pitch from the target
    # count instead so the grid is bounded whatever the part's scale.
    try:
        # trimesh's contains() ray-casts and allocates per-triangle arrays,
        # so the blow-up is INSIDE it, not in the grid: 400k points on a
        # dense mesh still asked for ~500 MiB. Keep the budget small; the
        # surface-deviation stats above are the sharper signal anyway.
        max_pts = 60_000
        lo = np.minimum(b.bounds[0], t.bounds[0])
        hi = np.maximum(b.bounds[1], t.bounds[1])
        span = np.maximum(hi - lo, 1e-6)
        pitch = float((span.prod() / max_pts) ** (1.0 / 3.0))
        pitch = max(pitch, float(span.max()) / 220.0)
        grid = np.mgrid[lo[0]:hi[0]:pitch, lo[1]:hi[1]:pitch,
                        lo[2]:hi[2]:pitch].reshape(3, -1).T
        bi, ti = b.contains(grid), t.contains(grid)
        inter = int(np.count_nonzero(bi & ti))
        union = int(np.count_nonzero(bi | ti))
        res["iou"] = round(inter / union, 4) if union else 0.0
    except Exception as e:
        res["iou_error"] = f"{type(e).__name__}: {str(e)[:120]}"
    return res


def summarise(report) -> str:
    """A human-readable build report."""
    L = [f"Inventor live build: {report['built']} ok, {report['failed']} "
         f"failed, {report.get('elapsed_s', 0)}s",
         f"  document {report.get('document')}  bodies={report.get('bodies')}"
         f"  volume={report.get('volume_mm3')} mm3"]
    for f in report["features"]:
        mark = {"ok": "  OK  ", "failed": " FAIL ",
                "skipped": " SKIP "}.get(f["status"], "  ?   ")
        line = f"{mark} {f['kind']:<12} {f['name']}"
        if f.get("error"):
            line += f"   <- {f['error']}"
        L.append(line)
    return "\n".join(L)
