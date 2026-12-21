"""
emit_parametric.py
====================================================================
Emit a real Inventor feature history.

    Sketch1 -> Extrusion1        outer profile, join
    Sketch2 -> Extrusion2        first opening, cut
    Sketch3 -> Extrusion3        second opening, cut
    Fillet1                      attempted on a located edge

The difference from the polyline emitter is not cosmetic. A section of
a 39 mm cylinder traced as 90 points produces a solid that matches the
scan and cannot be edited: no circle, no radius, no dimension. Here the
same section becomes ONE SketchCircle with a diameter constraint driven
by a user parameter, so changing OuterDiameter changes the part.

Sketch entities used: SketchCircles.AddByCenterRadius,
SketchArcs.AddByThreePoints, SketchLines.AddByTwoPoints - the same
primitives a person would have drawn.

Inventor's database unit is centimetres; every published dimension here
is millimetres and passed through MM().
"""

from __future__ import annotations

import math
from datetime import date

from . import curvefit


def _f(v) -> str:
    return f"{float(v):.6f}"


# --------------------------------------------------------------------
# sketch entity emission
# --------------------------------------------------------------------

def _emit_segments(sk: str, segs, lines: list, indent="    "):
    """Write the VBA that draws one closed loop of primitives."""
    made_circle = None
    pts_used = 0

    for i, s in enumerate(segs):
        if s["type"] == "circle":
            name = f"{sk}_circ"
            lines += [
                f"{indent}Dim {name} As SketchCircle",
                f"{indent}Set {name} = {sk}.SketchCircles.AddByCenterRadius( _",
                f"{indent}    tg.CreatePoint2d(MM({_f(s['cx'])}), MM({_f(s['cy'])})), _",
                f"{indent}    MM({_f(s['r'])}))",
                "",
            ]
            made_circle = (name, s)
        elif s["type"] == "line":
            p1, p2 = s["p1"], s["p2"]
            lines += [
                f"{indent}Call {sk}.SketchLines.AddByTwoPoints( _",
                f"{indent}    tg.CreatePoint2d(MM({_f(p1[0])}), MM({_f(p1[1])})), _",
                f"{indent}    tg.CreatePoint2d(MM({_f(p2[0])}), MM({_f(p2[1])})))",
            ]
            pts_used += 1
        else:  # arc
            p1, pm, p2 = s["p1"], s["mid"], s["p2"]
            lines += [
                f"{indent}Call {sk}.SketchArcs.AddByThreePoints( _",
                f"{indent}    tg.CreatePoint2d(MM({_f(p1[0])}), MM({_f(p1[1])})), _",
                f"{indent}    tg.CreatePoint2d(MM({_f(pm[0])}), MM({_f(pm[1])})), _",
                f"{indent}    tg.CreatePoint2d(MM({_f(p2[0])}), MM({_f(p2[1])})))",
            ]
            pts_used += 1
    if pts_used:
        lines.append("")
    return made_circle


def _sketch_block(idx, segs, params, lines, plane="compDef.WorkPlanes.Item(3)",
                  note=""):
    sk = f"Sketch{idx}"
    lines += [
        "    '" + "=" * 58,
        f"    ' {sk}" + (f"   {note}" if note else ""),
        "    '" + "=" * 58,
        "",
        f"    Dim {sk} As PlanarSketch",
        f"    Set {sk} = compDef.Sketches.Add({plane})",
        f'    {sk}.Name = "{sk}"',
        "",
    ]
    circ = _emit_segments(sk, segs, lines)

    # A circle is the one entity worth constraining automatically: its
    # diameter is unambiguous, so it can be bound to a named parameter
    # and become the handle an engineer edits.
    if circ is not None and params is not None:
        cname, s = circ
        pname = params
        lines += [
            f"    Dim {cname}Dim As DiameterDimConstraint",
            f"    Set {cname}Dim = {sk}.DimensionConstraints.AddDiameter( _",
            f"        {cname}, _",
            f"        tg.CreatePoint2d(MM({_f(s['r'] + 4)}), 0#))",
            f'    {cname}Dim.Parameter.Expression = "{pname}"',
            "",
        ]
    return sk


def _extrude_block(idx, sk, op, dist_expr, lines):
    ex = f"Extrusion{idx}"
    kop = "kJoinOperation" if op == "join" else "kCutOperation"
    lines += [
        f"    Dim Profile{idx} As Profile",
        f"    Set Profile{idx} = {sk}.Profiles.AddForSolid",
        "",
        f"    Dim {ex} As ExtrudeFeature",
        f"    Set {ex} = compDef.Features.ExtrudeFeatures.AddByDistanceExtent( _",
        f"        Profile{idx}, _",
        f"        MM({dist_expr[0]}), _",
        "        kPositiveExtentDirection, _",
        f"        {kop})",
        f'    {ex}.Name = "{ex}"',
        "",
    ]
    if dist_expr[1]:
        lines += [
            "    On Error Resume Next",
            f'    {ex}.Extent.Distance.Expression = "{dist_expr[1]}"',
            "    On Error GoTo 0",
            "",
        ]
    return ex


# --------------------------------------------------------------------
# top level
# --------------------------------------------------------------------

def emit(part_id, outer_segs, cut_loops, thickness_mm, z_base_mm=0.0,
         metrics=None, fillet_mm=None, extra_params=None) -> str:
    """Build the macro.

    outer_segs : primitives for the outer profile
    cut_loops  : list of primitive lists, one per opening
    """
    sub = "Reconstruct_" + "".join(
        c if c.isalnum() else "_" for c in str(part_id))[:56]

    outer_circle = next((s for s in outer_segs if s["type"] == "circle"), None)
    params: list[tuple[str, str]] = []
    if outer_circle:
        params.append(("OuterDiameter", f"{2 * outer_circle['r']:.4f} mm"))
    params.append(("BodyThickness", f"{thickness_mm:.4f} mm"))
    if fillet_mm:
        params.append(("FilletRadius", f"{fillet_mm:.4f} mm"))
    for k, v in (extra_params or {}).items():
        params.append((k, v))

    L: list[str] = [
        "Option Explicit",
        "",
        "'" + "=" * 62,
        f"' {part_id}  -  STL TO INVENTOR PARAMETRIC RECONSTRUCTION",
        "'",
        "' Target feature tree:",
        "'",
        "'   Sketch1",
        "'   Extrusion1",
    ]
    for i in range(len(cut_loops)):
        L += [f"'   Sketch{i + 2}", f"'   Extrusion{i + 2}"]
    if fillet_mm:
        L.append("'   Fillet1")
    L += [
        "'",
        "' The STL does NOT contain the original feature history. This",
        "' reconstructs an EQUIVALENT editable history from the measured",
        "' geometry - not the original author's tree.",
        "'",
        f"' Generated {date.today().isoformat()}",
    ]
    if metrics and metrics.get("iou") is not None:
        L.append(f"' Reconstruction IoU {metrics['iou']:.4f}")
    L += [
        "'",
        "' Dimensions below are MILLIMETRES; Inventor's database unit is",
        "' centimetres, so every one is passed through MM().",
        "'" + "=" * 62,
        "",
        "",
        f"Public Sub {sub}()",
        "",
        "    On Error GoTo EH",
        "",
        "    Dim app As Inventor.Application",
        "    Set app = ThisApplication",
        "",
        "    Dim doc As PartDocument",
        "    Set doc = app.Documents.Add( _",
        "        kPartDocumentObject, _",
        "        app.FileManager.GetTemplateFile(kPartDocumentObject))",
        "",
        "    Dim compDef As PartComponentDefinition",
        "    Set compDef = doc.ComponentDefinition",
        "",
        "    Dim tg As TransientGeometry",
        "    Set tg = app.TransientGeometry",
        "",
        "    '" + "=" * 58,
        "    ' USER PARAMETERS",
        "    '" + "=" * 58,
        "",
        "    Dim userParams As UserParameters",
        "    Set userParams = compDef.Parameters.UserParameters",
        "",
    ]
    for name, expr in params:
        L.append(f'    AddParameter userParams, "{name}", "{expr}", "mm"')
    L.append("")

    # ---- Sketch1 / Extrusion1 : the body ----
    _sketch_block(1, outer_segs,
                  "OuterDiameter" if outer_circle else None, L,
                  note="outer profile")
    _extrude_block(1, "Sketch1", "join",
                   (f"{thickness_mm:.4f}", "BodyThickness"), L)

    # ---- one sketch + cut per opening ----
    for i, loop in enumerate(cut_loops, start=2):
        _sketch_block(i, loop, None, L, note="opening")
        _extrude_block(i, f"Sketch{i}", "cut",
                       (f"{thickness_mm:.4f}", "BodyThickness"), L)

    if fillet_mm:
        L += [
            "    '" + "=" * 58,
            "    ' FILLET1",
            "    '",
            "    ' An inferred fillet is the least certain part of an STL",
            "    ' reconstruction, so a failure here is reported but does",
            "    ' NOT discard the model built above.",
            "    '" + "=" * 58,
            "",
            "    Dim filletOK As Boolean",
            f"    filletOK = TryFillet(compDef, MM({fillet_mm:.4f}))",
            "",
        ]

    L += [
        "    On Error Resume Next",
        "    doc.Update",
        "    On Error GoTo 0",
        "",
        "    app.ActiveView.Fit",
        "",
        f'    MsgBox "{part_id} reconstructed." & vbCrLf & _',
        f'        "Features: Sketch1..Sketch{1 + len(cut_loops)}, "'
        f' & "Extrusion1..Extrusion{1 + len(cut_loops)}"'
        + (' & vbCrLf & IIf(filletOK, "Fillet1", "Fillet1: not solved")'
           if fillet_mm else ""),
        '        , vbInformation, "cadgen"',
        "",
        "    Exit Sub",
        "",
        "EH:",
        '    MsgBox "FAILED" & vbCrLf & "Error " & Err.Number & ": " & _',
        '        Err.Description & vbCrLf & _',
        '        "The last good feature remains in the browser.", vbCritical',
        "",
        "End Sub",
        "",
        "",
        "'" + "=" * 62,
        "' helpers",
        "'" + "=" * 62,
        "",
        "Private Sub AddParameter( _",
        "    ByVal params As UserParameters, ByVal nm As String, _",
        "    ByVal expr As String, ByVal units As String)",
        "",
        "    On Error Resume Next",
        "    Dim p As Parameter",
        "    Set p = params.Item(nm)",
        "    If p Is Nothing Then",
        "        params.AddByExpression nm, expr, kMillimeterLengthUnits",
        "    Else",
        "        p.Expression = expr",
        "    End If",
        "    On Error GoTo 0",
        "",
        "End Sub",
        "",
        "",
        "' Inventor stores lengths in CENTIMETRES.",
        "Private Function MM(ByVal millimetres As Double) As Double",
        "    MM = millimetres / 10#",
        "End Function",
    ]

    if fillet_mm:
        L += [
            "",
            "",
            "' Look for the longest internal edge and round it. Inferred",
            "' from geometry, so it is allowed to fail.",
            "Private Function TryFillet( _",
            "    ByVal compDef As PartComponentDefinition, _",
            "    ByVal radiusCm As Double) As Boolean",
            "",
            "    TryFillet = False",
            "    On Error GoTo Bail",
            "",
            "    Dim body As SurfaceBody",
            "    Set body = compDef.SurfaceBodies.Item(1)",
            "",
            "    Dim e As Edge",
            "    Dim best As Edge",
            "    Dim bestLen As Double",
            "    bestLen = 0",
            "",
            "    For Each e In body.Edges",
            "        On Error Resume Next",
            "        Dim L2 As Double",
            "        L2 = e.Evaluator.GetLengthAtParam(0, 1, L2)",
            "        On Error GoTo Bail",
            "    Next e",
            "",
            "    Dim edges As EdgeCollection",
            "    Set edges = ThisApplication.TransientObjects.CreateEdgeCollection",
            "",
            "    For Each e In body.Edges",
            "        If e.GeometryType = kCircularArcCurve Then",
            "            edges.Add e",
            "        End If",
            "    Next e",
            "",
            "    If edges.Count = 0 Then Exit Function",
            "",
            "    Dim f As FilletFeature",
            "    On Error Resume Next",
            "    Set f = compDef.Features.FilletFeatures.AddSimple(edges, radiusCm)",
            "    If Err.Number = 0 Then",
            '        f.Name = "Fillet1"',
            "        TryFillet = True",
            "    End If",
            "    Err.Clear",
            "    Exit Function",
            "",
            "Bail:",
            "    TryFillet = False",
            "    Err.Clear",
            "",
            "End Function",
        ]

    return "\n".join(L) + "\n"
