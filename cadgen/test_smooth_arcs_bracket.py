import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cadgen.core import inventor_desktop

vba = """Public Sub Main()
    On Error GoTo EH
    Dim app As Inventor.Application
    Set app = ThisApplication
    Dim doc As PartDocument
    Set doc = app.Documents.Add(kPartDocumentObject, , True)
    doc.Activate
    Dim cd As PartComponentDefinition
    Set cd = doc.ComponentDefinition
    Dim tg As TransientGeometry
    Set tg = app.TransientGeometry

    Dim pl As WorkPlane
    Set pl = cd.WorkPlanes.AddByPlaneAndOffset(cd.WorkPlanes.Item(3), 3.1)
    pl.Visible = False

    Dim sk As PlanarSketch
    Set sk = cd.Sketches.Add(pl)
    sk.Name = "Smooth_U_Bracket_Sketch"

    ' 1. Bottom inner line
    Dim l_bot_in As SketchLine
    Set l_bot_in = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(-0.900, -2.710), tg.CreatePoint2d(0.900, -2.710))

    ' 2. Right inner vertical base
    Dim l_r_vin As SketchLine
    Set l_r_vin = sk.SketchLines.AddByTwoPoints(l_bot_in.EndSketchPoint, tg.CreatePoint2d(0.900, -2.565))

    ' 3. Right inner lower arc (smooth S-curve)
    Dim a_r_in_lo As SketchArc
    Set a_r_in_lo = sk.SketchArcs.AddByThreePoints(l_r_vin.EndSketchPoint, tg.CreatePoint2d(0.849, -2.151), tg.CreatePoint2d(0.790, -1.781))

    ' 4. Right inner upper arc (smooth flare)
    Dim a_r_in_hi As SketchArc
    Set a_r_in_hi = sk.SketchArcs.AddByThreePoints(a_r_in_lo.EndSketchPoint, tg.CreatePoint2d(0.822, -1.539), tg.CreatePoint2d(0.924, -1.060))

    ' 5. Right top rim line
    Dim l_r_top As SketchLine
    Set l_r_top = sk.SketchLines.AddByTwoPoints(a_r_in_hi.EndSketchPoint, tg.CreatePoint2d(1.000, -1.060))

    ' 6. Right outer upper arc
    Dim a_r_out_hi As SketchArc
    Set a_r_out_hi = sk.SketchArcs.AddByThreePoints(l_r_top.EndSketchPoint, tg.CreatePoint2d(0.925, -1.539), tg.CreatePoint2d(0.890, -1.781))

    ' 7. Right outer lower arc
    Dim a_r_out_lo As SketchArc
    Set a_r_out_lo = sk.SketchArcs.AddByThreePoints(a_r_out_hi.EndSketchPoint, tg.CreatePoint2d(0.946, -2.151), tg.CreatePoint2d(1.000, -2.565))

    ' 8. Right outer vertical base
    Dim l_r_vout As SketchLine
    Set l_r_vout = sk.SketchLines.AddByTwoPoints(a_r_out_lo.EndSketchPoint, tg.CreatePoint2d(1.000, -2.810))

    ' 9. Bottom outer line
    Dim l_bot_out As SketchLine
    Set l_bot_out = sk.SketchLines.AddByTwoPoints(l_r_vout.EndSketchPoint, tg.CreatePoint2d(-1.000, -2.810))

    ' 10. Left outer vertical base
    Dim l_l_vout As SketchLine
    Set l_l_vout = sk.SketchLines.AddByTwoPoints(l_bot_out.EndSketchPoint, tg.CreatePoint2d(-1.000, -2.565))

    ' 11. Left outer lower arc
    Dim a_l_out_lo As SketchArc
    Set a_l_out_lo = sk.SketchArcs.AddByThreePoints(l_l_vout.EndSketchPoint, tg.CreatePoint2d(-0.946, -2.151), tg.CreatePoint2d(-0.890, -1.781))

    ' 12. Left outer upper arc
    Dim a_l_out_hi As SketchArc
    Set a_l_out_hi = sk.SketchArcs.AddByThreePoints(a_l_out_lo.EndSketchPoint, tg.CreatePoint2d(-0.925, -1.539), tg.CreatePoint2d(-1.000, -1.060))

    ' 13. Left top rim line
    Dim l_l_top As SketchLine
    Set l_l_top = sk.SketchLines.AddByTwoPoints(a_l_out_hi.EndSketchPoint, tg.CreatePoint2d(-0.924, -1.060))

    ' 14. Left inner upper arc
    Dim a_l_in_hi As SketchArc
    Set a_l_in_hi = sk.SketchArcs.AddByThreePoints(l_l_top.EndSketchPoint, tg.CreatePoint2d(-0.822, -1.539), tg.CreatePoint2d(-0.790, -1.781))

    ' 15. Left inner lower arc
    Dim a_l_in_lo As SketchArc
    Set a_l_in_lo = sk.SketchArcs.AddByThreePoints(a_l_in_hi.EndSketchPoint, tg.CreatePoint2d(-0.849, -2.151), tg.CreatePoint2d(-0.900, -2.565))

    ' 16. Left inner vertical base (closing loop back to l_bot_in.StartSketchPoint)
    Dim l_l_vin As SketchLine
    Set l_l_vin = sk.SketchLines.AddByTwoPoints(a_l_in_lo.EndSketchPoint, l_bot_in.StartSketchPoint)

    sk.Solve

    Dim df As ExtrudeDefinition
    Set df = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(sk.Profiles.AddForSolid, kNewBodyOperation)
    Call df.SetDistanceExtent(1.65, kSymmetricExtentDirection)
    Dim extFeat As ExtrudeFeature
    Set extFeat = cd.Features.ExtrudeFeatures.Add(df)
    extFeat.Name = "01_Base_Bracket_Extrusion"
    sk.Visible = False

    ' Cut the 2 mounting holes in the bottom
    Dim plHole As WorkPlane
    Set plHole = cd.WorkPlanes.AddByPlaneAndOffset(cd.WorkPlanes.Item(2), -2.76)
    plHole.Visible = False
    Dim skHole As PlanarSketch
    Set skHole = cd.Sketches.Add(plHole)
    Call skHole.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(0.0, 2.715), 0.15)
    Call skHole.SketchCircles.AddByCenterRadius(tg.CreatePoint2d(0.0, 3.485), 0.15)
    skHole.Solve

    Dim dfHole As ExtrudeDefinition
    Set dfHole = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(skHole.Profiles.AddForSolid, kCutOperation)
    Call dfHole.SetDistanceExtent(0.5, kSymmetricExtentDirection)
    Dim holeFeat As ExtrudeFeature
    Set holeFeat = cd.Features.ExtrudeFeatures.Add(dfHole)
    holeFeat.Name = "02_Mounting_Holes"
    skHole.Visible = False

    ' Pattern BOTH features together along Z axis!
    Dim pcol As ObjectCollection
    Set pcol = app.TransientObjects.CreateObjectCollection
    Call pcol.Add(extFeat)
    Call pcol.Add(holeFeat)

    Dim rp As RectangularPatternFeature
    Set rp = cd.Features.RectangularPatternFeatures.Add(pcol, cd.WorkAxes.Item(3), False, 2, "62.000 mm")
    rp.Name = "03_Bracket_Assembly_Pattern"

    ' Appearance: Chrome Polished
    Dim aLib As AssetLibrary, aAsset As Asset, oLocalAsset As Asset
    Set oLocalAsset = Nothing
    For Each aLib In app.AssetLibraries
        For Each aAsset In aLib.AppearanceAssets
            If InStr(1, aAsset.DisplayName, "Chrome - Polished", vbTextCompare) > 0 Or _
               InStr(1, aAsset.DisplayName, "Chrome", vbTextCompare) > 0 Then
                Set oLocalAsset = aAsset.CopyTo(doc)
                Exit For
            End If
        Next aAsset
        If Not oLocalAsset Is Nothing Then Exit For
    Next aLib
    If Not oLocalAsset Is Nothing Then
        doc.ActiveAppearance = oLocalAsset
        Dim sb As SurfaceBody
        For Each sb In cd.SurfaceBodies
            sb.Appearance = oLocalAsset
        Next sb
    End If

    Dim vw As View
    Set vw = app.ActiveView
    If Not vw Is Nothing Then
        vw.DisplayStyle = 9
        vw.ShowGroundReflections = True
        vw.ShowGroundShadows = True
        vw.GoHome
        vw.Fit
    End If

    doc.Update
    Exit Sub
EH:
    Debug.Print "ERROR: " & Err.Description
End Sub"""

res = inventor_desktop.auto_run_macro_in_inventor(vba)
print("Auto run result:", res)
