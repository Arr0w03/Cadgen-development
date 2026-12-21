import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from cadgen.core import inventor_desktop

vba_test = """Public Sub Main()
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
    sk.Name = "Smooth_Bracket_Sketch"

    ' Bottom inner line (in cm)
    Dim l_bot_in As SketchLine
    Set l_bot_in = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(-0.90, -2.71), tg.CreatePoint2d(0.90, -2.71))
    
    ' Right inner vertical short line
    Dim l_rv_in As SketchLine
    Set l_rv_in = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(0.90, -2.71), tg.CreatePoint2d(0.90, -2.565))

    ' Right inner spline points
    Dim p_r_in As ObjectCollection
    Set p_r_in = app.TransientObjects.CreateObjectCollection
    Call p_r_in.Add(tg.CreatePoint2d(0.90, -2.565))
    Call p_r_in.Add(tg.CreatePoint2d(0.868, -2.232))
    Call p_r_in.Add(tg.CreatePoint2d(0.798, -1.927))
    Call p_r_in.Add(tg.CreatePoint2d(0.790, -1.781))
    Call p_r_in.Add(tg.CreatePoint2d(0.804, -1.636))
    Call p_r_in.Add(tg.CreatePoint2d(0.840, -1.443))
    Call p_r_in.Add(tg.CreatePoint2d(0.924, -1.060))
    Dim spl_r_in As SketchSpline
    Set spl_r_in = sk.SketchSplines.Add(p_r_in)

    ' Right top rim line
    Dim l_r_top As SketchLine
    Set l_r_top = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(0.924, -1.060), tg.CreatePoint2d(1.000, -1.060))

    ' Right outer spline points (going down)
    Dim p_r_out As ObjectCollection
    Set p_r_out = app.TransientObjects.CreateObjectCollection
    Call p_r_out.Add(tg.CreatePoint2d(1.000, -1.060))
    Call p_r_out.Add(tg.CreatePoint2d(1.000, -1.171))
    Call p_r_out.Add(tg.CreatePoint2d(0.903, -1.653))
    Call p_r_out.Add(tg.CreatePoint2d(0.890, -1.783))
    Call p_r_out.Add(tg.CreatePoint2d(0.898, -1.914))
    Call p_r_out.Add(tg.CreatePoint2d(0.966, -2.213))
    Call p_r_out.Add(tg.CreatePoint2d(1.000, -2.565))
    Dim spl_r_out As SketchSpline
    Set spl_r_out = sk.SketchSplines.Add(p_r_out)

    ' Right outer vertical short line
    Dim l_rv_out As SketchLine
    Set l_rv_out = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(1.000, -2.565), tg.CreatePoint2d(1.000, -2.810))

    ' Bottom outer line
    Dim l_bot_out As SketchLine
    Set l_bot_out = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(1.000, -2.810), tg.CreatePoint2d(-1.000, -2.810))

    ' Left outer vertical short line
    Dim l_lv_out As SketchLine
    Set l_lv_out = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(-1.000, -2.810), tg.CreatePoint2d(-1.000, -2.565))

    ' Left outer spline points (going up)
    Dim p_l_out As ObjectCollection
    Set p_l_out = app.TransientObjects.CreateObjectCollection
    Call p_l_out.Add(tg.CreatePoint2d(-1.000, -2.565))
    Call p_l_out.Add(tg.CreatePoint2d(-0.966, -2.213))
    Call p_l_out.Add(tg.CreatePoint2d(-0.898, -1.914))
    Call p_l_out.Add(tg.CreatePoint2d(-0.890, -1.783))
    Call p_l_out.Add(tg.CreatePoint2d(-0.903, -1.653))
    Call p_l_out.Add(tg.CreatePoint2d(-1.000, -1.171))
    Call p_l_out.Add(tg.CreatePoint2d(-1.000, -1.060))
    Dim spl_l_out As SketchSpline
    Set spl_l_out = sk.SketchSplines.Add(p_l_out)

    ' Left top rim line
    Dim l_l_top As SketchLine
    Set l_l_top = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(-1.000, -1.060), tg.CreatePoint2d(-0.924, -1.060))

    ' Left inner spline points (going down)
    Dim p_l_in As ObjectCollection
    Set p_l_in = app.TransientObjects.CreateObjectCollection
    Call p_l_in.Add(tg.CreatePoint2d(-0.924, -1.060))
    Call p_l_in.Add(tg.CreatePoint2d(-0.840, -1.443))
    Call p_l_in.Add(tg.CreatePoint2d(-0.804, -1.636))
    Call p_l_in.Add(tg.CreatePoint2d(-0.790, -1.781))
    Call p_l_in.Add(tg.CreatePoint2d(-0.798, -1.927))
    Call p_l_in.Add(tg.CreatePoint2d(-0.868, -2.232))
    Call p_l_in.Add(tg.CreatePoint2d(-0.900, -2.565))
    Dim spl_l_in As SketchSpline
    Set spl_l_in = sk.SketchSplines.Add(p_l_in)

    ' Left inner vertical short line (closing back to l_bot_in)
    Dim l_lv_in As SketchLine
    Set l_lv_in = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(-0.900, -2.565), tg.CreatePoint2d(-0.900, -2.710))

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

res = inventor_desktop.auto_run_macro_in_inventor(vba_test)
print('Auto run result:', res)
