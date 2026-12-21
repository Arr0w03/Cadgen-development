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

    Dim sk As PlanarSketch
    Set sk = cd.Sketches.Add(cd.WorkPlanes.Item(3))

    ' Test drawing a closed loop with SketchLines and SketchArcs using AddByThreePoints
    ' Line 1: (0, 0) to (5, 0)
    Dim l1 As SketchLine
    Set l1 = sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(0, 0), tg.CreatePoint2d(5, 0))

    ' Arc: from (5, 0) to (5, 5) with mid point (6, 2.5)
    Dim arc1 As SketchArc
    Set arc1 = sk.SketchArcs.AddByThreePoints(l1.EndSketchPoint, tg.CreatePoint2d(6, 2.5), tg.CreatePoint2d(5, 5))

    ' Line 2: from (5, 5) to (0, 5)
    Dim l2 As SketchLine
    Set l2 = sk.SketchLines.AddByTwoPoints(arc1.EndSketchPoint, tg.CreatePoint2d(0, 5))

    ' Line 3: from (0, 5) back to l1.StartSketchPoint
    Dim l3 As SketchLine
    Set l3 = sk.SketchLines.AddByTwoPoints(l2.EndSketchPoint, l1.StartSketchPoint)

    sk.Solve
    Debug.Print "Profiles count: " & sk.Profiles.Count
    Dim prof As Profile
    Set prof = sk.Profiles.AddForSolid()
    Debug.Print "Profile created! Paths: " & prof.Count

    Dim df As ExtrudeDefinition
    Set df = cd.Features.ExtrudeFeatures.CreateExtrudeDefinition(prof, kNewBodyOperation)
    Call df.SetDistanceExtent(2.0, kPositiveExtentDirection)
    Dim ft As ExtrudeFeature
    Set ft = cd.Features.ExtrudeFeatures.Add(df)
    Debug.Print "Extrude SUCCESS: " & ft.Name

    doc.Update
    Exit Sub
EH:
    Debug.Print "ERROR: " & Err.Description
End Sub"""

res = inventor_desktop.auto_run_macro_in_inventor(vba_test)
print('Auto run result:', res)
