from cadgen.core import inventor_desktop

vba = """Public Sub Main()
    On Error GoTo EH
    Dim oDoc As PartDocument
    Set oDoc = ThisApplication.Documents.Add(kPartDocumentObject, , True)
    Dim cd As PartComponentDefinition
    Set cd = oDoc.ComponentDefinition
    Dim tg As TransientGeometry
    Set tg = ThisApplication.TransientGeometry
    
    ' Sketch on XY plane (Item 3)
    Dim sk As PlanarSketch
    Set sk = cd.Sketches.Add(cd.WorkPlanes.Item(3))
    
    Call sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(3.0, -0.6), tg.CreatePoint2d(4.0, -0.6))
    Call sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(4.0, -0.6), tg.CreatePoint2d(4.0, 0.6))
    Call sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(4.0, 0.6), tg.CreatePoint2d(3.0, 0.6))
    Call sk.SketchLines.AddByTwoPoints(tg.CreatePoint2d(3.0, 0.6), tg.CreatePoint2d(3.0, -0.6))
    
    Dim prof As Profile
    Set prof = sk.Profiles.AddForSolid()
    
    ' Revolve about Y axis (WorkAxes Item 2)
    Dim revFeat As RevolveFeature
    Set revFeat = cd.Features.RevolveFeatures.AddFull(prof, cd.WorkAxes.Item(2), kNewBodyOperation)
    revFeat.Name = "Base_Revolve"
    
    oDoc.Update
    ThisApplication.ActiveView.GoHome
    
    Dim fso As Object, f As Object
    Set fso = CreateObject("Scripting.FileSystemObject")
    Set f = fso.CreateTextFile("c:\\Users\\adityaraj singh\\Downloads\\file_conversion-20260725T033158Z-1-001\\file_conversion\\test_revolve_result.txt", True)
    f.WriteLine "SUCCESS"
    f.WriteLine "Doc: " & oDoc.DisplayName
    f.WriteLine "Features: " & cd.Features.Count
    f.WriteLine "Feature 1: " & cd.Features(1).Name
    f.WriteLine "Bodies: " & cd.SurfaceBodies.Count
    f.WriteLine "Volume: " & cd.SurfaceBodies(1).Volume(0.001)
    f.Close
    Exit Sub
EH:
    Dim fso2 As Object, f2 As Object
    Set fso2 = CreateObject("Scripting.FileSystemObject")
    Set f2 = fso2.CreateTextFile("c:\\Users\\adityaraj singh\\Downloads\\file_conversion-20260725T033158Z-1-001\\file_conversion\\test_revolve_result.txt", True)
    f2.WriteLine "ERROR: " & Err.Description
    f2.Close
End Sub"""

res = inventor_desktop.auto_run_macro_in_inventor(vba)
print("Auto run result:", res)
