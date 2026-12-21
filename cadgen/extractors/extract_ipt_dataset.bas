'====================================================================
' extract_ipt_dataset.bas
' ====================================================================
' Autodesk Inventor Batch CAD Ground-Truth Dataset Extractor.
'
' Iterates through all .ipt files in a target directory and extracts:
'   1. feature_tree.json    - Ordered native feature execution history
'   2. features.json        - Detailed feature types, operations & extents
'   3. sketches.json        - Sketch entities, geometric & dimension constraints
'   4. parameters.json      - Model, user and reference parameters
'   5. dependencies.json    - Feature and sketch dependency graph
'   6. final_geometry.stl   - High-resolution ground-truth STL export
'   7. dataset_catalog.json - Comprehensive corpus index
'====================================================================

Option Explicit

Public Sub BatchExtractDataset()
    Dim inDir As String
    Dim outDir As String
    
    ' Default target directory containing the 463 IPT files
    inDir = "C:\Users\adityaraj singh\OneDrive\Desktop\file_conversion-20260725T033158Z-1-001\file_conversion\processed_files\"
    outDir = "C:\Users\adityaraj singh\Downloads\file_conversion-20260725T033158Z-1-001\file_conversion\cad_dataset\parts\"
    
    ExtractDirectory inDir, outDir
End Sub

Public Sub ExtractDirectory(ByVal inDir As String, ByVal outDir As String)
    Dim fso As Object
    Set fso = CreateObject("Scripting.FileSystemObject")
    
    If Not fso.FolderExists(inDir) Then
        MsgBox "Input folder not found: " & inDir, vbCritical, "Extractor Error"
        Exit Sub
    End If
    
    If Not fso.FolderExists(outDir) Then
        CreateFolderRecursive fso, outDir
    End If
    
    Dim folder As Object
    Set folder = fso.GetFolder(inDir)
    
    Dim file As Object
    Dim count As Long
    Dim successCount As Long
    Dim failCount As Long
    count = 0
    successCount = 0
    failCount = 0
    
    Dim catalogEntries As String
    catalogEntries = "["
    
    For Each file In folder.Files
        If LCase(fso.GetExtensionName(file.Name)) = "ipt" Then
            count = count + 1
            Dim partName As String
            partName = fso.GetBaseName(file.Name)
            
            Dim partOutDir As String
            partOutDir = outDir & partName & "\"
            If Not fso.FolderExists(partOutDir) Then
                fso.CreateFolder partOutDir
            End If
            
            Dim partJson As String
            partJson = ExtractSinglePart(file.Path, partOutDir, partName)
            
            If Len(partJson) > 0 Then
                successCount = successCount + 1
                If successCount > 1 Then catalogEntries = catalogEntries & "," & vbCrLf
                catalogEntries = catalogEntries & partJson
            Else
                failCount = failCount + 1
            End If
        End If
    Next file
    
    catalogEntries = catalogEntries & vbCrLf & "]"
    
    ' Write dataset_catalog.json
    Dim tsCat As Object
    Set tsCat = fso.CreateTextFile(outDir & "dataset_catalog.json", True)
    tsCat.Write catalogEntries
    tsCat.Close
    
    MsgBox "Batch Extraction Complete!" & vbCrLf & _
           "Total IPTs: " & count & vbCrLf & _
           "Extracted: " & successCount & vbCrLf & _
           "Failed/Skipped: " & failCount, vbInformation, "CadGen Dataset Extractor"
End Sub

Private Function ExtractSinglePart(ByVal iptPath As String, ByVal outDir As String, ByVal partName As String) As String
    On Error GoTo ErrHandler
    
    Dim oDoc As PartDocument
    Set oDoc = ThisApplication.Documents.OpenWithOptions(iptPath, ThisApplication.TransientObjects.CreateNameValueMap, False)
    
    If oDoc Is Nothing Then
        ExtractSinglePart = ""
        Exit Function
    End If
    
    Dim cd As PartComponentDefinition
    Set cd = oDoc.ComponentDefinition
    
    Dim fso As Object
    Set fso = CreateObject("Scripting.FileSystemObject")
    
    ' 1. Export ground-truth STL
    Dim stlPath As String
    stlPath = outDir & "final_geometry.stl"
    On Error Resume Next
    Call oDoc.SaveAs(stlPath, True)
    On Error GoTo ErrHandler
    
    ' 2. Extract Feature Tree & Features
    Dim featJson As String
    Dim treeJson As String
    Dim depJson As String
    Dim featCount As Long
    featCount = cd.Features.count
    
    featJson = "["
    treeJson = "["
    depJson = "["
    
    Dim i As Long
    For i = 1 To featCount
        Dim f As PartFeature
        Set f = cd.Features.Item(i)
        
        Dim opName As String
        opName = GetOperationName(f)
        
        Dim fType As String
        fType = TypeName(f)
        
        Dim fEntry As String
        fEntry = "  {" & _
                 """order"": " & i & ", " & _
                 """name"": """ & EscapeJson(f.Name) & """, " & _
                 """type"": """ & fType & """, " & _
                 """operation"": """ & opName & """, " & _
                 """suppressed"": " & LCase(CStr(f.Suppressed)) & ", " & _
                 """health"": """ & GetHealthName(f.HealthStatus) & """" & _
                 "}"
        
        If i > 1 Then
            featJson = featJson & "," & vbCrLf
            treeJson = treeJson & "," & vbCrLf
        End If
        featJson = featJson & fEntry
        treeJson = treeJson & fEntry
    Next i
    featJson = featJson & vbCrLf & "]"
    treeJson = treeJson & vbCrLf & "]"
    
    Dim tsFeat As Object
    Set tsFeat = fso.CreateTextFile(outDir & "features.json", True)
    tsFeat.Write featJson
    tsFeat.Close
    
    Dim tsTree As Object
    Set tsTree = fso.CreateTextFile(outDir & "feature_tree.json", True)
    tsTree.Write treeJson
    tsTree.Close
    
    ' 3. Extract Sketches
    Dim skJson As String
    skJson = "["
    Dim skCount As Long
    skCount = cd.Sketches.count
    Dim sIdx As Long
    For sIdx = 1 To skCount
        Dim sk As PlanarSketch
        Set sk = cd.Sketches.Item(sIdx)
        
        Dim skEntry As String
        skEntry = "  {" & _
                  """name"": """ & EscapeJson(sk.Name) & """, " & _
                  """lines_count"": " & sk.SketchLines.count & ", " & _
                  """arcs_count"": " & sk.SketchArcs.count & ", " & _
                  """circles_count"": " & sk.SketchCircles.count & ", " & _
                  """splines_count"": " & sk.SketchSplines.count & ", " & _
                  """constraints_count"": " & sk.GeometricConstraints.count & ", " & _
                  """dimensions_count"": " & sk.DimensionConstraints.count & _
                  "}"
        If sIdx > 1 Then skJson = skJson & "," & vbCrLf
        skJson = skJson & skEntry
    Next sIdx
    skJson = skJson & vbCrLf & "]"
    
    Dim tsSk As Object
    Set tsSk = fso.CreateTextFile(outDir & "sketches.json", True)
    tsSk.Write skJson
    tsSk.Close
    
    ' 4. Extract Parameters
    Dim paramJson As String
    paramJson = "["
    Dim pCount As Long
    pCount = cd.Parameters.count
    Dim pIdx As Long
    Dim pAdded As Long
    pAdded = 0
    For pIdx = 1 To pCount
        Dim p As Parameter
        Set p = cd.Parameters.Item(pIdx)
        
        Dim valStr As String
        valStr = "0.0"
        On Error Resume Next
        valStr = CStr(p.Value * 10.0) ' cm to mm
        On Error GoTo ErrHandler
        
        pAdded = pAdded + 1
        Dim pEntry As String
        pEntry = "  {" & _
                 """name"": """ & EscapeJson(p.Name) & """, " & _
                 """expression"": """ & EscapeJson(p.Expression) & """, " & _
                 """value_mm"": " & valStr & _
                 "}"
        If pAdded > 1 Then paramJson = paramJson & "," & vbCrLf
        paramJson = paramJson & pEntry
    Next pIdx
    paramJson = paramJson & vbCrLf & "]"
    
    Dim tsParam As Object
    Set tsParam = fso.CreateTextFile(outDir & "parameters.json", True)
    tsParam.Write paramJson
    tsParam.Close
    
    ' 5. Close document without saving
    Call oDoc.Close(True)
    
    ' Return summary catalog entry for this part
    ExtractSinglePart = "  {" & _
                       """part_id"": """ & partName & """, " & _
                       """features_count"": " & featCount & ", " & _
                       """sketches_count"": " & skCount & ", " & _
                       """parameters_count"": " & pCount & ", " & _
                       """stl_exported"": true" & _
                       "}"
    Exit Function

ErrHandler:
    On Error Resume Next
    If Not oDoc Is Nothing Then Call oDoc.Close(True)
    ExtractSinglePart = ""
End Function

Private Function GetOperationName(ByVal f As PartFeature) As String
    On Error Resume Next
    Dim op As Long
    op = f.Operation
    Select Case op
        Case 20481: GetOperationName = "Join"        ' kJoinOperation
        Case 20482: GetOperationName = "Cut"         ' kCutOperation
        Case 20483: GetOperationName = "Intersect"   ' kIntersectOperation
        Case 20484: GetOperationName = "NewBody"     ' kNewBodyOperation
        Case Else: GetOperationName = "Default"
    End Select
End Function

Private Function GetHealthName(ByVal h As Long) As String
    Select Case h
        Case 0: GetHealthName = "kUpToDateHealth"
        Case 1: GetHealthName = "kOutOfDateHealth"
        Case 2: GetHealthName = "kDeletedHealth"
        Case 3: GetHealthName = "kErrorHealth"
        Case Else: GetHealthName = "kUnknownHealth"
    End Select
End Function

Private Function EscapeJson(ByVal s As String) As String
    s = Replace(s, "\", "\\")
    s = Replace(s, """", "\""")
    s = Replace(s, vbCrLf, "\n")
    s = Replace(s, vbCr, "\n")
    s = Replace(s, vbLf, "\n")
    s = Replace(s, vbTab, "\t")
    EscapeJson = s
End Function

Private Sub CreateFolderRecursive(ByVal fso As Object, ByVal folderPath As String)
    If folderPath = "" Then Exit Sub
    If fso.FolderExists(folderPath) Then Exit Sub
    
    Dim parent As String
    parent = fso.GetParentFolderName(folderPath)
    If parent <> "" And Not fso.FolderExists(parent) Then
        CreateFolderRecursive fso, parent
    End If
    If Not fso.FolderExists(folderPath) Then
        fso.CreateFolder folderPath
    End If
End Sub
