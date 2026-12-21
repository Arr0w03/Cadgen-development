# CadGen: product direction, architecture, and requirements

Updated: 2026-10-01

## 1. Purpose

CadGen aims to reduce the manual work required to turn an STL mesh into an editable mechanical part in Autodesk Inventor.

An STL describes a surface using triangles. It does not preserve the original sketches, dimensions, constraints, or modeling history. CadGen attempts to infer useful features and dimensions, represent them in a feature tree, and generate instructions that build a new Inventor part.

Typical use: an engineer receives a bracket mesh and needs to change its thickness, hole diameter, or mounting pattern without rebuilding the entire part manually.

**Product promise:** reconstruct a useful, editable model within a specified tolerance, with explicit evidence and uncertainty. Do not promise recovery of the original design history or perfect accuracy from arbitrary STL files.

## 2. Current implementation

```mermaid
flowchart LR
    A[STL upload] --> B[Clean and orient mesh]
    B --> C[Generate reconstruction candidates]
    C --> D[Rank and refine]
    D --> E[Structured feature tree]
    E --> F[Generate Inventor VBA]
    F --> G[Build in Inventor]
```

| Component | Current responsibility |
| --- | --- |
| `cadgen/server.py` | HTTP API, uploads, jobs, parts, and Inventor integration endpoints |
| `cadgen/pipeline.py` | Orchestrates reconstruction stages and persistence |
| `cadgen/core/recognize.py` | Mesh preparation and feature recognition |
| `cadgen/core/agentic_reconstructor.py` | Candidate generation, ranking, refinement, optional LLM/RL-related paths |
| `cadgen/core/ir.py` | Structured representation of features and groups |
| `cadgen/core/evaluate.py` | Internal geometric scoring against source geometry |
| `cadgen/core/emit_vba.py` | Generates Inventor VBA from the feature tree |
| `cadgen/core/inventor_desktop.py` | Windows desktop integration; includes automation fallback |
| `cadgen/web/workspace.*` | Import queue, mesh viewer, feature editing, quality, and export UI |

Strategies include extrusions and cuts, revolved profiles, lofts, and stacked profiles. Additional refinement and planning paths may execute depending on configuration and data availability.

### Current limitations

- The normal reconstruction score evaluates an internal representation. It is not proof that Inventor built an equivalent valid solid.
- The workspace renders the source STL. It must label that view accordingly; it is not an actual reconstructed-solid preview.
- High volume overlap can hide a missing small hole or incorrect local dimensions.
- STL units must be established explicitly. Current UI/backend conventions use millimeters; this is not automatic unit detection.
- Original sketches and modeling history cannot generally be uniquely recovered from a final mesh.
- Source triangulation or scan noise limits recoverable detail.
- Browser-local import history is not a shared project system or durable revision store.
- Database persistence has best-effort paths. A production service needs explicit persistence guarantees.
- A Windows machine with Inventor is required for native Inventor construction. Browser-generated VBA alone is not an IPT file.

## 3. Choose the output before choosing the algorithm

| Required outcome | Appropriate path | Main tradeoff |
| --- | --- | --- |
| Display, inspect, or measure STL | Keep the mesh | No editable CAD history |
| Obtain usable solid geometry | Surface fitting and valid boundary representation (B-rep) construction | Does not recreate sketches or feature history |
| Editable Inventor part | Feature recognition, constrained fitting, native API construction | Harder; ambiguous feature sequences need review |
| Organic/freeform geometry | Surface fitting with explicit deviation control | Often unsuitable for simple mechanical feature histories |
| Original CAD is available | Import native CAD or STEP | Prefer preserving existing geometry to reconstructing from triangles |

STEP and native parametric output are separate deliverables. A STEP solid usually does not preserve the original modeling history.

## 4. Recommended architecture

```mermaid
flowchart TD
    A[Mesh + confirmed units + target tolerances] --> B[Validated source and immutable metadata]
    B --> C[Surface segmentation and analytic fitting]
    C --> D[Constrained feature candidates]
    D --> E[Rank with geometric and complexity criteria]
    E --> F[Review ambiguous features]
    F --> G[Versioned feature IR]
    G --> H[Inventor add-in / Windows worker]
    H --> I[Actual native solid]
    I --> J[Independent dimensional and surface validation]
    J --> K[Validated revision + artifacts + report]
```

### Geometry first

Fit planes, cylinders, cones, circles, and profiles from mesh evidence. Solve shared axes, concentricity, parallelism, perpendicularity, symmetry, and repeated spacing together. Avoid independently fitting parameters that should be constrained to each other.

Use AI to propose ambiguous structures or explain failures. Numerical fitting, CAD construction, and validation remain authoritative. Do not silently invent details unsupported by the input.

### Native Inventor integration

Consolidate production construction into a C# Inventor add-in or a managed Windows worker using the supported Inventor API. Receive a versioned feature IR and return structured per-feature construction results, final geometry, and saved artifacts. Keep VBA as a portable export path.

Changing from VBA to C# improves integration opportunities and diagnostics; it does not itself improve geometric accuracy. Evaluate licensing, supported Inventor versions, worker isolation, and unattended execution constraints before deploying.

### Optional independent geometry backend

A CAD kernel such as Open CASCADE can support B-rep construction and STEP workflows. It does not automatically solve mesh segmentation, design intent, or native Inventor history. Add it only if neutral solid output or independent geometric validation is a product requirement.

### Validation of the real output

Keep these statuses distinct:

1. Source mesh inspected.
2. Internal reconstruction evaluated.
3. Native CAD build completed or failed.
4. Native solid independently checked against dimensional requirements.

Record surface deviation, local dimensions, hole positions and diameters, wall thickness, missing/extra features, topology validity, build failures, and volume overlap. Use N/A for unavailable measurements. Display measurement units and evaluation provenance.

## 5. Scope and requirements

Initial target: mechanical plates, brackets, flanges, and turned components. Establish support boundaries using measured benchmark performance. Complex organic shapes, exact original-history recovery, arbitrary assemblies, and inferred threads without evidence are outside the initial promise.

### P0 — correctness and trust

| ID | Requirement | Acceptance criteria |
| --- | --- | --- |
| R01 | Explicit input units | User confirms mm/inches before a run; scaling occurs once; source units and normalized units are stored and shown. |
| R02 | Dimensional tolerance | Store absolute tolerance in mm and critical feature tolerances; validation evaluates those values, not just a fixed IoU threshold. |
| R03 | Source validation | Reject empty/invalid geometry with actionable messages; report open boundaries, non-manifold regions, and repairs performed. Preserve the source. |
| R04 | Versioned feature IR | Schema identifies units, reference frame, features, constraints, dependencies, and algorithm version. Invalid IR is rejected before construction. |
| R05 | Honest result states | Source preview, estimated fit, native build, and verified native geometry have distinct labels. No missing measurement becomes a default pass. |
| R06 | Native build report | Return per-feature status, failures, final solid validity, and artifact reference from the actual Inventor build. |
| R07 | Safe edits and export | Editing marks the revision dirty; export of stale generated code is blocked until regeneration/validation succeeds. Failed regeneration preserves the previous valid revision. |
| R08 | Independent accuracy evaluation | Compute dimensional and surface errors on actual output. Show method, sampling resolution, and limits. |
| R09 | Benchmark suite | Use unseen parts with reference geometry and dimensions. Report build success, local error, runtime, correction time, and failure categories. |

### P1 — workspace productivity

| ID | Requirement | Acceptance criteria |
| --- | --- | --- |
| R10 | Persistent projects | Create and reopen named projects; parts are linked to projects; saving failures are visible. |
| R11 | Immutable revisions | Each reconstruction/accepted edit stores source hash, settings, engine version, feature IR, and artifacts. Restore creates a traceable revision. |
| R12 | Job management | Progress, cancellation, retry, and failure reasons survive browser reload. Cancellation has a server-confirmed state. |
| R13 | Viewer tools | Fit view, named views, grid visibility, wireframe, and focus mode work on real source geometry. |
| R14 | Actual geometry comparison | Overlay/split view uses source and built reconstruction in the same coordinate frame. Deviation colors include a scale in mm. |
| R15 | Measurement tools | Distance, angle, diameter, and sections have defined picking semantics and distinguish fitted measurements from triangle-level measurements. |
| R16 | Flexible layouts | Inspector width and panel visibility are adjustable, keyboard accessible, and remembered locally. Responsive layouts have no page-level horizontal overflow. |
| R17 | Command navigation | Searchable command palette, discoverable shortcuts, disabled actions when unavailable, Escape dismissal, and focus restoration. |
| R18 | Export center | Offer only existing artifacts; include version and validation provenance. Never label a VBA download as a native IPT. |
| R19 | Review and undo | Feature decisions and parameter edits can be undone/redone. Review status is stored separately from automated confidence. |

### P2 — collaboration and operations

- Shared projects with enforced owner/editor/reviewer permissions.
- Comments attached to stable feature/revision identifiers.
- Review requests, approval history, and audit trails.
- Authentication, organization boundaries, quotas, and retention policies.
- Worker health, structured logs, job tracing, recovery, and resource budgets.
- Upload limits, malformed-mesh protection, safe filenames, and artifact isolation.
- SSO and organization administration when customer requirements justify them.

These are future requirements, not claims about current enterprise readiness.

## 6. Efficiency improvements

1. Profile stage timings on a representative benchmark before changing algorithms.
2. Prepare/orient the mesh once; share immutable geometry, sections, and spatial indices across candidates.
3. Use inexpensive coarse scoring to eliminate poor candidates, then detailed scoring for finalists.
4. Use constrained numerical optimization for continuous parameters in a fixed feature structure.
5. Reserve more expensive candidate search or AI planning for ambiguous cases.
6. Benchmark the RL-related path against a deterministic baseline on unseen parts; retain it only when gains justify cost.
7. Stop when explicit dimensional requirements are satisfied, with a defined runtime budget.
8. Cache by source hash, units, tolerances, settings, and engine version; never reuse a result across incompatible settings.
9. Use isolated workers and bounded concurrency. Persist job state independently of process memory.

## 7. Ordered implementation roadmap

### Milestone 1: trustworthy input and result contract

Implement R01–R05 and a baseline benchmark. Preserve source metadata, establish units/reference frames, and distinguish estimated reconstruction quality from native build validation.

Exit: every displayed score has a method and provenance; invalid input fails clearly; repeated runs are reproducible under fixed settings.

### Milestone 2: reliable native construction

Version the IR, implement the supported Inventor bridge, collect build diagnostics, and validate actual output. Prioritize supported mechanical families.

Exit: benchmark reports quantify native build success and dimensional errors; unsupported features fail explicitly.

### Milestone 3: persistent engineering workflow

Add projects, revisions, undo/redo, resilient jobs, and export bundles. Add actual source/result comparison when native output is available.

Exit: users can reopen a project and identify the exact source, settings, revision, and validation behind every artifact.

### Milestone 4: measured optimization and teams

Profile and optimize the engine, compare alternatives, then introduce sharing, reviews, and organization controls.

Exit: measured improvements against the baseline and verified isolation between organizations.

No numeric performance or accuracy guarantee is adopted until benchmark data establishes a realistic baseline and target.

## 8. Workspace changes delivered alongside this document

This UI iteration adds:

- A clearer source-mesh label and explicit estimated-fit/native-build distinction.
- A compact part summary with actual available measurements.
- Named camera views, grid visibility, and focus mode.
- An adjustable inspector width with persisted local layout settings.
- A searchable command palette with keyboard access.
- Downloadable JSON review reports, labeled as internal estimates rather than native certification.

Existing functionality includes import queue, sample STL, source viewer, feature editor, quality/code tabs, VBA download, and Inventor instructions. This UI work does not implement unit conversion, a new reconstruction engine, actual reconstructed geometry overlays, shared projects, or verified dimensional accuracy.

## 9. Verification and release criteria

- Check a real sample import through processing, feature results, and export.
- Check disabled/empty/error states and dirty-state export behavior.
- Check keyboard tabs, command palette, dialog focus, and Escape handling.
- Check named views, grid toggle, focus mode, resizing, and layout restoration.
- Inspect desktop and narrow mobile layouts, including long part names.
- Check JavaScript syntax, server routes, and the relevant existing tests.
- Do not claim native Inventor execution was tested without a successful run on a supported Windows host.

## 10. References

- [Autodesk: Creating an Inventor Add-In](https://help.autodesk.com/cloudhelp/2026/ENU/Inventor-API/files/CreatingAnAddIn_Overview.htm)
- [Autodesk: TransientBRep API](https://help.autodesk.com/cloudhelp/2024/ENU/Inventor-API/files/TransientBRep.htm)
- [Geomagic Design X](https://nexus.hexagon.com/home/product/geomagic-design-x/) — commercial workflow benchmark; compare with representative parts rather than marketing claims.

Architecture recommendations above are engineering proposals based on the current repository, not benchmarked superiority claims.
