# CadGen: how it works today and the building plan

Updated: 2026-10-01

This document records how CadGen currently turns an STL into an Inventor part, what is weak about
that today, and the phased plan for making it a product engineers can trust. It complements
[product-architecture-and-roadmap.md](product-architecture-and-roadmap.md), which holds the
requirement IDs (R01 to R19) referenced below.

## 1. The promise we are building towards

> Upload an STL of a bracket. A few minutes later, get an Inventor part with the right features and
> dimensions that you can edit, and see clearly anything CadGen was not sure about.

Every phase below is judged against that sentence.

## 2. How it works today

```mermaid
flowchart LR
    A[STL] --> B[Analyse geometry]
    B --> C[Candidate feature trees]
    C --> D[Score and pick best]
    D --> E[Optional AI helpers]
    E --> F[Feature tree JSON]
    F --> G[VBA macro]
    G --> H[Inventor builds the part]
```

| Step | What happens | Technique | Main code |
| --- | --- | --- | --- |
| Analyse geometry | Find the dominant axis, slice the mesh into 2D cross-sections, recognise outlines, circles, slots, pockets, counterbores, and repeated patterns | Classical geometry (`trimesh`, `shapely`) | `core/recognize.py` |
| Candidate trees | Build several explanations of the part: extrude and cut stack, revolve, loft, profile stack | Rule-based hypotheses | `core/agentic_reconstructor.py` |
| Score and pick | Sample points and measure volume overlap (IoU) between each candidate and the mesh; keep the best | Point sampling against CadGen's own model | `core/evaluate.py` |
| LLM plan assist | Only when the best score is below 0.88 and an API key is set. The model proposes how to decompose the part, never dimensions; deterministic code fits the proposal and keeps it only if the score improves | Gemini, Groq, or OpenRouter | `llm.py`, `core/plan.py` |
| "RL agent" | An LLM, or a fallback heuristic search, proposes tree edits and keeps those that improve a reward. Not trained reinforcement learning | Scored edit loop | `core/rl_agent.py` |
| VBA macro | Each feature maps to a fixed block of Inventor API calls, with rules learned from failed builds | Deterministic templates | `core/emit_vba.py` |
| Inventor part | The server never writes an `.ipt`. The user runs the macro in Inventor, or the app drives Inventor on a connected Windows machine | Inventor COM automation | `core/inventor_live.py`, `core/inventor_desktop.py` |

**AI does not write the Inventor code or the part file.** It is an optional suggestion step whose
output is always fitted and scored by deterministic code.

## 3. What is weak today

| # | Weakness | Why it matters |
| --- | --- | --- |
| W1 | The score checks CadGen's internal model, not the part Inventor builds | A wrong or missing small hole barely moves a volume-overlap score. Users can see "99.9%" on a part with a wrong dimension |
| W2 | No dimensional check | Engineers care whether a hole is 12.0 mm, not about overall overlap |
| W3 | Slicing along one dominant axis | Works for plates, brackets, flanges, turned parts. Struggles with off-axis features, fillets, draft, and freeform shapes |
| W4 | Parameters are fitted independently | Coaxial holes, symmetry, and equal spacing are not solved together, so small inconsistencies appear that a designer would never make |
| W5 | The RL loop needs the part's ground truth | It only runs when `cad_dataset/parts/<id>` exists, so it never runs for a real customer upload, and it steers dataset parts towards the known answer. Any accuracy measured with it on is inflated |
| W6 | No accuracy numbers | Nobody can say how often the output is right, or on which kinds of parts |
| W7 | Units are assumed to be millimetres | An STL exported in inches comes out 25.4 times too small, silently |
| W8 | The API is open | Sign-in is enforced only in the browser. Anyone can call the Render API directly |
| W9 | No STL meshes in the repository | `cad_dataset/parts` holds 470 parts of ground truth (feature trees, parameters, sketches) but `*.stl` is git-ignored, so the matching meshes are not available to benchmark against |

## 4. Building phases

### Phase 1: Measure it and close the obvious holes

Goal: know how accurate CadGen really is, and stop the silent failures.

| Task | Fixes | Done when |
| --- | --- | --- |
| Collect the STL meshes for `cad_dataset/parts` and store them outside git (object storage or a release asset) with a manifest of hashes | W9 | A script can fetch every mesh by part ID and verify its hash |
| Split the dataset into a tuning set and a held-out set that no heuristic is tuned on | W5, W6 | Split is recorded in the repo and never changed casually |
| Accuracy benchmark (R09): run each held-out STL through the pipeline with the ground-truth RL loop **off**, and compare against the Inventor ground truth | W2, W5, W6 | One command produces a report with feature-type match (precision and recall per feature kind), key dimension error in mm, runtime, and failure category, broken down by part family |
| Compare with and without the LLM assist and the RL loop | W5 | The report shows whether each layer improves held-out accuracy, and at what cost |
| Units confirmation on import (R01) | W7 | The user picks mm or inches before a run; source and normalised units are stored and shown |
| Server-side session check | W8 | Every `/api` request without a valid Clerk session is rejected; `CLERK_SECRET_KEY` lives only in the server environment |

Exit: a baseline accuracy report on held-out parts exists, and nothing in the UI claims more than it
shows.

### Phase 2: Make the output trustworthy

Goal: what the user sees is the real part, measured.

| Task | Fixes | Done when |
| --- | --- | --- |
| Build the solid on the server with a CAD kernel (CadQuery / Open CASCADE) from the same feature tree | W1 | Every reconstruction produces a real B-rep solid, or a clear per-feature build failure |
| Score the built solid, not the internal model (R08) | W1 | Quality numbers come from the solid, with method and sampling stated |
| Dimensional report | W2 | For each hole, thickness, and pattern spacing: measured from mesh, built value, difference, and pass or fail against a tolerance (R02) |
| Overlay the built solid on the STL in the viewer, coloured by deviation in mm (R14) | W1 | Users can see where the part differs, with a scale |
| Constrained fitting: solve shared axes, concentricity, symmetry, and equal spacing together | W4 | Benchmark dimension error drops on the held-out set |
| Review queue: list only low-confidence features, each with accept, edit, or reject (R19) | | Users can clear every flagged feature without reading the whole tree |
| STEP export from the built solid | | Users without Inventor get a usable solid; the export says it carries no feature history |

Exit: on the supported part families, the benchmark shows dimension errors within a stated
tolerance for a stated share of parts, and the UI shows the same evidence for each user part.

### Phase 3: Fit how engineers work

| Task | Done when |
| --- | --- |
| Projects and revisions per user (R10, R11) | Parts, settings, and results survive reloads and devices, keyed to the Clerk user ID |
| Durable jobs (R12) | Progress, cancellation, and failures survive a server restart |
| Supported-scope gate | Parts outside plates, brackets, flanges, and turned parts are flagged as unsupported up front instead of producing a confident wrong answer |
| Native build path | Decide between the existing VBA plus COM path and a C# Inventor add-in, based on build failure data from Phase 2 |
| More CAD targets | Fusion or SolidWorks only if user demand justifies it |

### Phase 4: Improve the engine with data

Only after Phases 1 and 2 provide reliable measurements:

- Fix the most frequent failure categories from the benchmark first.
- Try primitive segmentation (planes, cylinders, cones) as an alternative to axis slicing for parts
  where slicing fails.
- Evaluate a learned approach (for example, point cloud to CAD code models) against the same
  held-out benchmark. Keep it only if it beats the deterministic baseline.

## 5. Principles

- Never show a confident score that the built part cannot back up.
- Deterministic code owns every dimension. AI may suggest structure; measurement decides.
- Every change to the engine is judged on the held-out benchmark, not on hand-picked examples.
- Narrow and correct beats broad and unreliable.

## 6. Open decisions

| Decision | Options | Needed by |
| --- | --- | --- |
| Where the STL meshes live | Object storage, Git LFS, or a release asset | Start of Phase 1 |
| Who runs the backend | Keep Arr0w03's Render service, or a separate service for this fork | Server-side session check |
| Tolerance targets | Per feature kind (holes, thicknesses, spacing) | Phase 2 dimensional report |
| Keep or remove the LLM and RL layers | Based on Phase 1 comparison | End of Phase 1 |
