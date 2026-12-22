# CADGEN

**STL Mesh to Parametric Feature Tree & Autodesk Inventor VBA Generator — with Measured Geometric Accuracy**

[![Live Demo](https://img.shields.io/badge/Live%20Demo-Vercel-000000?logo=vercel)](https://cadgen-six.vercel.app)
[![GitHub Repo](https://img.shields.io/badge/GitHub-Arr0w03%2FCadgen--development-181717?logo=github)](https://github.com/Arr0w03/Cadgen-development)
[![Python](https://img.shields.io/badge/Python-3.11-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Flask](https://img.shields.io/badge/Backend-Flask-000000?logo=flask)](https://flask.palletsprojects.com/)

CADGEN reverse-engineers 3D STL meshes into structured parametric CAD feature trees (Intermediate Representation) and emits ready-to-run **Autodesk Inventor VBA macros**, validating every reconstruction against exact planar cross-sections (IoU).

- **Live Frontend:** https://cadgen-six.vercel.app
- **Repository:** https://github.com/Arr0w03/Cadgen-development

---

## Architecture & Pipeline

```text
STL Mesh ──▶ Canonical Frame ──▶ Feature Recognizers ──▶ IR Feature Tree ──▶ emit_vba.py ──▶ .vba Macro
                                         │
                                         └──▶ evaluate.py ──▶ Planar Section IoU Score
```

- **IR-First Design:** Recognizers and emitters are decoupled through [cadgen/core/ir.py](cadgen/core/ir.py). Inventor-specific API constraints are handled centrally in [cadgen/core/emit_vba.py](cadgen/core/emit_vba.py).
- **Multi-Strategy Reconstruction:** Evaluates parametric strategies (e.g., plate, stack, revolved, lofted, and composite engines) and selects the highest-scoring reconstruction.
- **Exact Planar Section Evaluation:** Uses exact planar sections in [cadgen/core/evaluate.py](cadgen/core/evaluate.py) for reliable IoU scoring rather than noisy ray-parity `mesh.contains` checks.
- **Interactive Browser STL Segmentation & Chat-to-Edit:** [cadgen/web/cad-engine.js](cadgen/web/cad-engine.js) and [cadgen/web/cad-editor.js](cadgen/web/cad-editor.js) segment any uploaded STL into selectable features/layers (inner bore/layer, outer wall/flange, holes, bosses, faces, steps) using `three-mesh-bvh`, highlight hovered overview items directly in the 3D drawing with X-ray boundary overlays, and edit geometry live via chat using welded-vertex parametric deformation, `manifold-3d` WASM, and `three-bvh-csg`.
- **Corpus Retrieval & Optional LLM Assist:** [cadgen/retrieve.py](cadgen/retrieve.py) and [cadgen/assist.py](cadgen/assist.py) retrieve high-scoring exemplars (`IoU >= 0.95`) and optionally propose reconstruction plans via [cadgen/llm.py](cadgen/llm.py) (Gemini / Groq / OpenRouter) while keeping all measurements strictly deterministic.

---

## Repository Structure

| Path | Description |
| :--- | :--- |
| [cadgen/server.py](cadgen/server.py) | Flask API server and static web host (`:8000`) |
| [cadgen/chat.py](cadgen/chat.py) | Natural-language CAD edit interpreter for `/api/chat` |
| [cadgen/cli.py](cadgen/cli.py) | Single-part and batch STL processing CLI |
| [cadgen/pipeline.py](cadgen/pipeline.py) | End-to-end reconstruction orchestration |
| [cadgen/jobs.py](cadgen/jobs.py) | Threaded background job queue with Postgres persistence |
| [cadgen/db.py](cadgen/db.py) | Optional Neon Postgres integration (`CADGEN_DATABASE_URL`) |
| [cadgen/assist.py](cadgen/assist.py) | Corpus-assisted reconstruction and exemplar matching |
| [cadgen/retrieve.py](cadgen/retrieve.py) | Nearest-neighbor retrieval over `cadgen/corpus_priors.json` |
| [cadgen/core/](cadgen/core/) | Geometry engines (`ir.py`, `recognize.py`, `evaluate.py`, `emit_vba.py`, `revolve.py`, `prismatic.py`, `loft_engine.py`, `refine.py`, `quality_gate.py`, etc.) |
| [cadgen/extractors/](cadgen/extractors/) | Inventor `.ipt` feature extractors (`ipt_batch_extractor.py`, `extract_ipt_dataset.bas`) |
| [cadgen/tools/](cadgen/tools/) | Dataset ingestion and synthetic CAD generation tools |
| [cadgen/web/](cadgen/web/) | Interactive Three.js 3D CAD workspace (`workspace.html`, `workspace.js`, `cad-engine.js`, `cad-editor.js`, `vercel.json`) |
| [cad_dataset/](cad_dataset/) | Structured CAD part metadata, feature trees, sketches, and signatures |
| [tests/](tests/) | Pytest suite covering IR, VBA emission, feature graphs, patterns, constraints, and server endpoints |
| [doc/product-architecture-and-roadmap.md](doc/product-architecture-and-roadmap.md) | Product architecture and roadmap notes |
| [Dockerfile](Dockerfile) | Python 3.11-slim + Gunicorn container configuration |
| [requirements.txt](requirements.txt) | Python dependencies (`Flask`, `trimesh`, `numpy`, `shapely`, `scipy`, `google-genai`, `psycopg2-binary`, etc.) |
| [scripts_secret_scan.py](scripts_secret_scan.py) | Pre-commit secret scanner (`.githooks/pre-commit`) |

For deeper engine notes and lessons learned, see [cadgen/README.md](cadgen/README.md).

---

## Quick Start

### 1. Local Python Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# Linux/macOS: source .venv/bin/activate

pip install -r requirements.txt
python -m cadgen.server
```

The UI and API will be available at `http://127.0.0.1:8000` (`/` for the landing page, `/app` for the 3D CAD workspace).

### 2. CLI Usage

```bash
# Reconstruct a single STL part
python -m cadgen.cli path/to/part.stl -o out/

# Batch process a directory of STLs
python -m cadgen.cli "automated_output/*.stl" --batch -j 6 -o cadgen_corpus
```

### 3. Docker

```bash
docker build -t cadgen .
docker run -p 8000:8000 cadgen
```

---

## API Overview

| Endpoint | Method | Description |
| :--- | :--- | :--- |
| `/api/health` | `GET` | Lightweight platform health check |
| `/api/health/full` | `GET` | Dependency versions and database connectivity status |
| `/api/analyze` | `POST` | Multipart STL upload returning feature tree, VBA macro, and metrics |
| `/api/parts` | `GET` | List corpus parts |
| `/api/parts/<id>` | `GET` | Stored feature tree and macro for a corpus part |
| `/api/parts/<id>/stl` | `GET` | Raw STL mesh for the 3D viewer |
| `/api/assist/status` | `GET` | Corpus exemplar count and configured LLM providers |
| `/api/assist` | `POST` | Corpus-assisted / LLM-planned reconstruction |
| `/api/chat` | `POST` | Natural-language CAD edit intent & VBA regeneration |
| `/api/stats` | `GET` | Database rollup statistics |

---

## Deployment

- **Frontend (Vercel):** Deployed from [cadgen/web/](cadgen/web/) using [cadgen/web/vercel.json](cadgen/web/vercel.json), which serves the static Three.js workspace and rewrites `/app` and `/api/:path*` to the backend service.
- **Backend (Docker / Render):** Containerized via [Dockerfile](Dockerfile) running `gunicorn cadgen.server:app`.

---

## Testing & Pre-Commit Checks

```bash
# Run the test suite
pytest

# Enable the pre-commit secret scanner hook
git config core.hooksPath .githooks
```
