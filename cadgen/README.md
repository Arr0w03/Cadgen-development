# cadgen

STL → feature tree → Inventor VBA, with a measured accuracy score.

Self-contained in this folder. No new dependencies beyond what the
project already had: `trimesh numpy scipy shapely psycopg2 flask`.
No CAD kernel, no LLM calls, no paid services.

## Run

```
python -m cadgen.server                                   # UI + API on :8000
python -m cadgen.cli part.stl -o out/                     # one part
python -m cadgen.cli "automated_output/*.stl" --batch -j 6 -o cadgen_corpus
python -m cadgen.ingest cadgen_corpus                     # push to Neon
```

## API

Analysis takes 5–20 s, so uploads are queued and the request returns at
once with a job id.

```
POST /api/projects              GET /api/projects, /api/projects/{id}
POST /api/models/upload         -> 202 {job_id, model_id, events_url}
GET  /api/jobs/{id}             GET /api/jobs/{id}/events   (SSE)
GET  /api/models/{id}           GET /api/models/{id}/features
GET  /api/reconstruction/{id}   GET /api/reconstruction/{id}/code
POST /api/validate              per-feature check of an edited tree
POST /api/refine                correction loop
```

Jobs run on a small thread pool and record state in Postgres.
**No Redis**: it would be another service to run and secure, the queue
is low-volume, and a durable table is worth more here than throughput —
a job survives a restart and is queryable with everything else.

## How it works

```
STL ──▶ canonical frame ──▶ recognisers ──▶ IR tree ──▶ emit_vba ──▶ .vba
                                  │
                                  └──▶ evaluate ──▶ IoU vs exact sections
```

**IR first.** Recognisers and emitters never touch each other's
formats. Every Inventor quirk is fixed once in `emit_vba.py` instead
of being re-learned per part.

**Two strategies, chosen by score.** `plate` (slab + slots + pattern
rings + throat) and `stack` (merged extruded outlines). Both are built,
both are scored, the better wins — with a 0.05 IoU allowance favouring
the parametric tree, because a named tree beats half a point of IoU
bought with 40 anonymous extrusions.

**Ground truth is exact planar sections**, not `mesh.contains`. On an
open mesh, ray parity reproduces section *area* to under half a percent
while disagreeing on 8–17% of individual *points* — enough to cap any
IoU near 0.74 no matter how good the reconstruction is.

## Accuracy (60-part sample)

| | |
|---|---|
| PASS (IoU ≥ 0.95) | 35 |
| median IoU | 0.962 |
| worst | 0.317 |
| speed | ~1.9 s/part, 6 workers |

Full 1,451-STL corpus: roughly 45 minutes.

## Corpus assist (retrieval + optional LLM)

```
GET  /api/assist/status     corpus size, which providers have a key
POST /api/assist            {"part_id": "..."} -> best-scoring tree
```

A new part is recognised, then compared against its nearest neighbours
in the corpus. Only reconstructions that scored **IoU ≥ 0.95** are used
as exemplars — retrieving a failed one would teach the wrong lesson.

The LLM is **optional and never authoritative**. It does not measure
anything: every dimension comes from the geometry engine, because asking
a language model for a wall thickness replaces a measurement with a
guess. It only proposes a reconstruction *plan*, which deterministic
code then applies and scores. If the score does not improve by a clear
margin, the proposal is discarded.

Free-tier providers — set whichever you have in `cadgen/.env`:

```
CADGEN_GEMINI_KEY=...        # aistudio.google.com  (gemini-2.0-flash)
CADGEN_GROQ_KEY=...          # console.groq.com     (llama-3.3-70b)
CADGEN_OPENROUTER_KEY=...    # openrouter.ai        (:free models)
```

With no key set everything still works; retrieval alone supplies the
recipe.

## Database

Neon Postgres, optional. The DSN comes from `CADGEN_DATABASE_URL` or a
`cadgen/.env` file (gitignored). It is deliberately NOT hardcoded — the
old copy in `rag_cad_codegen.py:41` is a live credential in source.

Everything still works with the database off; it records results, it is
not a dependency.

## Hard-won rules

Documented in the code where they apply, repeated here because each one
cost a failed build:

- `RevolveFeatures.AddFull` raises error 5 when the profile sits ON the
  revolve axis — with the axis as a separate line, overlapping the
  profile edge, clear of it, or as the profile edge itself. Tilted round
  features are circles on a tilted work plane, extruded.
- `AddAsTwoPointRectangle` is axis-aligned only; rotated corner points
  silently produce an upright rectangle.
- Extent direction signs depend on which way a work plane faces. Use
  `kSymmetricExtentDirection` and park the plane clear.
- `to_planar()` frames sections on their own centroid, so 2D coords are
  not world XY unless you pass the transform. A part centred on the
  origin hides this; everything else lands in the wrong place.
- Arc radii are measured about the part centre, not the origin.
- Tube wall thickness comes from section area (`A ≈ 2πR·wall/cos tilt`),
  not from radius percentiles, which over-read the wall many times over
  on a coarse mesh.
- numpy scalars must be cast before they reach psycopg2 or they adapt by
  `repr` into invalid SQL.
- Read `.env` as `utf-8-sig`; PowerShell writes a BOM.
- `trimesh.face_adjacency_angle` does not exist — it is `..._angles`. The
  singular name silently yielded "no patches" on every part.
- Never discard geometry for being complex. `_rings` dropped outlines
  over 300 points instead of simplifying them, so half a part's height
  reconstructed as empty space (IoU 0.31 → 0.71 once fixed).
- A job queue's own bookkeeping arguments must not share names with the
  job's arguments. `submit(..., model_id=...)` swallowed the id, the job
  minted its own, and the caller got an id no row ever used.
- **Worker recycling cost 13x the throughput it protected.** Windows
  spawns rather than forks, so every recycled worker re-imports the
  scientific stack (~4s). `--recycle 3` ran at 1.5 parts/min against
  19.8 with it effectively off. The batch was blamed on 8 GB of RAM for
  hours; the real cause was the memory guard added to protect it.
  Measure a mitigation's cost before trusting it.

## Performance note

A queued analyse of one part takes ~65 s end to end, against 2.6 s/part
in the CLI batch. The difference is per-feature validation (~15 s) plus
two workers sharing the machine. It is asynchronous now, so nothing
blocks, but if interactive turnaround matters the validation pass should
become its own job rather than part of analyse.

## Not done yet

- Fillet / Chamfer / Shell / Loft / Sweep / Rib are emitted only where
  measurable, and nothing measures them yet.
- ~17% of parts still score below 0.85 — mostly organic or heavily
  filleted bodies that neither strategy represents.
- Retrieval over the corpus to seed an LLM pass on the parts that fail.
