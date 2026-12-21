"""
pipeline.py
====================================================================
The analyse job, expressed as the stages a user is shown.

Each stage is announced BEFORE the work it names, so the status a
caller sees is the thing currently running rather than the thing just
finished. That matters when a stage takes fifteen seconds.

Persistence is best-effort throughout. A database that is down should
degrade the record, never the result.
"""

from __future__ import annotations

import json
import uuid

import trimesh

from . import db
from .core import recognize, evaluate, emit_vba, feature_validate


def _uid(prefix):
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


# --------------------------------------------------------------------
# persistence
# --------------------------------------------------------------------

def save_model(model_id, project_id, filename, path, mesh):
    if not db.available():
        return
    ext = mesh.extents
    try:
        vol = float(mesh.volume)
    except Exception:
        vol = None
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute("""
                INSERT INTO cadgen_models (model_id, project_id, filename,
                    stored_path, triangle_count, bbox_x, bbox_y, bbox_z,
                    volume_mm3, area_mm2, watertight)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (model_id) DO UPDATE SET
                    filename=EXCLUDED.filename, stored_path=EXCLUDED.stored_path,
                    triangle_count=EXCLUDED.triangle_count,
                    bbox_x=EXCLUDED.bbox_x, bbox_y=EXCLUDED.bbox_y,
                    bbox_z=EXCLUDED.bbox_z, volume_mm3=EXCLUDED.volume_mm3,
                    area_mm2=EXCLUDED.area_mm2, watertight=EXCLUDED.watertight;
            """, (model_id, project_id, filename, str(path),
                  int(len(mesh.faces)), float(ext[0]), float(ext[1]),
                  float(ext[2]), vol, float(mesh.area),
                  bool(mesh.is_watertight)))
            conn.commit()
    except Exception:
        pass


def save_reconstruction(recon_id, model_id, tree, vba, metrics, verdict,
                        target="inventor"):
    if not db.available():
        return
    m = tree.measurements or {}
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute("""
                INSERT INTO cadgen_reconstructions (reconstruction_id, model_id,
                    target_cad, strategy, base_axis, cad_ir, generated_code,
                    iou, verdict, confidence, status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'complete')
                ON CONFLICT (reconstruction_id) DO UPDATE SET
                    cad_ir=EXCLUDED.cad_ir,
                    generated_code=EXCLUDED.generated_code,
                    iou=EXCLUDED.iou, verdict=EXCLUDED.verdict,
                    confidence=EXCLUDED.confidence;
            """, (recon_id, model_id, target, m.get("strategy"),
                  m.get("base_axis"), json.dumps(db._clean(tree.to_dict())),
                  vba, metrics.get("iou"), verdict, tree.confidence))
            conn.commit()
    except Exception:
        pass


def save_features(recon_id, model_id, tree, checks):
    if not db.available():
        return
    by_key = {(c["group"], c["index"]): c for c in (checks or [])}
    rows = []
    from dataclasses import asdict
    for g in tree.groups:
        for i, f in enumerate(g.features):
            c = by_key.get((g.name, i), {})
            rows.append((
                _uid("feat"), recon_id, model_id, g.name, i, f.kind,
                json.dumps(db._clean(asdict(f))), g.confidence,
                c.get("status"),
                c.get("deviation_mm") if c.get("deviation_mm") is not None
                else (None if c.get("iou") is None else 1.0 - c["iou"]),
            ))
    if not rows:
        return
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute("DELETE FROM cadgen_features WHERE reconstruction_id=%s;",
                        (recon_id,))
            cur.executemany("""
                INSERT INTO cadgen_features (feature_id, reconstruction_id,
                    model_id, group_name, idx, kind, params, confidence,
                    status, deviation)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s);""", rows)
            conn.commit()
    except Exception:
        pass


def save_validation(val_id, recon_id, metrics, checks):
    if not db.available():
        return
    passed = sum(1 for c in checks if c.get("status") == "PASS")
    failed = sum(1 for c in checks if c.get("status") == "FAIL")
    mv, rv = metrics.get("mesh_volume_mm3"), metrics.get("recon_volume_mm3")
    verr = (abs(rv - mv) / mv * 100.0) if (mv and rv) else None
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute("""
                INSERT INTO cadgen_validations (validation_id,
                    reconstruction_id, iou, missing_fraction, excess_fraction,
                    mesh_volume, recon_volume, volume_error_pct,
                    features_passed, features_failed, metrics, records, status)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s);
            """, (val_id, recon_id, metrics.get("iou"),
                  metrics.get("missing_fraction"),
                  metrics.get("excess_fraction"), mv, rv, verr,
                  passed, failed,
                  json.dumps(db._clean(metrics)),
                  json.dumps(db._clean(checks)),
                  "PASS" if failed == 0 else "FAIL"))
            conn.commit()
    except Exception:
        pass


# --------------------------------------------------------------------
# the job
# --------------------------------------------------------------------

def analyse_job(progress, stl_path, part_id, model_id=None, project_id=None,
                with_features=True, original_filename=None, sha256=None) -> dict:
    from pathlib import Path
    import hashlib
    stl_p = Path(stl_path)
    if not sha256:
        try:
            sha256 = hashlib.sha256(stl_p.read_bytes()).hexdigest()
        except Exception:
            sha256 = "N/A"
    original_filename = original_filename or stl_p.name

    model_id = model_id or _uid("model")
    recon_id = _uid("recon")
    val_id = _uid("val")

    progress.stage("mesh_validated")
    raw = trimesh.load(str(stl_path), process=True)
    mesh, axis, frac, _T = recognize.prepare(stl_path)
    save_model(model_id, project_id, part_id, stl_path, raw)

    print("=" * 64)
    print(f"[CADGEN PIPELINE] Part ID: {part_id}")
    print(f"[CADGEN PIPELINE] Source STL: {original_filename}")
    print(f"[CADGEN PIPELINE] SHA-256: {sha256}")
    print(f"[CADGEN PIPELINE] Vertices: {len(raw.vertices)}, Faces: {len(raw.faces)}")
    print(f"[CADGEN PIPELINE] Bounds: {raw.bounds.tolist()}")
    print(f"[CADGEN PIPELINE] Extents (mm): {raw.extents.tolist()}")
    print("=" * 64)

    progress.stage("geometry_analyzed")
    prof = recognize.area_profile(mesh, n=24)

    progress.stage("features_detected")
    from .core.agentic_reconstructor import AgenticReconstructor
    recon = AgenticReconstructor(target_iou=0.95, max_passes=2, use_rl=True)
    res = recon.reconstruct(stl_path, part_id=part_id, progress=progress)
    tree = res["tree_obj"]
    tree.measurements["original_filename"] = original_filename
    tree.measurements["sha256"] = sha256

    progress.stage("cad_ir_built")
    ir = tree.to_dict()

    progress.stage("cad_generated")
    metrics = res["metrics"]
    verdict = res["verdict"]
    vba = res["vba"]

    save_reconstruction(recon_id, model_id, tree, vba, metrics, verdict)

    progress.stage("validated")
    checks = res.get("checks")
    if checks is None and with_features:
        checks = feature_validate.validate_tree(tree, mesh)
    elif not with_features:
        checks = []
    save_features(recon_id, model_id, tree, checks)
    save_validation(val_id, recon_id, metrics, checks)
    db.save(tree, metrics, verdict)          # the flat rollup table

    try:
        from pathlib import Path
        import json as _json
        corpus = Path(__file__).resolve().parent.parent / "cadgen_corpus"
        corpus.mkdir(parents=True, exist_ok=True)
        (corpus / f"{part_id}.tree.json").write_text(tree.to_json(), encoding="utf-8")
        (corpus / f"{part_id}.vba").write_text(vba, encoding="utf-8")
        (corpus / f"{part_id}.validation.json").write_text(
            _json.dumps({
                "part_id": part_id,
                "strategy": res.get("strategy"),
                "verdict": verdict,
                "confidence": tree.confidence,
                "metrics": metrics,
                "checks": checks,
                "groups": [g.name for g in tree.groups],
            }, indent=2), encoding="utf-8"
        )
    except Exception:
        pass

    return {
        "model_id": model_id,
        "reconstruction_id": recon_id,
        "validation_id": val_id,
        "part_id": part_id,
        "strategy": res.get("strategy"),
        "verdict": verdict,
        "metrics": metrics,
        "confidence": tree.confidence,
        "tree": ir,
        "vba": vba,
        "checks": checks,
        "check_summary": feature_validate.summarise(checks) if checks else {},
        "stl_url": f"/api/parts/{part_id}/stl",
        "profile_points": len(prof),
    }
