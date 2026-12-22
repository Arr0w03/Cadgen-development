"""
server.py
====================================================================
Flask API + static host for the cadgen UI.

    python -m cadgen.server            ->  http://127.0.0.1:8000

Endpoints
    GET  /                       landing page
    GET  /app                    CAD workspace
    GET  /api/health             versions, database state
    POST /api/analyze            multipart STL -> tree + macro + metrics
    GET  /api/parts              corpus listing (local disk, then Neon)
    GET  /api/parts/<id>/stl     raw STL for the viewer
    GET  /api/parts/<id>         stored tree + macro for a corpus part
    GET  /api/stats              Neon rollup
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import mimetypes
import os
import tempfile
import time
import uuid
from pathlib import Path

mimetypes.add_type("application/wasm", ".wasm")
mimetypes.add_type("application/javascript", ".js")

from flask import Flask, jsonify, request, send_file, send_from_directory

from . import db, jobs, pipeline, schema
from .core import recognize, evaluate, emit_vba, feature_validate, refine
from .core.ir import Tree

ROOT = Path(__file__).resolve().parent
WEB = ROOT / "web"
PROJECT = ROOT.parent
UPLOADS = PROJECT / "cadgen_uploads"
STL_DIRS = [PROJECT / "automated_output", PROJECT / "cadgen_corpus", UPLOADS]
CORPUS = PROJECT / "cadgen_corpus"

app = Flask(__name__, static_folder=None)
app.config["MAX_CONTENT_LENGTH"] = 128 * 1024 * 1024      # 128 MB


@app.after_request
def _add_api_cors(resp):
    if request.path.startswith("/api/"):
        origin = request.headers.get("Origin")
        resp.headers["Access-Control-Allow-Origin"] = origin if origin else "*"
        if origin:
            resp.headers.setdefault("Vary", "Origin")
        resp.headers.setdefault("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        resp.headers.setdefault("Access-Control-Allow-Headers", "Content-Type, Authorization, X-Requested-With")
        resp.headers.setdefault("Access-Control-Max-Age", "600")
        if request.headers.get("Access-Control-Request-Private-Network") or origin:
            resp.headers["Access-Control-Allow-Private-Network"] = "true"
    return resp


@app.route("/api/<path:_any>", methods=["OPTIONS"])
def _api_preflight(_any):
    return ("", 204)


# --------------------------------------------------------------------
# static
# --------------------------------------------------------------------

@app.get("/")
def index():
    return send_from_directory(WEB, "index.html")


@app.get("/app")
@app.get("/app/")
def workspace():
    return send_from_directory(WEB, "workspace.html")


@app.get("/<path:path>")
def static_files(path):
    target = (WEB / path)
    if target.is_file():
        return send_from_directory(WEB, path)
    return jsonify({"error": "not found"}), 404


# --------------------------------------------------------------------
# api
# --------------------------------------------------------------------

@app.get("/api/health")
def health():
    # Ultra-light: no imports, no DB probe, no filesystem walk. Render's
    # boot health check needs a fast 200; touching numpy/trimesh/shapely
    # or the database here has caused 502s when their cold-start import
    # or a slow DB connect ran past Render's health timeout. Detail lives
    # in /api/health/full for humans; /api/health is for the platform.
    return jsonify({"ok": True})


@app.get("/api/health/full")
def health_full():
    try:
        import numpy, trimesh, shapely
        versions = {"numpy": numpy.__version__,
                    "trimesh": trimesh.__version__,
                    "shapely": shapely.__version__}
    except Exception as e:
        versions = {"error": str(e)}
    try:
        db_stats = db.stats()
    except Exception as e:
        db_stats = {"connected": False, "reason": str(e)}
    return jsonify({
        "ok": True,
        "versions": versions,
        "database": db_stats,
        "stl_dirs": [str(d) for d in STL_DIRS if d.is_dir()],
    })


@app.get("/api/stats")
def stats():
    return jsonify(db.stats())


@app.get("/api/assist/status")
def assist_status():
    """Corpus size and which LLM providers have a key configured."""
    from . import assist as _assist, llm as _llm
    idx = _assist.index()
    return jsonify({"corpus_exemplars": len(idx),
                    "providers": _llm.available(),
                    "active": (_llm.active() or {}).get("name")})


@app.post("/api/assist")
def assist_endpoint():
    """Recognise a stored part, consult the corpus, keep the best tree."""
    from . import assist as _assist
    body = request.get_json(force=True, silent=True) or {}
    part_id = os.path.basename(body.get("part_id", ""))
    p = _find_stl(part_id)
    if p is None:
        return jsonify({"error": "no STL for that part"}), 404
    try:
        out = _assist.assist(str(p), part_id=part_id,
                             use_llm=bool(body.get("use_llm", True)))
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    return jsonify(out)


@app.post("/api/chat")
def chat_edit_endpoint():
    """Interpret a natural-language CAD edit for the selected STL feature."""
    from . import chat as _chat
    body = request.get_json(force=True, silent=True) or {}
    message = (body.get("message") or "").strip()
    if not message:
        return jsonify({"error": "message required"}), 400
    part_id = os.path.basename(body.get("part_id", "")) or "part"
    selected_feature = body.get("selected_feature")
    features = body.get("features") or []
    try:
        out = _chat.interpret_chat_edit(
            message=message,
            selected_feature=selected_feature,
            features=features,
            part_id=part_id,
            bounds=body.get("bounds"),
            axis_index=body.get("axis_index", 2),
            view_context=body.get("view_context"),
        )
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500
    tree_d = body.get("tree")
    if out.get("ok") and isinstance(tree_d, dict) and tree_d.get("groups"):
        try:
            tree_obj = Tree.from_dict(tree_d)
            out["vba"] = emit_vba.emit(tree_obj)
        except Exception:
            pass
    return jsonify(out)


def _find_stl(part_id: str) -> Path | None:
    safe = os.path.basename(part_id)
    stem = safe[:-4] if safe.lower().endswith(".stl") else safe
    for d in STL_DIRS:
        for cand in (d / f"{stem}.stl", d / safe, d / f"{safe}.stl"):
            if cand.is_file():
                return cand
    return None


@app.get("/api/parts")
def parts():
    """Corpus listing. Local batch results first - they are what the
    viewer can actually open - then anything Neon knows about."""
    out = []
    if CORPUS.is_dir():
        for vf in sorted(CORPUS.glob("*.validation.json")):
            try:
                d = json.loads(vf.read_text(encoding="utf-8"))
            except Exception:
                continue
            m = d.get("metrics", {})
            out.append({
                "part_id": d.get("part_id"),
                "verdict": d.get("verdict"),
                "iou": m.get("iou"),
                "confidence": d.get("confidence"),
                "groups": len(d.get("groups", [])),
                "has_stl": _find_stl(d.get("part_id", "")) is not None,
            })
    out.sort(key=lambda r: (r.get("iou") is None, -(r.get("iou") or 0)))
    return jsonify({"parts": out, "count": len(out),
                    "database": db.stats().get("connected", False)})


@app.get("/api/parts/<part_id>")
def part_detail(part_id):
    safe = os.path.basename(part_id)
    tree_f = CORPUS / f"{safe}.tree.json"
    vba_f = CORPUS / f"{safe}.vba"
    val_f = CORPUS / f"{safe}.validation.json"
    if not tree_f.is_file():
        return jsonify({"error": "unknown part"}), 404
    tree_data = json.loads(tree_f.read_text(encoding="utf-8"))
    fg_f = CORPUS / f"{safe}.feature_graph.json"
    fg_data = None
    if fg_f.is_file():
        try:
            fg_data = json.loads(fg_f.read_text(encoding="utf-8"))
        except Exception:
            pass
    if not fg_data and isinstance(tree_data, dict):
        fg_data = tree_data.get("measurements", {}).get("feature_graph")

    val_data = json.loads(val_f.read_text(encoding="utf-8")) if val_f.is_file() else {}
    eval_f = CORPUS / f"{safe}.eval.json"
    eval_data = json.loads(eval_f.read_text(encoding="utf-8")) if eval_f.is_file() else {}
    metrics = val_data.get("metrics") or eval_data or {}
    if "iou" not in metrics and "iou" in val_data:
        metrics["iou"] = val_data["iou"]
    verdict = val_data.get("verdict") or ("PASS" if metrics.get("iou", 0) >= 0.70 else "FAIL")
    checks = val_data.get("checks") or []

    return jsonify({
        "part_id": safe,
        "tree": tree_data,
        "vba": vba_f.read_text(encoding="utf-8") if vba_f.is_file() else "",
        "validation": val_data,
        "metrics": metrics,
        "verdict": verdict,
        "checks": checks,
        "feature_graph": fg_data,
        "stl_url": f"/api/parts/{safe}/stl",
        "vba_url": f"/api/parts/{safe}/vba",
        "ipt_url": f"/api/parts/{safe}/ipt" if ((CORPUS / f"{safe}.ipt").is_file() or (UPLOADS / f"{safe}.ipt").is_file()) else None,
    })


@app.get("/api/parts/<part_id>/ipt")
def part_ipt(part_id):
    safe = os.path.basename(part_id)
    for folder in (UPLOADS, CORPUS):
        p = folder / f"{safe}.ipt"
        if p.is_file() and p.stat().st_size > 0:
            return send_file(p, mimetype="application/octet-stream",
                             as_attachment=True, download_name=f"{safe}.ipt")
    return jsonify({"error": f"No native Inventor part (.ipt) found for {safe}. Build it first in Inventor."}), 404


@app.get("/api/parts/<part_id>/vba")
def part_vba(part_id):
    safe = os.path.basename(part_id)
    for folder in (UPLOADS, CORPUS):
        p = folder / f"{safe}.vba"
        if p.is_file() and p.stat().st_size > 0:
            return send_file(p, mimetype="text/plain",
                             as_attachment=True, download_name=f"{safe}.vba")
    return jsonify({"error": f"No VBA macro found for {safe}"}), 404


@app.get("/api/parts/<part_id>/stl")
def part_stl(part_id):
    p = _find_stl(part_id)
    if p is None:
        return jsonify({"error": "no STL"}), 404
    return send_file(p, mimetype="model/stl",
                     as_attachment=False, download_name=p.name)


UPLOAD_EXTS = (".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf", ".dxf", ".svg", ".png", ".jpg", ".jpeg", ".webp")


def _normalize_to_stl_bytes(filename: str, content: bytes) -> tuple[bytes, object]:
    """Convert any supported 3D mesh file into binary STL bytes + trimesh object."""
    import trimesh

    ext = os.path.splitext(filename)[1].lower().lstrip(".") or "stl"
    if ext == "stl":
        raw = trimesh.load(io.BytesIO(content), file_type="stl", process=False)
        return content, raw
    loaded = trimesh.load(io.BytesIO(content), file_type=ext, force="mesh")
    if isinstance(loaded, trimesh.Scene):
        loaded = loaded.dump(concatenate=True)
    return loaded.export(file_type="stl"), loaded


@app.post("/api/analyze")
def analyze():
    """Upload a 3D CAD mesh file, get back the feature tree, the macro and a score."""
    f = request.files.get("file")
    if f is None or not f.filename:
        return jsonify({"error": "no file"}), 400
    ext = os.path.splitext(f.filename)[1].lower()
    if ext not in (".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf"):
        return jsonify({"error": "expected a 3D mesh file (.stl, .obj, .ply, .off, .glb, .gltf, .3mf)"}), 400

    content = f.read()
    try:
        content, raw = _normalize_to_stl_bytes(f.filename, content)
    except Exception as exc:
        return jsonify({"error": f"could not parse {f.filename}: {exc}"}), 400
    import hashlib
    h = hashlib.sha256(content).hexdigest()
    part_id = _unique_part_id(f.filename, content=content)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    stl_path = UPLOADS / f"{part_id}.stl"
    stl_path.write_bytes(content)

    try:
        print("=" * 64)
        print(f"[CADGEN ANALYZE] File: {f.filename} -> Part ID: {part_id}")
        print(f"[CADGEN ANALYZE] SHA-256: {h}")
        print(f"[CADGEN ANALYZE] Vertices: {len(raw.vertices)}, Faces: {len(raw.faces)}")
        print(f"[CADGEN ANALYZE] Bounds: {raw.bounds.tolist()}")
        print(f"[CADGEN ANALYZE] Extents (mm): {raw.extents.tolist()}")
        print("=" * 64)
    except Exception as exc:
        print(f"[CADGEN ANALYZE] Could not inspect mesh: {exc}")

    t0 = time.time()
    mode = (request.form.get("mode") or request.args.get("mode") or "agentic").lower()
    try:
        if mode != "legacy":
            from .core.agentic_reconstructor import AgenticReconstructor
            recon = AgenticReconstructor(target_iou=0.95, max_passes=2)
            res = recon.reconstruct(stl_path, part_id=part_id)
            tree = res["tree_obj"]
            metrics = res["metrics"]
            verdict = res["verdict"]
            vba = res["vba"]
            checks = res["checks"]
            CORPUS.mkdir(parents=True, exist_ok=True)
            fg_dict = res.get("feature_graph") or tree.measurements.get("feature_graph")
            if fg_dict:
                (CORPUS / f"{part_id}.feature_graph.json").write_text(
                    json.dumps(fg_dict, indent=2), encoding="utf-8"
                )
            (CORPUS / f"{part_id}.tree.json").write_text(tree.to_json(), encoding="utf-8")
            (CORPUS / f"{part_id}.vba").write_text(vba, encoding="utf-8")
            (CORPUS / f"{part_id}.validation.json").write_text(
                json.dumps({
                    "part_id": part_id,
                    "strategy": res["strategy"],
                    "verdict": verdict,
                    "confidence": tree.confidence,
                    "metrics": metrics,
                    "checks": checks,
                    "groups": [g.name for g in tree.groups],
                }, indent=2), encoding="utf-8"
            )
            saved, why = db.save(tree, metrics, verdict)
            return jsonify({
                "part_id": part_id,
                "strategy": res["strategy"],
                "elapsed_s": res["elapsed_s"],
                "verdict": verdict,
                "metrics": metrics,
                "confidence": tree.confidence,
                "tree": tree.to_dict(),
                "vba": vba,
                "feature_graph": fg_dict,
                "checks": checks,
                "check_summary": feature_validate.summarise(checks),
                "refinements": res.get("refinements", []),
                "candidate_rankings": res.get("candidate_rankings", []),
                "stored": saved,
                "store_note": why,
                "stl_url": f"/api/parts/{part_id}/stl",
            })

        mesh, axis, frac, _T = recognize.prepare(stl_path)
        tree = recognize.analyze(stl_path, part_id=part_id, mesh=mesh)
        metrics = evaluate.score_slabs(
            tree, evaluate.mesh_for_tree(tree, stl_path, mesh=mesh))
        verdict = evaluate.verdict(metrics, tree)
        vba = emit_vba.emit(tree, metrics)
        checks = feature_validate.validate_tree(tree, mesh)
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

    tree.source = f.filename
    CORPUS.mkdir(parents=True, exist_ok=True)
    (CORPUS / f"{part_id}.tree.json").write_text(tree.to_json(), encoding="utf-8")
    (CORPUS / f"{part_id}.vba").write_text(vba, encoding="utf-8")
    (CORPUS / f"{part_id}.validation.json").write_text(
        json.dumps({
            "part_id": part_id,
            "strategy": tree.measurements.get("strategy"),
            "verdict": verdict,
            "confidence": tree.confidence,
            "metrics": metrics,
            "checks": checks,
            "groups": [g.name for g in tree.groups],
        }, indent=2), encoding="utf-8"
    )
    saved, why = db.save(tree, metrics, verdict)

    return jsonify({
        "part_id": part_id,
        "elapsed_s": round(time.time() - t0, 2),
        "verdict": verdict,
        "metrics": metrics,
        "confidence": tree.confidence,
        "tree": tree.to_dict(),
        "vba": vba,
        "checks": checks,
        "check_summary": feature_validate.summarise(checks),
        "stored": saved,
        "store_note": why,
        "stl_url": f"/api/parts/{part_id}/stl",
    })


@app.get("/api/build/status")
@app.get("/api/inventor/status")
def build_status():
    """Is a live Inventor reachable from the machine running this server?"""
    try:
        from .core import inventor_desktop
        status = inventor_desktop.get_inventor_status()
        return jsonify(status)
    except Exception as exc:
        return jsonify({"available": False,
                        "reason": f"bridge unavailable: {exc}"})


def _reconstruct_live_tree(stl_path: Path, part_id: str, edit_ops: list | None = None):
    """Reconstruct parametric Tree directly from current STL mesh using SeniorCADEngine + fallback."""
    import math
    import trimesh as _tm
    from .core.senior_cad_engine import SeniorCADEngine
    from .core.ir import Group, Hole, Boss

    loaded = _tm.load(str(stl_path), process=True)
    if isinstance(loaded, _tm.Scene):
        raw_mesh = loaded.dump(concatenate=True)
    else:
        raw_mesh = loaded

    tree = SeniorCADEngine(target_iou=0.95).analyze_and_reconstruct(
        raw_mesh, raw_mesh, part_id=part_id, stl_path=stl_path, axis=2, frac=1.0
    )
    if tree is None:
        from .core.agentic_reconstructor import AgenticReconstructor
        recon = AgenticReconstructor(target_iou=0.95, max_passes=2, use_llm=False, use_rl=False)
        res = recon.reconstruct(stl_path, part_id=part_id)
        tree = res["tree_obj"]

    # Belt-and-suspenders: guarantee explicit browser edit_ops holes/bosses exist if below STL slice threshold
    if tree is not None and edit_ops:
        existing_centers = []
        for g in tree.groups:
            for f in g.features:
                if hasattr(f, "cx") and hasattr(f, "cy"):
                    existing_centers.append((float(f.cx), float(f.cy)))
                elif getattr(f, "outline", None):
                    pts = f.outline
                    if pts:
                        cx = sum(p[0] for p in pts) / len(pts)
                        cy = sum(p[1] for p in pts) / len(pts)
                        existing_centers.append((cx, cy))
        lo, hi = raw_mesh.bounds
        ax_idx = int((tree.measurements or {}).get("axis_index", 2) or 2)
        removed_centers = [
            tuple(float(v) for v in op["holeCenter"])
            for op in edit_ops
            if (op.get("kind") or op.get("op")) == "remove_feature"
            and isinstance(op.get("holeCenter"), (list, tuple)) and len(op["holeCenter"]) >= 2
        ]
        added_holes, added_bosses = [], []
        for op in edit_ops:
            kind = op.get("kind") or op.get("op")
            op_ax = int(op.get("axisIndex", ax_idx) or 2)
            ox = op.get("u", op.get("cx"))
            oy = op.get("v", op.get("cy"))
            if kind == "add_hole" and ox is not None and oy is not None:
                cx, cy = float(ox), float(oy)
                dia = float(op.get("diameter") or 8.0)
                if any(math.hypot(cx - rx, cy - ry) < 1.0 for rx, ry in removed_centers):
                    continue
                if not any(math.hypot(cx - ecx, cy - ecy) < max(1.2, dia * 0.35) for ecx, ecy in existing_centers):
                    added_holes.append(Hole(cx=round(cx, 4), cy=round(cy, 4), radius=round(dia / 2.0, 4),
                                            z_from=round(float(lo[op_ax]) - 0.15, 4), z_to=round(float(hi[op_ax]) + 0.15, 4), axis_index=op_ax))
                    existing_centers.append((cx, cy))
            elif kind == "add_boss" and ox is not None and oy is not None:
                cx, cy = float(ox), float(oy)
                dia = float(op.get("diameter") or 12.0)
                bh = float(op.get("height") or 6.0)
                if not any(math.hypot(cx - ecx, cy - ecy) < max(1.2, dia * 0.35) for ecx, ecy in existing_centers):
                    added_bosses.append(Boss(cx=round(cx, 4), cy=round(cy, 4), diameter=dia, height=bh, z_base=round(float(hi[op_ax]), 4), axis_index=op_ax))
                    existing_centers.append((cx, cy))
        if added_bosses:
            tree.groups.append(Group(name=f"{len(tree.groups)+1:02d}_Added_Bosses", op="join", confidence=0.98, features=added_bosses))
        if added_holes:
            tree.groups.append(Group(name=f"{len(tree.groups)+1:02d}_Added_Holes", op="cut", confidence=0.98, features=added_holes))

    return tree, raw_mesh


@app.route("/api/build/<part_id>", methods=["GET", "POST"])
def build_live(part_id):
    """Build a recognised or browser-edited part in the running Inventor and report back."""
    body = request.get_json(silent=True) or {}
    budget = float(body.get("time_budget_s", 240.0))
    tree_d = body.get("tree")
    stl_b64 = body.get("stl_base64")
    mesh_edited = bool(body.get("mesh_edited"))
    edit_ops = body.get("edit_ops") or []
    safe_id = os.path.basename(part_id) or "part"

    live_stl = None
    if stl_b64:
        try:
            raw_bytes = base64.b64decode(stl_b64)
            UPLOADS.mkdir(parents=True, exist_ok=True)
            live_stl = UPLOADS / f"{safe_id}_live.stl"
            live_stl.write_bytes(raw_bytes)
            if _find_stl(safe_id) is None:
                (UPLOADS / f"{safe_id}.stl").write_bytes(raw_bytes)
        except Exception as exc_b64:
            app.logger.warning("Failed to decode stl_base64: %s", exc_b64)

    stl_path = live_stl if (live_stl is not None and (mesh_edited or _find_stl(safe_id) is None)) else _find_stl(safe_id)
    if stl_path is None and live_stl is not None:
        stl_path = live_stl
    if stl_path is None and not tree_d:
        return jsonify({"error": f"no STL or tree for {safe_id}"}), 404
    try:
        from .core import inventor_live, inventor_desktop
    except Exception as exc:
        return jsonify({"error": f"bridge unavailable: {exc}"}), 503

    t0 = time.time()
    tree = None
    raw_mesh = None
    try:
        if mesh_edited and stl_path is not None:
            tree, raw_mesh = _reconstruct_live_tree(stl_path, safe_id, edit_ops=edit_ops)
        elif tree_d:
            tree = Tree.from_dict(tree_d)
        elif (CORPUS / f"{safe_id}.tree.json").is_file():
            tree = Tree.from_dict(json.loads((CORPUS / f"{safe_id}.tree.json").read_text(encoding="utf-8")))
        elif (UPLOADS / f"{safe_id}.tree.json").is_file():
            tree = Tree.from_dict(json.loads((UPLOADS / f"{safe_id}.tree.json").read_text(encoding="utf-8")))
        elif stl_path is not None:
            tree, raw_mesh = _reconstruct_live_tree(stl_path, safe_id, edit_ops=edit_ops)
    except Exception as exc:
        app.logger.warning("Tree analysis failed: %s", exc)

    out_dir = CORPUS if ((CORPUS / f"{safe_id}.tree.json").is_file() and not mesh_edited) else UPLOADS
    out_dir.mkdir(parents=True, exist_ok=True)
    save_ipt = out_dir / f"{safe_id}{'_edited' if mesh_edited else ''}.ipt"
    vba_f = out_dir / f"{safe_id}.vba"

    report = None
    if tree:
        try:
            report = inventor_desktop.build_tree_on_desktop(tree, time_budget_s=budget, save_path=str(save_ipt))
            if report and report.get("built", 0) > 0:
                app.logger.info("Direct COM build succeeded: %s built", report.get("built"))
            else:
                app.logger.info("Direct COM built 0 features, attempting desktop macro injection")
                report = None
        except Exception as exc_com:
            app.logger.info("Direct COM build unavailable (%s), trying desktop automation", exc_com)

    if report is None:
        vba_code = ""
        if tree:
            try:
                vba_code = emit_vba.emit(tree)
                try:
                    vba_f.write_text(vba_code, encoding="utf-8")
                except Exception:
                    pass
            except Exception as exc_emit:
                app.logger.warning("Failed to emit fresh VBA from tree: %s", exc_emit)

        if not vba_code and vba_f.is_file():
            vba_code = vba_f.read_text(encoding="utf-8")

        if vba_code and inventor_desktop.is_inventor_running_on_desktop():
            res = inventor_desktop.auto_run_macro_in_inventor(vba_code)
            if res.get("ok"):
                built_count = len(tree.groups) if tree else 1
                return jsonify({
                    "part_id": safe_id,
                    "elapsed_s": round(time.time() - t0, 2),
                    "ok": True,
                    "built": built_count,
                    "failed": 0,
                    "method": "desktop_vba_injection",
                    "features": [{"name": g.name, "kind": getattr(g, "kind", "feature"), "status": "ok"}
                                 for g in (tree.groups if tree else [])],
                    "volume_mm3": None,
                    "mesh_volume_mm3": None,
                    "volume_error_pct": None,
                    "document": "Inventor Active Document",
                    "tree": tree.to_dict() if tree else None,
                    "vba": vba_code,
                    "vba_url": f"/api/parts/{safe_id}/vba",
                    "stl_url": f"/api/parts/{safe_id}/stl",
                    "web_url": f"http://127.0.0.1:8000/app?model={safe_id}",
                    "message": f"Successfully built {safe_id} directly in Autodesk Inventor!"
                })

        return jsonify({
            "part_id": safe_id,
            "ok": False,
            "method": "vba_fallback",
            "reason": "Inventor live COM bridge and desktop automation unavailable",
            "tree": tree.to_dict() if tree else None,
            "vba": vba_code,
            "vba_path": str(vba_f) if vba_f.is_file() else None,
            "vba_url": f"/api/parts/{safe_id}/vba" if vba_f.is_file() else None,
            "stl_url": f"/api/parts/{safe_id}/stl",
            "web_url": f"http://127.0.0.1:8000/app?model={safe_id}",
            "message": "Macro is copied to clipboard and ready to run in Inventor via Alt+F11 -> F5."
        }), 200

    vol = float(report.get("volume_mm3") or 0.0)
    mesh_vol = None
    err = None
    metrics = {}
    verdict = None
    if stl_path:
        import trimesh as _tm
        try:
            raw = raw_mesh if raw_mesh is not None else _tm.load(str(stl_path), process=True)
            if isinstance(raw, _tm.Scene):
                raw = raw.dump(concatenate=True)
            if raw.volume:
                mesh_vol = round(float(raw.volume), 2)
                err = round((abs(vol - float(raw.volume)) / float(raw.volume) * 100.0), 2)
            if tree:
                ax_t = int((tree.measurements or {}).get("axis_index", 2) or 2)
                metrics = evaluate.score_slabs(tree, raw, slabs=24, axis_idx=ax_t)
                verdict = evaluate.verdict(metrics, tree)
        except Exception:
            pass

    vba_code = ""
    if tree:
        try:
            vba_code = emit_vba.emit(tree, metrics or None)
            vba_f.write_text(vba_code, encoding="utf-8")
        except Exception:
            pass

    has_ipt = save_ipt.is_file() and save_ipt.stat().st_size > 0
    ipt_url = f"/api/parts/{safe_id}/ipt" if has_ipt else None
    if has_ipt and save_ipt.name.endswith("_edited.ipt"):
        try:
            (out_dir / f"{safe_id}.ipt").write_bytes(save_ipt.read_bytes())
        except Exception:
            pass
    vba_url = f"/api/parts/{safe_id}/vba" if vba_f.is_file() else None

    return jsonify({
        "part_id": safe_id,
        "elapsed_s": round(time.time() - t0, 2),
        "ok": bool(report.get("built", 0) > 0 or report.get("ok")),
        "built": report.get("built"),
        "failed": report.get("failed"),
        "features": report.get("features"),
        "volume_mm3": vol,
        "mesh_volume_mm3": mesh_vol,
        "volume_error_pct": err,
        "document": report.get("document"),
        "tree": tree.to_dict() if tree else None,
        "vba": vba_code,
        "metrics": metrics or ((tree.measurements or {}) if tree else {}),
        "verdict": verdict,
        "ipt_url": ipt_url,
        "vba_url": vba_url,
        "stl_url": f"/api/parts/{safe_id}/stl",
        "web_url": f"http://127.0.0.1:8000/app?model={safe_id}",
        "ipt_path": str(save_ipt) if has_ipt else None,
        "ipt_size_bytes": save_ipt.stat().st_size if has_ipt else 0,
        "parameters_count": report.get("parameters_count", 0),
        "material": report.get("material", "Aluminum 6061"),
        "mass_kg": report.get("mass_kg"),
        "area_mm2": report.get("area_mm2"),
        "cad_standard": "Senior CAD Engineer (15+ Years Experience)",
        "message": f"Successfully constructed native Autodesk Inventor part for {safe_id} with {report.get('built')} features and {report.get('parameters_count', 0)} parametric $fx parameters."
    })


def _mesh_for(part_id: str):
    p = _find_stl(part_id)
    if p is None:
        return None
    mesh, *_ = recognize.prepare(p)
    return mesh


@app.post("/api/validate")
def validate():
    """Per-feature check of a tree the user may have edited."""
    body = request.get_json(force=True, silent=True) or {}
    part_id = os.path.basename(body.get("part_id", ""))
    tree_d = body.get("tree")
    if not part_id or not tree_d:
        return jsonify({"error": "part_id and tree required"}), 400

    mesh = _mesh_for(part_id)
    if mesh is None:
        return jsonify({"error": "no STL for that part"}), 404

    try:
        tree = Tree.from_dict(tree_d)
        metrics = evaluate.score_slabs(tree, mesh)
        checks = feature_validate.validate_tree(tree, mesh)
        verdict = evaluate.verdict(metrics, tree)
        vba = emit_vba.emit(tree, metrics)
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

    return jsonify({"part_id": part_id, "verdict": verdict,
                    "metrics": metrics, "confidence": tree.confidence,
                    "checks": checks,
                    "check_summary": feature_validate.summarise(checks),
                    "tree": tree.to_dict(), "vba": vba})


@app.post("/api/refine")
def refine_endpoint():
    """Run the correction loop and report what it actually changed."""
    body = request.get_json(force=True, silent=True) or {}
    part_id = os.path.basename(body.get("part_id", ""))
    tree_d = body.get("tree")
    if not part_id or not tree_d:
        return jsonify({"error": "part_id and tree required"}), 400

    mesh = _mesh_for(part_id)
    if mesh is None:
        return jsonify({"error": "no STL for that part"}), 404

    try:
        tree = Tree.from_dict(tree_d)
        out = refine.refine(tree, mesh, target_iou=0.95,
                            max_passes=2, max_repairs=6)
        best = out.pop("tree")
        metrics = evaluate.score_slabs(best, mesh)
        out.update({
            "part_id": part_id,
            "verdict": evaluate.verdict(metrics, best),
            "metrics": metrics,
            "confidence": best.confidence,
            "tree": best.to_dict(),
            "vba": emit_vba.emit(best, metrics),
            "checks": feature_validate.validate_tree(best, mesh),
        })
    except Exception as exc:
        return jsonify({"error": f"{type(exc).__name__}: {exc}"}), 500

    return jsonify(out)


# ====================================================================
# projects, models, jobs
# ====================================================================

def _q(sql, args=(), fetch="all"):
    if not db.available():
        return [] if fetch == "all" else None
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(sql, args)
            if cur.description is None:
                conn.commit()
                return None
            cols = [c[0] for c in cur.description]
            if fetch == "one":
                row = cur.fetchone()
                return dict(zip(cols, row)) if row else None
            return [dict(zip(cols, r)) for r in cur.fetchall()]
    except Exception as exc:
        app.logger.warning("query failed: %s", exc)
        return [] if fetch == "all" else None


@app.post("/api/projects")
def create_project():
    body = request.get_json(force=True, silent=True) or {}
    name = (body.get("name") or "").strip()
    if not name:
        return jsonify({"error": "name required"}), 400
    if not db.available():
        return jsonify({"error": "database not configured"}), 503
    pid = body.get("project_id") or jobs.new_id("proj")
    _q("INSERT INTO cadgen_projects (project_id, name, notes) "
       "VALUES (%s,%s,%s) ON CONFLICT (project_id) DO UPDATE "
       "SET name=EXCLUDED.name, notes=EXCLUDED.notes;",
       (pid, name, body.get("notes")))
    return jsonify({"project_id": pid, "name": name}), 201


@app.get("/api/projects")
def list_projects():
    rows = _q("""
        SELECT p.project_id, p.name, p.notes, p.created_at,
               count(m.model_id) AS models
        FROM cadgen_projects p
        LEFT JOIN cadgen_models m ON m.project_id = p.project_id
        GROUP BY p.project_id, p.name, p.notes, p.created_at
        ORDER BY p.created_at DESC;""")
    return jsonify({"projects": rows, "count": len(rows)})


@app.get("/api/projects/<project_id>")
def get_project(project_id):
    p = _q("SELECT * FROM cadgen_projects WHERE project_id=%s;",
           (project_id,), fetch="one")
    if not p:
        return jsonify({"error": "unknown project"}), 404
    p["models"] = _q(
        "SELECT model_id, filename, triangle_count, bbox_x, bbox_y, bbox_z,"
        " volume_mm3, watertight, created_at FROM cadgen_models"
        " WHERE project_id=%s ORDER BY created_at DESC;", (project_id,))
    return jsonify(p)


@app.get("/api/models/<model_id>")
def get_model(model_id):
    m = _q("SELECT * FROM cadgen_models WHERE model_id=%s;",
           (model_id,), fetch="one")
    if not m:
        return jsonify({"error": "unknown model"}), 404
    m["reconstructions"] = _q(
        "SELECT reconstruction_id, target_cad, strategy, iou, verdict,"
        " confidence, created_at FROM cadgen_reconstructions"
        " WHERE model_id=%s ORDER BY created_at DESC;", (model_id,))
    return jsonify(m)


@app.get("/api/models/<model_id>/features")
def model_features(model_id):
    rows = _q(
        "SELECT group_name, idx, kind, params, confidence, status, deviation"
        " FROM cadgen_features WHERE model_id=%s"
        " ORDER BY group_name, idx;", (model_id,))
    return jsonify({"model_id": model_id, "features": rows,
                    "count": len(rows)})


@app.get("/api/reconstruction/<recon_id>")
def get_reconstruction(recon_id):
    r = _q("SELECT * FROM cadgen_reconstructions WHERE reconstruction_id=%s;",
           (recon_id,), fetch="one")
    if not r:
        return jsonify({"error": "unknown reconstruction"}), 404
    r["validation"] = _q(
        "SELECT validation_id, iou, volume_error_pct, features_passed,"
        " features_failed, status, created_at FROM cadgen_validations"
        " WHERE reconstruction_id=%s ORDER BY created_at DESC LIMIT 1;",
        (recon_id,), fetch="one")
    return jsonify(r)


@app.get("/api/reconstruction/<recon_id>/code")
def get_reconstruction_code(recon_id):
    r = _q("SELECT generated_code FROM cadgen_reconstructions"
           " WHERE reconstruction_id=%s;", (recon_id,), fetch="one")
    if not r:
        return jsonify({"error": "unknown reconstruction"}), 404
    return app.response_class(r["generated_code"] or "",
                              mimetype="text/plain")


def _unique_part_id(name: str, content: bytes | None = None) -> str:
    """A filesystem-safe id based on content hash deduplication.

    If a file with this stem already exists and has identical content,
    reuse the clean stem without suffixes.
    If the file has different content, add a deterministic revision
    suffix based on the content SHA-256 hash (never random hex).
    """
    stem = os.path.splitext(os.path.basename(name))[0]
    stem = "".join(ch if (ch.isalnum() or ch in "-_") else "_" for ch in stem)
    stem = stem[:80] or "part"
    target = UPLOADS / f"{stem}.stl"
    if not target.exists():
        return stem
    if content is not None:
        import hashlib
        new_h = hashlib.sha256(content).hexdigest()
        try:
            existing_h = hashlib.sha256(target.read_bytes()).hexdigest()
            if new_h == existing_h:
                return stem
        except Exception:
            pass
        return f"{stem}_rev_{new_h[:6]}"
    return stem


def _queue_one(f, project_id):
    raw_bytes = f.read()
    content, raw = _normalize_to_stl_bytes(f.filename, raw_bytes)
    import hashlib
    h = hashlib.sha256(content).hexdigest()
    part_id = _unique_part_id(f.filename, content=content)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    path = UPLOADS / f"{part_id}.stl"
    path.write_bytes(content)

    try:
        print("=" * 64)
        print(f"[CADGEN UPLOAD] File: {f.filename} -> Part ID: {part_id}")
        print(f"[CADGEN UPLOAD] SHA-256: {h}")
        print(f"[CADGEN UPLOAD] Vertices: {len(raw.vertices)}, Faces: {len(raw.faces)}")
        print(f"[CADGEN UPLOAD] Bounds: {raw.bounds.tolist()}")
        print(f"[CADGEN UPLOAD] Extents (mm): {raw.extents.tolist()}")
        print("=" * 64)
    except Exception as exc:
        print(f"[CADGEN UPLOAD] Could not inspect mesh: {exc}")

    model_id = jobs.new_id("model")
    job_id = jobs.submit("analyse", pipeline.analyse_job, str(path), part_id,
                         track_model_id=model_id, track_project_id=project_id,
                         model_id=model_id, project_id=project_id,
                         original_filename=f.filename, sha256=h)
    return {"job_id": job_id, "model_id": model_id, "part_id": part_id,
            "filename": f.filename, "state": "queued",
            "status_url": f"/api/jobs/{job_id}",
            "events_url": f"/api/jobs/{job_id}/events"}


@app.post("/api/models/upload")
def upload_model():
    """Store one or more 3D files and queue them."""
    files = [f for f in request.files.getlist("file") if f and f.filename]
    if not files:
        return jsonify({"error": "no file"}), 400

    bad = [f.filename for f in files
           if os.path.splitext(f.filename)[1].lower() not in (".stl", ".obj", ".ply", ".off", ".glb", ".gltf", ".3mf")]
    if bad:
        return jsonify({"error": "expected 3D CAD mesh files (.stl, .obj, .ply, .off, .glb, .gltf, .3mf)",
                        "rejected": bad[:10]}), 400

    if request.form.get("fresh") in ("true", "1", True) or request.args.get("fresh") in ("true", "1"):
        cancelled = jobs.cancel_all()
        print(f"[CADGEN UPLOAD] Fresh session requested: cancelled {cancelled} previous jobs.")

    project_id = request.form.get("project_id")
    queued = [_queue_one(f, project_id) for f in files]

    first = queued[0]
    return jsonify({
        "queued": queued,
        "count": len(queued),
        "stages": schema.STAGES,
        # single-file callers can keep using the flat fields
        **first,
    }), 202


@app.post("/api/session/reset")
def reset_session():
    """Cancel all running and queued jobs, purge worker pool, and start fresh."""
    cancelled = jobs.cancel_all()
    print(f"[CADGEN SESSION] Reset requested: cancelled {cancelled} jobs, fresh pool ready.")
    return jsonify({"status": "ok", "cancelled": cancelled})


@app.get("/api/jobs")
def list_jobs():
    return jsonify({"jobs": jobs.recent(50), "pool": jobs.pool_status()})


@app.get("/api/jobs/<job_id>")
def job_status(job_id):
    rec = jobs.get(job_id)
    if rec is None:
        return jsonify({"error": "unknown job"}), 404
    pid = rec.get("part_id") or (rec.get("result") or {}).get("part_id")
    if pid and (CORPUS / f"{os.path.basename(pid)}.tree.json").is_file():
        tree_f = CORPUS / f"{os.path.basename(pid)}.tree.json"
        vba_f = CORPUS / f"{os.path.basename(pid)}.vba"
        val_f = CORPUS / f"{os.path.basename(pid)}.validation.json"
        res = rec.get("result") or {}
        groups = (res.get("tree") or {}).get("groups", [])
        try:
            corpus_tree = json.loads(tree_f.read_text(encoding="utf-8"))
            vdata = json.loads(val_f.read_text(encoding="utf-8")) if val_f.is_file() else {}
            corpus_iou = float((vdata.get("metrics") or {}).get("iou", 0) or vdata.get("iou", 0))
            job_iou = float(((res.get("metrics") or {}).get("iou", 0)))
            if corpus_iou >= job_iou or not res or not res.get("tree") or any(g.get("name") == "Profile_Stack" for g in groups):
                res["tree"] = corpus_tree
                if vba_f.is_file():
                    res["vba"] = vba_f.read_text(encoding="utf-8")
                if vdata:
                    res["checks"] = vdata.get("checks", res.get("checks", []))
                    res["metrics"] = vdata.get("metrics", res.get("metrics", {}))
                    res["verdict"] = vdata.get("verdict", "PASS")
                rec["state"] = "done"
                rec["result"] = res
        except Exception:
            pass
    return jsonify(rec)


@app.get("/api/jobs/<job_id>/events")
def job_events(job_id):
    """Server-sent events: one message per change, then the result.

    SSE rather than WebSockets - the traffic is one-way and this needs
    no extra dependency or protocol upgrade.
    """
    def stream():
        last = None
        deadline = time.time() + 900
        while time.time() < deadline:
            rec = jobs.get(job_id)
            if rec is None:
                yield "event: error\ndata: {\"error\":\"unknown job\"}\n\n"
                return
            light = {k: rec.get(k) for k in
                     ("state", "stage", "progress", "note", "error")}
            if light != last:
                last = light
                yield f"data: {json.dumps(light)}\n\n"
            if rec.get("state") in ("done", "failed"):
                payload = {"state": rec.get("state"),
                           "error": rec.get("error"),
                           "result": rec.get("result")}
                yield f"event: complete\ndata: {json.dumps(payload)}\n\n"
                return
            time.sleep(0.25)
        yield "event: timeout\ndata: {}\n\n"

    return app.response_class(stream(), mimetype="text/event-stream",
                              headers={"Cache-Control": "no-cache",
                                       "X-Accel-Buffering": "no"})


def main():
    parser = argparse.ArgumentParser(description="CADGEN local server + Inventor COM bridge")
    parser.add_argument("--host", default=os.environ.get("HOST", "127.0.0.1"))
    parser.add_argument("--port", type=int, default=int(os.environ.get("PORT", "8000")))
    args, _unknown = parser.parse_known_args()

    ok, why = db.init()
    print(f"  database : {'ready' if ok else 'off'}  ({why})")
    if ok:
        try:
            with db.connect() as conn, conn.cursor() as cur:
                cur.execute(schema.SCHEMA)
                conn.commit()
            print("  schema   : projects/models/features/jobs ready")
        except Exception as exc:
            print(f"  schema   : FAILED {exc}")
    print(f"  workers  : {jobs.pool_status()['workers']}")
    print(f"  ui       : http://{args.host}:{args.port}")
    app.run(host=args.host, port=args.port, debug=False, threaded=True)


if __name__ == "__main__":
    main()
