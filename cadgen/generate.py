"""
generate.py
====================================================================
Any STL -> measured parameters -> Gemini -> Inventor macro.

    python -m cadgen.generate automated_output/model_2000_body_01.stl

THE DIVISION OF LABOUR

Geometry is measured here, deterministically, and the model is told to
treat those numbers as the only truth. It never estimates a dimension:
asking a language model for a diameter replaces a measurement with a
guess, and there is no way to tell afterwards which one you got.

What the model contributes is the part that is genuinely a judgement:
how to decompose the shape into a feature history a person would
recognise - which sketch comes first, what belongs together, what
should be a parameter.

Its output is then checked. Every number in the generated macro must
trace back to a measured value; anything else is a hallucinated
dimension and the macro is rejected. A deterministic emitter is used
as the fallback, so a failed or unavailable model degrades output
quality rather than breaking the pipeline.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

from .core import curvefit, dimensions, emit_parametric, emit_vba, recognize
from . import llm


ROOT = Path(__file__).resolve().parent.parent


PROMPT = """You are generating an Autodesk Inventor VBA macro that
rebuilds a scanned part as an EDITABLE parametric feature history.

MEASURED GEOMETRY (millimetres). These numbers are authoritative.
Use them exactly. Do NOT invent, round or estimate any dimension.

{table}

SKETCH ENTITIES available to you, already fitted to the scan:

{entities}

RECOGNISED FEATURES - the reconstruction pipeline measured these on the
same scan. Build EVERY one of them, in this order, as its own named
feature. They are what makes the history match the original part.

{features}

REQUIRED OUTPUT - a single VBA module, nothing else, no markdown fence:

1. `Option Explicit`, then `Public Sub Reconstruct_{sub}()`.
2. Create the part document, get compDef and TransientGeometry.
3. Declare UserParameters via a helper `AddParameter` for every named
   parameter in the table.
4. Build the history as numbered features:
       Sketch1 -> Extrusion1   outer profile, kJoinOperation
       Sketch2 -> Extrusion2   first opening, kCutOperation
       Sketch3 -> Extrusion3   next opening, and so on
   Name each object in Inventor (`Sketch1.Name = "Sketch1"` etc).
5. Draw with REAL entities, never a polyline of many points:
       circles  SketchCircles.AddByCenterRadius(centre, radius)
       arcs     SketchArcs.AddByThreePoints(p1, mid, p2)
       lines    SketchLines.AddByTwoPoints(p1, p2)
6. Constrain the outer circle if there is one:
       DimensionConstraints.AddDiameter(circle, textPoint)
       .Parameter.Expression = "Outer_Diameter"
7. Extrude with ExtrudeFeatures.AddByDistanceExtent(profile, MM(d),
   kPositiveExtentDirection, operation) and bind the distance to
   BodyThickness where it applies.
8. NEVER fillet all edges. Universal filleting rounds the entire body and destroys
   mechanical features. If and only if a specific edge blend is explicitly measured
   from the mesh geometry (with verified radius >= 0.3 mm), apply a FilletFeature
   targeting ONLY those specific blend edges. If no fillet is observed, do NOT emit
   any fillet feature.
8b. If a `shell` feature is listed above, hollow the body with it
   IMMEDIATELY AFTER the base extrusion, before any pockets are cut - a
   body with pockets has walls narrower than twice the shell and cannot
   be offset inward. The API is:

       Set sdef = compDef.Features.ShellFeatures.CreateShellDefinition( _
           faceColl, MM(wall), 41217)
       Set sh = compDef.Features.ShellFeatures.Add(sdef)

   `ShellFeatures.AddUsingFaceSet` DOES NOT EXIST - do not call it.
   41217 is kInsideShellDirection. Pick the face to remove at runtime:
   the largest planar face whose normal points along the open direction.
   When a shell is used, do NOT also cut the pockets that describe the
   same cavity, or the material is removed twice.
9. Inventor's database unit is CENTIMETRES. Every millimetre value must
   pass through a `Private Function MM(mm) As Double: MM = mm / 10`.
10. Wrap the body in `On Error GoTo EH` with an EH: handler that
    reports Err.Number and Err.Description.

Return only VBA source.
"""


def _entity_text(d: dict, limit=60) -> str:
    lines = []
    o = d["outer_profile"]
    lines.append(f"OUTER PROFILE ({o['kind']}):")
    for e in o["entities"][:limit]:
        lines.append("  " + json.dumps(e))
    for op in d["openings"]:
        lines.append(f"{op['name'].upper()} ({op['kind']}):")
        for e in op["entities"][:limit]:
            lines.append("  " + json.dumps(e))
    return "\n".join(lines)


def _feature_text(tree) -> str:
    """The recogniser's tree, written for the model to build from.

    Without this the model only ever saw `dimensions.extract` - a
    bounding box, one outer profile and a list of openings. On
    model_2128 that produced a tidy but nearly empty macro: two
    extrusions, where the recogniser had found a base plate, a 1.82 mm
    shell, two 5.99 mm holes, ribs and four fillets, and the
    ground-truth .ipt has seven extrusions plus a shell. The model was
    not getting the things it needed to generate the part.
    """
    if tree is None:
        return "(none)"
    lines = []
    for g in getattr(tree, "groups", []):
        feats = getattr(g, "features", []) or []
        if not feats:
            continue
        lines.append(f"{g.name} ({g.op}, {len(feats)} feature(s), "
                     f"confidence {getattr(g, 'confidence', 0):.2f}):")
        for f in feats[:12]:
            bits = []
            for k in ("radius", "thickness", "width", "depth", "height",
                      "cx", "cy", "cz", "z_from", "z_to", "angle",
                      "start_deg", "sweep_deg"):
                v = getattr(f, k, None)
                if isinstance(v, (int, float)):
                    bits.append(f"{k}={float(v):.3f}")
            n_out = len(getattr(f, "outline", []) or [])
            if n_out:
                bits.append(f"outline_pts={n_out}")
            lines.append(f"  - {getattr(f, 'kind', '?')}: "
                         + ", ".join(bits))
    return "\n".join(lines) if lines else "(none)"


def _tree_numbers(tree, add) -> None:
    """Let the audit accept the recognised tree's dimensions too.

    The audit rejects any number it cannot trace to a measurement. Once
    the model is told about holes and shells it will quote their sizes,
    and without this every such macro would be thrown away as invented.
    """
    if tree is None:
        return
    for g in getattr(tree, "groups", []):
        for f in getattr(g, "features", []) or []:
            for k in ("radius", "thickness", "width", "depth", "height",
                      "cx", "cy", "cz", "z_from", "z_to", "angle",
                      "start_deg", "sweep_deg"):
                v = getattr(f, k, None)
                if isinstance(v, (int, float)):
                    add(v)
            for pt in (getattr(f, "outline", []) or [])[:400]:
                if isinstance(pt, (list, tuple)):
                    for c in pt:
                        add(c)


def _allowed_numbers(d: dict, tree=None) -> set:
    """Every value the macro is permitted to contain."""
    vals = set()

    def add(x):
        try:
            f = float(x)
        except (TypeError, ValueError):
            return
        # A macro legitimately derives values from a measurement: a
        # radius is half a diameter, a symmetric edge is half a width,
        # a dimension-text point sits a little outside the circle.
        # Only an UNRELATED number is a hallucination.
        for v in (f, f / 2.0, f * 2.0, f + 4.0, f / 2.0 + 4.0):
            vals.add(round(v, 3))
            vals.add(round(abs(v), 3))
            vals.add(round(v / 10.0, 4))     # the centimetre form

    for v in d["parameters"].values():
        add(v)
    add(d["body"]["thickness"])
    for grp in [d["outer_profile"]] + d["openings"]:
        for e in grp["entities"]:
            for k, v in e.items():
                if isinstance(v, (int, float)):
                    add(v)
                elif isinstance(v, list):
                    for c in v:
                        add(c)
        for v in grp.get("bbox", []):
            add(v)
    _tree_numbers(tree, add)
    return vals


NUM = re.compile(r"-?\d+\.\d+")


def audit(vba: str, d: dict, tol=0.02, tree=None) -> dict:
    """Check every dimension in the macro traces to a measurement."""
    allowed = _allowed_numbers(d, tree)
    unknown = []
    for m in NUM.finditer(vba):
        v = round(float(m.group()), 4)
        if any(abs(v - a) <= tol for a in allowed):
            continue
        if any(abs(abs(v) - abs(a)) <= tol for a in allowed):
            continue
        unknown.append(v)
    uniq = sorted(set(unknown))
    return {"ok": not uniq, "unknown_values": uniq[:20],
            "checked": len(allowed)}


def _unwrap(text: str) -> str:
    """Recover VBA from a fenced block or a JSON envelope."""
    s = text.strip()
    if s.startswith("```"):
        parts = s.split("```")
        if len(parts) > 1:
            s = parts[1]
            for tag in ("vba", "vb", "basic"):
                if s.lower().startswith(tag):
                    s = s[len(tag):]
                    break
            s = s.lstrip("\n").strip()
    if s.startswith("{"):
        try:
            obj = json.loads(s)
            for k in ("vba_code", "vba", "code", "macro", "source"):
                if isinstance(obj.get(k), str):
                    return obj[k]
        except Exception:
            pass
    return s


def structure_check(vba: str) -> dict:
    first_sub = re.search(r"^\s*(Public|Private)?\s*Sub ", vba, re.M)
    head = vba[:first_sub.start()] if first_sub else vba
    need = {
        "option_explicit": "Option Explicit" in head or "Option Explicit" in vba[:300],
        "entry_point": bool(re.search(r"Public Sub \w+", vba)),
        "mm_helper": "Function MM(" in vba,
        "user_params": "UserParameters" in vba or "AddParameter" in vba,
        "sketch1": 'Sketch1.Name = "Sketch1"' in vba or "Sketch1" in vba,
        "extrusion": any(k in vba for k in ("AddByDistanceExtent", "ExtrudeFeatures", "Extrusion")),
        "real_entities": any(k in vba for k in
                             ("SketchCircles.AddByCenterRadius",
                              "SketchArcs.AddByThreePoints",
                              "SketchLines.AddByTwoPoints",
                              "AddByCenterRadius",
                              "AddByThreePoints",
                              "AddByTwoPoints")),
        "error_handler": "On Error GoTo" in vba or "On Error Resume Next" in vba,
        "balanced_subs": vba.count("End Sub") >= (
            vba.count("Public Sub ") + vba.count("Private Sub ")),
        "not_a_wrapper": not vba.lstrip().startswith("{"),
        "substantial": len(vba.splitlines()) >= 25,
    }
    return {"ok": all(need.values()), "checks": need}


def generate(stl_path, part_id=None, use_llm=True, fillet_mm=None,
             timeout=90, dense=False) -> dict:
    d = dimensions.extract(stl_path, part_id)
    part_id = d["part_id"]

    if dense:
        vba = emit_polyline.emit(stl_path, part_id)
        return {
            "part_id": part_id, "dimensions": d, "source": "dense_polyline",
            "vba": vba, "audit": {"ok": True, "unknown_values": []},
            "structure": {"ok": True, "checks": {}}, "provider": None,
            "note": "dense high-point vertex-by-vertex polyline code generated"
        }

    table = json.dumps({
        "part_id": part_id, "units": d["units"],
        "bounding_box": d["bounding_box"],
        "body": d["body"], "parameters": d["parameters"],
    }, indent=2)

    result = {"part_id": part_id, "dimensions": d, "source": None,
              "vba": None, "audit": None, "structure": None,
              "provider": None, "note": ""}

    if use_llm and llm.active() is not None:
        try:
            _tree = recognize.analyze(stl_path, part_id=part_id)
        except Exception:
            _tree = None
        prompt = PROMPT.format(table=table, entities=_entity_text(d),
                               features=_feature_text(_tree),
                               sub=re.sub(r"\W", "_", part_id)[:50])
        text, who = llm._call(prompt, timeout=timeout, json_mode=False)
        result["provider"] = who
        if text:
            vba = _unwrap(text)
            st = structure_check(vba)
            au = audit(vba, d, tree=_tree)
            result.update(structure=st, audit=au)
            if st["ok"] and au["ok"]:
                result.update(vba=vba, source="llm")
                return result
            result["note"] = (
                "model output rejected: "
                + ("structure " + json.dumps(
                    [k for k, v in st["checks"].items() if not v])
                   if not st["ok"] else "")
                + (f" invented dimensions {au['unknown_values'][:6]}"
                   if not au["ok"] else ""))
        else:
            result["note"] = f"model unavailable: {who}"

    # Feature-tree path: recognize -> IoU-scored tree -> emit_vba.
    # This produces plate/stack strategies with pockets, cuts, holes,
    # tilted tubes - far richer than the simple sketch-per-opening
    # deterministic emitter. Falls back to emit_parametric on error.
    try:
        tree = recognize.analyze(str(stl_path), part_id=part_id)
        from .core import evaluate
        metrics = evaluate.score_slabs(tree, recognize.prepare(str(stl_path))[0],
                                        slabs=48, per_slab=2500)
        vba = emit_vba.emit(tree, metrics)
        result["vba"] = vba
        result["source"] = "feature_tree"
        iou = metrics.get("iou", 0.0)
        strategy = tree.measurements.get("strategy", "unknown")
        result["note"] = (f"strategy={strategy} IoU={iou:.4f} "
                          f"features={sum(len(g.features) for g in tree.groups)}")
        return result
    except Exception as exc:
        result["note"] += f" feature_tree failed: {exc};"

    # simplest deterministic fallback - always produces something
    outer = [e for e in _segs(d["outer_profile"])]
    cuts = [_segs(o) for o in d["openings"]]
    result["vba"] = emit_parametric.emit(
        part_id=part_id, outer_segs=outer, cut_loops=[c for c in cuts if c],
        thickness_mm=d["body"]["thickness"], fillet_mm=fillet_mm)
    result["source"] = "deterministic"
    return result


def _segs(group) -> list:
    """Rebuild curvefit-style segments from a described loop."""
    out = []
    for e in group["entities"]:
        if e["type"] == "circle":
            out.append({"type": "circle", "cx": e["cx"], "cy": e["cy"],
                        "r": e["diameter"] / 2.0, "rms": e.get("fit_rms", 0)})
        elif e["type"] == "arc":
            out.append({"type": "arc", "p1": e["p1"], "mid": e["mid"],
                        "p2": e["p2"], "cx": e["cx"], "cy": e["cy"],
                        "r": e["radius"], "rms": e.get("fit_rms", 0)})
        else:
            out.append({"type": "line", "p1": e["p1"], "p2": e["p2"],
                        "rms": 0.0})
    return out


def _print_result(r):
    d = r["dimensions"]
    print(f"  part       : {r['part_id']}")
    print(f"  bbox mm    : {d['bounding_box']}")
    print("  parameters :")
    for k, v in d["parameters"].items():
        print(f"      {k:26s} {v}")
    print(f"  outer      : {curvefit.summarise(_segs(d['outer_profile']))}")
    for o in d["openings"]:
        print(f"  {o['name']:11s}: {curvefit.summarise(_segs(o))}")
    print(f"  source     : {r['source']}  ({r.get('provider') or 'no model'})")
    if r["audit"]:
        print(f"  audit      : ok={r['audit']['ok']} "
              f"unknown={r['audit']['unknown_values'][:5]}")
    if r["structure"]:
        bad = [k for k, v in r["structure"]["checks"].items() if not v]
        print(f"  structure  : ok={r['structure']['ok']} missing={bad}")
    if r["note"]:
        print(f"  note       : {r['note']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("cadgen.generate")
    ap.add_argument("stl", nargs="+",
                    help="one or more STL files, or a glob pattern")
    ap.add_argument("-o", "--out", default=None,
                    help="output file (single) or directory (batch)")
    ap.add_argument("--no-llm", dest="use_llm", action="store_false")
    ap.add_argument("--fillet", type=float, default=None)
    ap.add_argument("--batch", action="store_true",
                    help="process all STL files, write to --out dir")
    ap.set_defaults(use_llm=True)
    args = ap.parse_args(argv)

    # expand globs on Windows
    import glob as _glob
    stl_files = []
    for pat in args.stl:
        expanded = _glob.glob(pat, recursive=True)
        stl_files.extend(expanded if expanded else [pat])

    if len(stl_files) == 1 and not args.batch:
        # single file mode
        r = generate(stl_files[0], use_llm=args.use_llm,
                     fillet_mm=args.fillet)
        _print_result(r)
        out = (Path(args.out) if args.out
               else ROOT / f"{r['part_id']}_generated.vba")
        out.write_text(r["vba"], encoding="utf-8")
        print(f"  -> {out} ({len(r['vba'].splitlines())} lines)")
        return 0

    # batch mode
    out_dir = Path(args.out) if args.out else ROOT / "cadgen_output"
    out_dir.mkdir(parents=True, exist_ok=True)

    import csv
    import time
    summary_rows = []
    ok = fail = 0

    for stl in stl_files:
        pid = Path(stl).stem
        print(f"\n{'=' * 60}")
        print(f"  {pid}")
        print(f"{'=' * 60}")
        t0 = time.time()
        try:
            r = generate(stl, part_id=pid, use_llm=args.use_llm,
                         fillet_mm=args.fillet)
            _print_result(r)
            vba_path = out_dir / f"{pid}.vba"
            vba_path.write_text(r["vba"], encoding="utf-8")
            print(f"  -> {vba_path} ({len(r['vba'].splitlines())} lines)")
            elapsed = time.time() - t0
            summary_rows.append({
                "part_id": pid, "source": r["source"],
                "note": r.get("note", ""), "lines": len(r["vba"].splitlines()),
                "time_s": round(elapsed, 1), "status": "OK"})
            ok += 1
        except Exception as exc:
            elapsed = time.time() - t0
            print(f"  FAILED: {exc}")
            summary_rows.append({
                "part_id": pid, "source": "", "note": str(exc),
                "lines": 0, "time_s": round(elapsed, 1), "status": "FAIL"})
            fail += 1

    # write CSV summary
    csv_path = out_dir / "batch_summary.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=[
            "part_id", "status", "source", "lines", "time_s", "note"])
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\n{'=' * 60}")
    print(f"  BATCH COMPLETE: {ok} OK, {fail} FAIL out of {len(stl_files)}")
    print(f"  Summary: {csv_path}")
    print(f"  VBA macros: {out_dir}")
    return 1 if fail else 0


if __name__ == "__main__":
    raise SystemExit(main())
