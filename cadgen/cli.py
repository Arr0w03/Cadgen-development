"""
cli.py
====================================================================
    python -m cadgen.cli part.stl -o out/
    python -m cadgen.cli "automated_output/*.stl" --batch -o corpus/ -j 8

Single mode writes the tree, the macro and the validation report.
Batch mode writes those per part plus a summary CSV, so the accuracy
distribution over the whole set is visible rather than assumed.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures import TimeoutError as FuturesTimeout
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import trimesh

from .core import recognize, evaluate, emit_vba


def run_one(stl_path: str, outdir: Path, samples: int = 60000,
            plugins: bool = True) -> dict:
    stl_path = str(stl_path)
    part_id = Path(stl_path).stem

    from .core.agentic_reconstructor import AgenticReconstructor
    recon = AgenticReconstructor(target_iou=0.95, max_passes=2)
    res = recon.reconstruct(stl_path, part_id=part_id)
    tree = res["tree_obj"]
    metrics = res["metrics"]
    v = res["verdict"]
    vba = res["vba"]
    checks = res.get("checks", [])

    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / f"{part_id}.tree.json").write_text(tree.to_json(), encoding="utf-8")
    (outdir / f"{part_id}.vba").write_text(vba, encoding="utf-8")
    (outdir / f"{part_id}.validation.json").write_text(
        json.dumps({
            "part_id": part_id,
            "strategy": res.get("strategy"),
            "verdict": v,
            "metrics": metrics,
            "confidence": tree.confidence,
            "checks": checks,
            "groups": [{"name": g.name, "op": g.op,
                        "confidence": g.confidence,
                        "features": len(g.features)}
                       for g in tree.groups]
        }, indent=2),
        encoding="utf-8")

    return {
        "file": stl_path,
        "part_id": part_id,
        "strategy": res.get("strategy"),
        "verdict": v,
        "iou": metrics.get("iou"),
        "iou_stderr": metrics.get("iou_stderr"),
        "confidence": round(tree.confidence, 3),
        "groups": len(tree.groups),
        "features": len(tree.features),
        "watertight": metrics.get("watertight"),
        "summary": tree.summary(),
    }


def _worker(args):  # noqa: D401  (signature is positional for the pool)
    stl, outdir, samples, plugins = args
    part_id = Path(stl).stem
    try:
        return run_one(stl, Path(outdir), samples, plugins)
    except Exception as exc:
        msg = f"{type(exc).__name__}: {exc}"
        # Record the failure on disk. Without a marker a part that
        # always raises is invisible to --resume, so every restart
        # retries it and the run never gets past it. One STL in this
        # corpus raises "unable to recover polygon!" every single time.
        try:
            d = Path(outdir)
            d.mkdir(parents=True, exist_ok=True)
            (d / f"{part_id}.validation.json").write_text(
                json.dumps({"part_id": part_id, "verdict": "ERROR",
                            "error": msg, "metrics": {}, "confidence": 0,
                            "groups": []}, indent=2), encoding="utf-8")
        except Exception:
            pass
        return {"file": stl, "part_id": part_id, "verdict": "ERROR",
                "iou": None, "confidence": 0, "groups": 0, "features": 0,
                "error": msg}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("cadgen")
    ap.add_argument("input", help="STL path, or a glob with --batch")
    ap.add_argument("-o", "--outdir", default="cadgen_output")
    ap.add_argument("--batch", action="store_true")
    # Default to half the cores, not all-but-one. Each worker holds a
    # mesh and its section geometry; on an 8 GB machine six workers ran
    # the box out of memory and the OS killed one mid-run.
    ap.add_argument("-j", "--jobs", type=int,
                    default=max(1, (os.cpu_count() or 2) // 2))
    ap.add_argument("--samples", type=int, default=60000)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--stall", type=int, default=240,
                    help="seconds with NO part finishing before the parts in "
                         "flight are treated as stuck, marked, and skipped")
    # MEASURE BEFORE TUNING THIS. Recycling costs a full process spawn
    # plus ~4s of re-importing numpy/trimesh/shapely/scipy, and on
    # Windows (spawn, not fork) that is paid in full every time. On this
    # corpus, over identical 240s runs at 2 workers:
    #
    #     --recycle 3      1.5 parts/min
    #     --recycle 200   19.8 parts/min      13x faster
    #
    # The guard against memory growth was costing more than the growth
    # it prevented; hours were spent blaming RAM for its overhead. Keep
    # it high unless a part is genuinely leaking.
    ap.add_argument("--recycle", type=int, default=400,
                    help="restart a worker after this many parts. High by "
                         "default: each restart re-imports the scientific "
                         "stack (~4s) and that dominates. Lower it only if "
                         "worker memory is actually observed to grow.")
    ap.add_argument("--no-resume", dest="resume", action="store_false",
                    help="reprocess parts that already have outputs")
    ap.add_argument("--fast", dest="plugins", action="store_false",
                    help="skip the advisory recognisers (shell, boss, rib, "
                         "fillet, draft). Roughly halves the work per part; "
                         "the geometry and its score are unaffected, but the "
                         "wall-thickness and draft hints used by retrieval "
                         "are not produced.")
    ap.set_defaults(resume=True, plugins=True)
    args = ap.parse_args(argv)

    outdir = Path(args.outdir)

    if not args.batch:
        try:
            r = run_one(args.input, outdir, args.samples, args.plugins)
        except Exception as exc:
            print(f"FAILED {args.input}: {exc}", file=sys.stderr)
            traceback.print_exc()
            return 2
        print()
        print(f"  part       : {r['part_id']}")
        print(f"  groups     : {r['groups']}   features: {r['features']}")
        print(f"  confidence : {r['confidence']}")
        print(f"  IoU        : {r['iou']} +- {r['iou_stderr']}")
        print(f"  watertight : {r['watertight']}")
        print(f"  verdict    : {r['verdict']}")
        print(f"  -> {outdir / (r['part_id'] + '.vba')}")
        return 0 if r["verdict"] == "PASS" else 1

    files = sorted(glob.glob(args.input, recursive=True))
    if args.limit:
        files = files[:args.limit]
    if not files:
        print(f"no files matched {args.input}", file=sys.stderr)
        return 2

    outdir.mkdir(parents=True, exist_ok=True)

    # Resume: a finished part already has its outputs on disk. Skipping
    # them makes a rerun after a crash cheap instead of starting over.
    if args.resume:
        done = {p.name[:-len(".validation.json")]
                for p in outdir.glob("*.validation.json")}
        before = len(files)
        files = [f for f in files if Path(f).stem not in done]
        if before != len(files):
            print(f"  resuming: {before - len(files)} already done, "
                  f"{len(files)} to go")
    if not files:
        print("  nothing to do")
        return 0

    rows, counts = [], {}
    pending = list(files)
    total = len(pending)
    attempts: dict[str, int] = {}

    # A worker can be killed outright - the OS will do it under memory
    # pressure, and one dead worker poisons the whole pool. Rather than
    # lose the run, rebuild the pool and carry on with whatever is left.
    while pending:
        batch = list(pending)
        try:
            with ProcessPoolExecutor(max_workers=args.jobs,
                                     max_tasks_per_child=args.recycle) as ex:
                futs = {ex.submit(_worker, (f, str(outdir), args.samples, args.plugins)): f
                        for f in batch}
                # STALL WATCHDOG. A worker can wedge on a pathological
                # mesh and never return; as_completed then waits for it
                # forever while the other workers idle, and the run
                # simply stops - alive, busy-looking, producing nothing.
                # A timeout turns that into a handled event.
                try:
                    for fut in as_completed(futs, timeout=args.stall):
                        f = futs[fut]
                        r = fut.result()
                        pending.remove(f)
                        rows.append(r)
                        counts[r["verdict"]] = counts.get(r["verdict"], 0) + 1
                        n = total - len(pending)
                        print(f"[{n}/{total}] {r['verdict']:5s} "
                              f"IoU={r['iou']} conf={r['confidence']} "
                              f"{r['part_id']}", flush=True)
                except FuturesTimeout:
                    # Nothing finished for args.stall seconds. Whatever
                    # was in flight is the suspect set; mark it so the
                    # run can get past it, and carry on.
                    stuck = [f for fut, f in futs.items()
                             if not fut.done() and f in pending]
                    stuck = stuck[:max(1, args.jobs)]
                    for f in stuck:
                        pid = Path(f).stem
                        pending.remove(f)
                        rows.append({"file": f, "part_id": pid,
                                     "verdict": "ERROR", "iou": None,
                                     "confidence": 0, "groups": 0,
                                     "features": 0,
                                     "error": f"timeout after {args.stall}s"})
                        counts["ERROR"] = counts.get("ERROR", 0) + 1
                        try:
                            (outdir / f"{pid}.validation.json").write_text(
                                json.dumps({"part_id": pid,
                                            "verdict": "ERROR",
                                            "error": f"timeout {args.stall}s",
                                            "metrics": {}, "confidence": 0,
                                            "groups": []}, indent=2),
                                encoding="utf-8")
                        except Exception:
                            pass
                        print(f"  TIMEOUT {pid} (>{args.stall}s)", flush=True)
                    ex.shutdown(wait=False, cancel_futures=True)
        except BrokenProcessPool:
            # whatever did not finish is still pending; blame the ones
            # that have now been tried too often and move past them
            stuck = [f for f in pending if attempts.get(f, 0) >= 1]
            for f in stuck:
                pending.remove(f)
                rows.append({"file": f, "part_id": Path(f).stem,
                             "verdict": "ERROR", "iou": None, "confidence": 0,
                             "groups": 0, "features": 0,
                             "error": "worker killed (out of memory?)"})
                counts["ERROR"] = counts.get("ERROR", 0) + 1
                print(f"  SKIP {Path(f).stem}: worker died twice", flush=True)
            for f in pending:
                attempts[f] = attempts.get(f, 0) + 1
            if not stuck:
                print(f"  pool died with {len(pending)} left; "
                      f"restarting with fewer workers", flush=True)
                args.jobs = max(1, args.jobs // 2)

    outdir.mkdir(parents=True, exist_ok=True)
    summary = outdir / "batch_summary.csv"
    fields = ["file", "part_id", "verdict", "iou", "iou_stderr", "confidence",
              "groups", "features", "watertight", "summary", "error"]
    with summary.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    ious = sorted(r["iou"] for r in rows if r.get("iou") is not None)
    print()
    print(f"  files   : {len(rows)}")
    for k in ("PASS", "WARN", "FAIL", "ERROR"):
        print(f"  {k:7s} : {counts.get(k, 0)}")
    if ious:
        print(f"  median IoU : {ious[len(ious) // 2]:.4f}")
        print(f"  min / max  : {ious[0]:.4f} / {ious[-1]:.4f}")
    print(f"  summary : {summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
