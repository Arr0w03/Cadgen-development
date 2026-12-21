"""
retry_errors.py
====================================================================
Re-run only the parts marked ERROR.

Most of those markers are not real failures. The stall watchdog blames
everything that was in flight when the pool went quiet, and the pool
was going quiet because of worker-recycling overhead, not because of
the parts. Four such "timeouts" were isolated by hand and every one
finished in under ten seconds.

    python -m cadgen.retry_errors                 # retry all ERROR parts
    python -m cadgen.retry_errors --dry-run

Genuine failures re-fail and keep their marker, so this is safe to run
repeatedly.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .cli import run_one

ROOT = Path(__file__).resolve().parent.parent


def error_parts(corpus: Path) -> list[dict]:
    out = []
    for vf in sorted(corpus.glob("*.validation.json")):
        try:
            v = json.loads(vf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if v.get("verdict") == "ERROR":
            out.append({"part_id": v.get("part_id") or vf.name.split(".")[0],
                        "error": v.get("error", "")})
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("cadgen.retry_errors")
    ap.add_argument("-o", "--outdir", default="cadgen_corpus")
    ap.add_argument("--stl-dir", default="automated_output")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    corpus = Path(args.outdir)
    if not corpus.is_absolute():
        corpus = ROOT / corpus
    stl_dir = Path(args.stl_dir)
    if not stl_dir.is_absolute():
        stl_dir = ROOT / stl_dir

    bad = error_parts(corpus)
    print(f"  {len(bad)} parts marked ERROR")
    if args.dry_run:
        for b in bad:
            print(f"    {b['part_id']:28s} {b['error'][:60]}")
        return 0
    if not bad:
        return 0

    fixed = still = missing = 0
    for i, b in enumerate(bad, 1):
        stl = stl_dir / f"{b['part_id']}.stl"
        if not stl.is_file():
            missing += 1
            continue
        try:
            r = run_one(str(stl), corpus)
            fixed += 1
            print(f"[{i}/{len(bad)}] {r['verdict']:5s} IoU={r['iou']} "
                  f"{r['part_id']}", flush=True)
        except Exception as exc:
            still += 1
            print(f"[{i}/{len(bad)}] STILL FAILS {b['part_id']}: "
                  f"{type(exc).__name__}: {exc}", flush=True)

    print(f"\n  recovered {fixed}, still failing {still}, missing STL {missing}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
