"""
measure_assist.py
====================================================================
Does the corpus actually earn its keep?

Takes parts the recogniser did badly on, runs each through assist, and
reports how often the result BEATS what the engine produced alone.

Two conditions are measured separately so their contributions do not
get confused:

    retrieval   nearest neighbours + consensus recipe, no model
    +llm        the same, plus a plan from the configured provider

The LLM only earns credit if it proposes something retrieval did not,
and that something measures better. Agreement with the engine is not
value - it is a no-op that cost a network round trip.

    python -m cadgen.measure_assist --n 20 --verdict FAIL
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path

from . import assist, llm
from .core import recognize, evaluate

ROOT = Path(__file__).resolve().parent.parent


def sample(corpus: Path, verdicts, n, seed=0):
    rows = []
    for vf in sorted(corpus.glob("*.validation.json")):
        try:
            v = json.loads(vf.read_text(encoding="utf-8"))
        except Exception:
            continue
        if v.get("verdict") in verdicts:
            iou = (v.get("metrics") or {}).get("iou")
            rows.append((v.get("part_id"), iou))
    random.Random(seed).shuffle(rows)
    return rows[:n]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("cadgen.measure_assist")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--verdict", default="FAIL,WARN")
    ap.add_argument("--corpus", default="cadgen_corpus")
    ap.add_argument("--stl-dir", default="automated_output")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    corpus = ROOT / args.corpus
    stl_dir = ROOT / args.stl_dir
    verdicts = set(args.verdict.split(","))

    picks = sample(corpus, verdicts, args.n, args.seed)
    idx = assist.index()
    prov = llm.active()
    print(f"  corpus exemplars : {len(idx)}")
    print(f"  provider         : {(prov or {}).get('name')} "
          f"{llm.model_for(prov) if prov else ''}")
    print(f"  sample           : {len(picks)} parts ({args.verdict})\n")

    stats = {"retrieval": {"better": 0, "same": 0, "worse": 0, "gain": 0.0},
             "llm": {"better": 0, "same": 0, "worse": 0, "gain": 0.0}}
    llm_agree = llm_ran = 0
    t0 = time.time()

    print(f"{'part':28s} {'base':>7s} {'retr':>7s} {'+llm':>7s}  note")
    for pid, base_iou in picks:
        stl = stl_dir / f"{pid}.stl"
        if not stl.is_file():
            continue
        try:
            mesh, *_ = recognize.prepare(stl)
            r_no = assist.assist(str(stl), part_id=pid, mesh=mesh,
                                 use_llm=False)
            r_yes = assist.assist(str(stl), part_id=pid, mesh=mesh,
                                  use_llm=True)
        except Exception as exc:
            print(f"{pid:28s} ERROR {type(exc).__name__}: {exc}")
            continue

        b = float(base_iou or 0)
        a1 = float(r_no["metrics"].get("iou") or 0)
        a2 = float(r_yes["metrics"].get("iou") or 0)
        for key, val in (("retrieval", a1), ("llm", a2)):
            d = val - b
            stats[key]["gain"] += d
            if d > 0.005:
                stats[key]["better"] += 1
            elif d < -0.005:
                stats[key]["worse"] += 1
            else:
                stats[key]["same"] += 1

        note = r_yes.get("chosen", "")
        plan = (r_yes.get("llm") or {}).get("plan") or {}
        if plan:
            llm_ran += 1
            # did the model name the strategy that actually measured best?
            tried = {t.get("strategy"): t.get("iou")
                     for t in r_yes.get("tried", []) if t.get("iou") is not None}
            if tried:
                best = max(tried, key=tried.get)
                if plan.get("strategy") == best:
                    llm_agree += 1
        print(f"{pid:28s} {b:7.4f} {a1:7.4f} {a2:7.4f}  {note}")

    n = max(len(picks), 1)
    print(f"\n  elapsed {time.time()-t0:.0f}s")
    for key in ("retrieval", "llm"):
        s = stats[key]
        print(f"  {key:10s} better {s['better']:3d}  same {s['same']:3d}  "
              f"worse {s['worse']:3d}   mean gain {s['gain']/n:+.4f}")
    if llm_ran:
        print(f"  llm named the measured-best strategy "
              f"{llm_agree}/{llm_ran}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
