"""
assist.py
====================================================================
Use the corpus (and optionally an LLM) to improve a new part.

The contract is the same one that governs the rest of this system:
NOTHING IS ACCEPTED UNLESS IT SCORES BETTER. Retrieval and the model
both only ever produce a *proposal*; deterministic code applies it and
measures the result, and the better tree wins. A confident wrong
suggestion therefore costs a few seconds, not a wrong answer.

Order of preference:

  1. what the geometry engine produced on its own
  2. the alternative strategy, if the neighbours favour it
  3. the LLM's plan, if a provider is configured

Every step is measured against the same scan.
"""

from __future__ import annotations

import time

from . import retrieve, llm
from .core import recognize, evaluate, emit_vba


_INDEX = None
_INDEX_BUILT_AT = 0.0
_INDEX_TTL = 300.0


def index(corpus_dir=None, force=False):
    """Cached corpus index; rebuilt occasionally as the corpus grows."""
    global _INDEX, _INDEX_BUILT_AT
    now = time.time()
    if force or _INDEX is None or (now - _INDEX_BUILT_AT) > _INDEX_TTL:
        _INDEX = retrieve.build(corpus_dir)
        _INDEX_BUILT_AT = now
    return _INDEX


def _score(tree, mesh):
    m = evaluate.score_slabs(tree, mesh)
    return float(m.get("iou") or 0.0), m


def assist(stl_path, part_id=None, mesh=None, use_llm=True,
           corpus_dir=None, min_gain=0.01, weak_iou=0.90) -> dict:
    """Recognise, consult the corpus, and keep whichever tree scores best."""
    if mesh is None:
        mesh, _axis, _frac, _T = recognize.prepare(stl_path)

    t0 = time.time()
    base = recognize.analyze(stl_path, part_id=part_id, mesh=mesh)
    base_iou, base_metrics = _score(base, mesh)

    idx = index(corpus_dir)
    sig = retrieve.signature(base.to_dict())
    neighbours = idx.query(sig, k=6, min_iou=0.95) if len(idx) else []
    rec = retrieve.recipe(neighbours)

    best, best_iou, best_metrics = base, base_iou, base_metrics
    chosen = "engine"
    tried = [{"source": "engine", "strategy":
              base.measurements.get("strategy"), "iou": round(base_iou, 5)}]

    # candidate strategies worth testing, cheapest signal first
    wanted: list[str] = []
    current = base.measurements.get("strategy")
    if rec.get("strategy") and rec["strategy"] != current:
        wanted.append(rec["strategy"])

    # A poor score is evidence in its own right. The recogniser picks
    # between strategies with a deliberate bias toward the readable
    # parametric tree, so on a part that scored badly the alternative is
    # worth measuring even when the corpus agrees with what was chosen -
    # otherwise nothing is ever tried on exactly the parts that need it.
    if base_iou < weak_iou:
        other = "stack" if current == "plate" else "plate"
        if other not in wanted:
            wanted.append(other)

    plan_info = None
    if use_llm and llm.active() is not None:
        plan_info = llm.plan(base.to_dict(), base_metrics, neighbours, rec)
        p = (plan_info or {}).get("plan") or {}
        s = p.get("strategy")
        if s and s not in wanted and s != base.measurements.get("strategy"):
            wanted.append(s)

    for strat in wanted:
        try:
            cand = recognize.analyze(stl_path, part_id=part_id, mesh=mesh,
                                     force_strategy=strat)
            iou, met = _score(cand, mesh)
        except Exception as exc:
            tried.append({"source": "proposal", "strategy": strat,
                          "error": f"{type(exc).__name__}: {exc}"})
            continue
        tried.append({"source": "proposal", "strategy": strat,
                      "iou": round(iou, 5)})
        if iou > best_iou + min_gain:
            best, best_iou, best_metrics = cand, iou, met
            chosen = f"proposal:{strat}"

    verdict = evaluate.verdict(best_metrics, best)
    return {
        "part_id": best.part_id,
        "chosen": chosen,
        "tried": tried,
        "gain": round(best_iou - base_iou, 5),
        "verdict": verdict,
        "metrics": best_metrics,
        "confidence": best.confidence,
        "tree": best.to_dict(),
        "vba": emit_vba.emit(best, best_metrics),
        "neighbours": neighbours,
        "recipe": rec,
        "llm": ({"provider": plan_info.get("provider"),
                 "plan": plan_info.get("plan")} if plan_info else
                {"provider": None, "plan": None}),
        "corpus_size": len(idx),
        "elapsed_s": round(time.time() - t0, 2),
    }
