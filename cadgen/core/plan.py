"""
plan.py
====================================================================
Ask a model for a RECONSTRUCTION PLAN when every strategy scores badly.

THE DIVISION OF LABOUR, AND WHY IT IS THIS WAY

The model never supplies a number. Every dimension in the result is
measured from the mesh, exactly as before. What it is asked for is the
one thing measurement cannot give: which decomposition to attempt.

That boundary is not a stylistic preference, it is what the evidence
supports. The accuracy problems fixed in this pipeline were a circle
fitted through a polygon's corners (55.8% -> 0.64% volume error), holes
drilled upward into empty space, a fillet cap that discarded fillets, a
base profile that over-filled 11.7x, and three frame mismatches. A
language model would have caught none of them - they were found by
building the part in Inventor and comparing volumes. Where a model DID
measurably help was organising already-measured features into a readable
history: given the recogniser's tree it produced seven named features
where it had produced two.

So it proposes; the scorer disposes. A plan is executed with the normal
fitting code and kept ONLY if it beats what we already had, which means
this can raise a part's score and can never lower it.

WHY ONLY UNDER 0.8

`analyze` already builds every strategy and keeps the best-scoring one,
and measurement beats guessing whenever both are available. A proposal
is worth asking for only where choosing better among the existing
strategies cannot help - the parts where all of them score badly - which
is about a third of the corpus. It also keeps the cost proportionate: a
call is 1-6 s, against 5-30 s for the analysis itself.
"""

from __future__ import annotations

import json
import os

import numpy as np


#: A plan is only asked for when the best strategy is below this.
DEFAULT_THRESHOLD = 0.80

#: How many candidate plans to ask for, and to execute.
MAX_PLANS = 3


def enabled() -> bool:
    """Enabled if CADGEN_LLM_PLAN=1 or if an LLM key is configured and not explicitly disabled."""
    v = os.environ.get("CADGEN_LLM_PLAN", "")
    if v in ("0", "false", "no"):
        return False
    if v in ("1", "true", "yes"):
        return True
    from .. import llm
    return llm.active() is not None


# --------------------------------------------------------------------
# what the model is told
# --------------------------------------------------------------------

def facts_for(mesh, ious=None) -> dict:
    """Measured facts about the part, for the model to reason over.

    Everything here is measured. The model gets no free numbers: it sees
    what the part IS and what the existing strategies scored, and picks
    an approach.
    """
    from . import prismatic, revolve, sheet

    ext = np.asarray(mesh.extents, dtype=float)
    vol = float(mesh.volume)
    area = float(mesh.area)
    f = {
        "extents_mm": [round(float(v), 2) for v in ext],
        "volume_mm3": round(vol, 2),
        "surface_area_mm2": round(area, 2),
        "solidity": round(vol / float(np.prod(ext)), 4) if np.prod(ext) else 0,
        "wall_2V_over_A_mm": round(2 * vol / area, 3) if area else 0,
        "watertight": bool(mesh.is_watertight),
        "strategy_scores": {k: round(float(v), 4)
                            for k, v in (ious or {}).items()
                            if isinstance(v, (int, float))},
    }
    try:
        f["is_thin_walled"] = bool(sheet.is_sheet(mesh))
    except Exception:
        pass
    try:
        ax, constancy, per_axis = prismatic.best_extrude_axis(mesh)
        f["section_constancy_per_axis"] = {
            "XYZ"[k]: round(float(v), 4) for k, v in per_axis.items()}
        f["most_constant_axis"] = "XYZ"[ax]
    except Exception:
        pass
    try:
        f["rotational_symmetry_per_axis"] = {
            "XYZ"[a]: round(float(revolve._rotational_symmetry(mesh, a)), 3)
            for a in (0, 1, 2)}
    except Exception:
        pass
    return f


PROMPT = """You are choosing how to reverse-engineer a scanned part into
an Autodesk Inventor feature history. Every dimension is measured from
the mesh by the pipeline - you supply NO numbers, only the approach.

MEASURED FACTS

{facts}

The strategies already tried scored badly (best is below {threshold}),
so picking differently among them is unlikely to help by itself. Propose
up to {k} plans, best first, that the pipeline should FIT and SCORE.

A plan is an object:

  "strategy"  one of:
      "plate"           one slab, then holes/slots/pockets cut through it
      "base_plus_cuts"  one profile extruded along an axis, then bosses
                        added and cuts removed where the section differs
      "revolve"         a profile turned about an axis (shafts, discs)
      "sheet"           a thin wall: mid-surface lofted, then thickened
      "multibody"       several disconnected solids, each done separately
  "axis"        "X", "Y" or "Z" - the extrude/revolve axis to use
  "base_mode"   base_plus_cuts only: "max" (fullest section) or
                "medoid" (the section most like all the others - right
                when one station cuts through a big local feature)
  "reason"      one short sentence

Guidance from 40 ground-truth Inventor trees: real parts are
overwhelmingly EXTRUSIONS (194 of ~460 features) plus patterns and
fillets. Loft appears 11 times and Thicken 4, so prefer an extrusion
story unless the facts clearly say otherwise. A high
section_constancy on an axis favours base_plus_cuts along it; high
rotational_symmetry favours revolve; is_thin_walled with low solidity
favours sheet.

Return ONLY a JSON array of plan objects. No prose, no code fence.
"""


def propose(facts: dict, threshold=DEFAULT_THRESHOLD, k=MAX_PLANS,
            timeout=45):
    """Ask for candidate plans. Returns (plans, provider_note)."""
    from .. import llm
    if llm.active() is None:
        return [], "no provider configured"
    prompt = PROMPT.format(facts=json.dumps(facts, indent=2),
                           threshold=threshold, k=k)
    text, who = llm._call(prompt, timeout=timeout, json_mode=True)
    if not text:
        return [], who
    raw = text.strip()
    if raw.startswith("```"):
        raw = raw.split("```")[1]
        raw = raw.split("\n", 1)[1] if "\n" in raw else raw
    try:
        data = json.loads(raw)
    except Exception:
        # a model that wraps the array in an object is still usable
        try:
            start, end = raw.index("["), raw.rindex("]") + 1
            data = json.loads(raw[start:end])
        except Exception:
            return [], f"{who} (unparseable)"
    if isinstance(data, dict):
        data = data.get("plans") or data.get("results") or []
    if not isinstance(data, list):
        return [], f"{who} (not a list)"
    return [p for p in data if isinstance(p, dict)][:k], who


# --------------------------------------------------------------------
# executing a plan - all numbers still come from the mesh
# --------------------------------------------------------------------

def execute(plan: dict, stl_path, part_id, mesh):
    """Fit `plan` with the normal recognisers. Returns a Tree or None.

    Nothing here trusts the model with geometry: it selects which fitting
    routine to run and on which axis, and the routine measures the part
    exactly as it would have anyway.
    """
    from . import recognize, prismatic, revolve, sheet

    strat = str(plan.get("strategy", "")).strip().lower()
    ax_name = str(plan.get("axis", "")).strip().upper()
    axis = "XYZ".index(ax_name) if ax_name in ("X", "Y", "Z") else None

    if strat in ("revolve", "revolved"):
        try:
            from . import revolved_engine
            t = revolved_engine.build_revolved_tree(stl_path, part_id, mesh=mesh)
            if t is not None:
                return t
        except Exception:
            pass
        t = revolve.build_revolve_tree(stl_path, part_id, mesh=mesh)
        return t

    if strat in ("relief", "relief_2d", "relief2d"):
        try:
            from . import relief2d
            t = relief2d.build_relief2d_tree(stl_path, part_id, mesh=mesh)
            if t is not None:
                return t
        except Exception:
            pass

    if strat in ("semantic_prismatic", "prismatic_engine"):
        try:
            from . import prismatic_engine
            t = prismatic_engine.build_semantic_prismatic_tree(stl_path, part_id, mesh=mesh)
            if t is not None:
                return t
        except Exception:
            pass

    if strat == "sheet":
        # Honour the same gate analyse does. The sheet strategy SCORES
        # and does not BUILD: measured in a live Inventor, model_3020
        # scores 0.865 and builds 1 of its 52 features, because
        # ThickenFeatures rejects the lofted mid-surface at every wall
        # down to 0.1 mm. Letting a plan slip past that gate would buy a
        # better number and hand back a part nobody can open - which is
        # exactly the trade this whole exercise is meant to avoid.
        if os.environ.get("CADGEN_ENABLE_SHEET", "") in ("", "0"):
            return None
        return sheet.build_sheet_tree(stl_path, part_id, mesh=mesh,
                                      axis=axis, n_stations=25)

    if strat == "base_plus_cuts":
        mode = str(plan.get("base_mode", "auto")).strip().lower()
        if mode not in ("max", "medoid", "auto"):
            mode = "auto"
        if axis is None:
            return prismatic.build_layered_tree(stl_path, part_id,
                                                base_mode=mode)
        mz = prismatic._reorient_to_z(mesh, axis)
        T = recognize.canonical_transform(axis)
        return prismatic.build_layered_tree(
            stl_path, part_id, mesh_z=mz, axis=axis, T=T, base_mode=mode)

    if strat in ("plate", "multibody"):
        # Both are analyse's own paths; re-running it on the requested
        # axis is the honest way to fit them.
        if axis is None:
            return recognize.analyze(stl_path, part_id=part_id,
                                     force_strategy="plate", plugins=False)
        m2 = prismatic._reorient_to_z(mesh, axis)
        return recognize.analyze(stl_path, part_id=part_id, mesh=m2,
                                 force_strategy="plate", plugins=False)

    if strat in ("solid_loft", "loft"):
        from . import loft_engine
        return loft_engine.build_solid_loft_tree(stl_path, part_id, mesh=mesh, axis=axis if axis is not None else 2)

    if strat == "feature_graph":
        from . import feature_recognizer, feature_planner
        fg = feature_recognizer.recognize_feature_graph(mesh, part_id, stl_path)
        planned = feature_planner.plan(fg, mesh=mesh)
        return planned.to_ir_tree()

    return None


def _vol_err(sc):
    v_r = float(sc.get("recon_volume_mm3") or 0.0)
    v_m = float(sc.get("mesh_volume_mm3") or 0.0)
    return abs(v_r - v_m) / v_m if v_m > 0 else 9.0


def _score(tree, stl_path, mesh):
    """Score exactly as analyse will score it afterwards.

    `mesh` must be the RAW mesh: mesh_for_tree re-derives a re-orienting
    strategy's frame from the file, so handing it an already-turned mesh
    measures a different orientation than the one that will be reported.
    """
    from . import evaluate
    m = evaluate.mesh_for_tree(tree, stl_path, mesh=mesh)
    s = evaluate.score_slabs(tree, m, slabs=48, per_slab=2500)
    return s.get("iou", 0.0), s


def improve(current, current_iou, stl_path, part_id, mesh, ious=None,
            threshold=DEFAULT_THRESHOLD, timeout=45):
    """Try model-proposed plans; return a BETTER tree or None.

    Never returns something worse: each plan is fitted and scored the
    same way every other candidate is, and only a strict improvement is
    handed back.
    """
    if current_iou >= threshold or not enabled():
        return None, None

    # Fit and score against the RAW mesh, not analyse's prepared one.
    #
    # prepare() has already turned the part so its thickness axis is Z.
    # A strategy that re-orients itself - sheet, base_plus_cuts - then
    # records an axis relative to THAT frame, while evaluate.mesh_for_tree
    # re-derives the frame from the STL on disk. Measured here: a sheet
    # plan for model_3020 scored 0.862 inside this function and 0.023
    # when re-scored afterwards, and would have REPLACED a 0.576 stack
    # with something far worse. Same failure as the sheet, plate and
    # base_plus_cuts frame bugs already recorded - if a strategy
    # re-orients, it has to be fitted from the file it will be re-scored
    # against.
    try:
        import trimesh
        raw = trimesh.load(str(stl_path), process=True)
    except Exception:
        raw = mesh
    try:
        facts = facts_for(raw, ious)
    except Exception:
        return None, None
    plans, who = propose(facts, threshold=threshold, timeout=timeout)
    if not plans:
        return None, {"provider": who, "plans": 0}

    # What the CURRENT tree gets the volume to, so a plan cannot trade a
    # better IoU for a worse solid. IoU cancels missing material against
    # excess; volume does not. Measured: model_3020's accepted plan
    # raised IoU 0.576 -> 0.665 and made the BUILD worse, 4.6% -> 15.8%
    # volume error, because its reconstruction is 16% over. This is the
    # same guard the strategy gate already applies.
    try:
        cur_verr = _vol_err(_score(current, stl_path, mesh)[1])
    except Exception:
        cur_verr = 9.0
    verr_cap = max(0.075, cur_verr)

    best, best_iou, best_plan = None, current_iou, None
    tried = []
    for p in plans:
        try:
            t = execute(p, stl_path, part_id, raw)
            if t is None:
                tried.append({**p, "iou": None, "note": "not fitted"})
                continue
            iou, sc = _score(t, stl_path, raw)
            verr = _vol_err(sc)
            tried.append({**p, "iou": round(float(iou), 4),
                          "vol_err": round(float(verr), 4)})
            if iou > best_iou + 1e-6 and verr <= verr_cap:
                best, best_iou, best_plan = t, iou, p
        except Exception as e:
            tried.append({**p, "iou": None,
                          "note": f"{type(e).__name__}: {str(e)[:60]}"})
    report = {"provider": who, "plans": tried,
              "current_vol_err": round(float(cur_verr), 4),
              "vol_err_cap": round(float(verr_cap), 4),
              "accepted": best_plan, "from_iou": round(current_iou, 4),
              "to_iou": round(best_iou, 4) if best else None}
    return best, report
