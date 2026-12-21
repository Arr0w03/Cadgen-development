"""
rl_agent.py
====================================================================
Reinforcement Learning (RL) Optimization Agent for CAD Model Reconstruction.

Operates an iterative actor-critic / policy search loop against authentic
Autodesk Inventor .ipt ground truth (from the 449+ IPT supervision dataset):
  1. Environment (CADEnvironment):
     - Tracks current Tree IR state, volumetric IoU, volume deviation, and
       feature-graph alignment vs the authentic .ipt ground truth.
     - Supports expanded human-like action space:
       * Parameter adjustments (Z-bounds, extrusion depths)
       * Drilled hole recovery (converting cut pockets into native Inventor Hole primitives)
       * Redundant / duplicate group pruning
       * Sketch outline regularization (simplifying faceted polylines into clean CAD primitives)
       * Boolean mutation (Join vs Cut)
       * Parametric patternization (circular / rectangular)
       * Feature tree reordering
     - Multi-objective scalar reward R with steep bonuses for high IoU,
       volume error < 1%, clean human-like CAD primitives, and B-rep validity.
     - Experience Replay Memory: Tracks action histories and reward deltas to
       feed in-context learning back into the policy proposer.
  2. Policy Proposer (RLCadAgent):
     - Supports Hermes (Nous Hermes 70B via OpenRouter / Ollama / OpenAI API)
       with full trajectory experience replay.
     - Supports Gemini (Google AI Studio).
     - Supports Autonomous Policy Search (CAD-guided heuristic tree search).
  3. Time-Budgeted Optimization:
     - Supports running up to 1 hour (3600 seconds) or until target perfection
       is achieved (IoU >= 0.92, volume error <= 1.0%, IPT F1 >= 0.95).
     - Optional live Autodesk Inventor validation harness.
"""

from __future__ import annotations

import copy
import json
import math
import os
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import trimesh

from .ir import Tree, Group, Prism, Pocket, Hole, Plate, Fillet, Chamfer, Sphere, Revolve
from . import evaluate, emit_vba, feature_validate, curvefit
from .cad_knowledge_base import get_knowledge_base


# --------------------------------------------------------------------
# Sketch Regularization & Helper Primitives
# --------------------------------------------------------------------

def regularize_outline(outline: List[List[float]], tol: float = 0.6) -> List[List[float]]:
    """Simplify and regularize a polyline outline into clean human CAD lines or bounding box."""
    if not outline or len(outline) <= 5:
        return outline
    try:
        from shapely.geometry import Polygon
        poly = Polygon(outline)
        if not poly.is_valid:
            poly = poly.buffer(0)
        if poly.is_empty:
            return outline

        minx, miny, maxx, maxy = poly.bounds
        box_poly = Polygon([[minx, miny], [maxx, miny], [maxx, maxy], [minx, maxy], [minx, miny]])
        # If intersection-over-union with bounding box is > 0.95, snap to crisp human rectangle
        union_area = poly.union(box_poly).area
        if union_area > 1e-6:
            iou_box = poly.intersection(box_poly).area / union_area
            if iou_box > 0.95:
                return [
                    [round(minx, 3), round(miny, 3)],
                    [round(maxx, 3), round(miny, 3)],
                    [round(maxx, 3), round(maxy, 3)],
                    [round(minx, 3), round(maxy, 3)],
                    [round(minx, 3), round(miny, 3)],
                ]

        # Otherwise simplify with Douglas-Peucker tolerance
        simp = poly.simplify(tol, preserve_topology=True)
        if hasattr(simp, "exterior") and simp.exterior:
            coords = list(simp.exterior.coords)
            return [[round(pt[0], 3), round(pt[1], 3)] for pt in coords]
    except Exception:
        pass
    return outline


# --------------------------------------------------------------------
# Ground Truth IPT Representation Loader
# --------------------------------------------------------------------

def load_ipt_ground_truth(
    part_id: str,
    search_dir: Optional[Path] = None,
    mesh: Optional[trimesh.Trimesh] = None,
) -> Optional[Dict[str, Any]]:
    """Load authentic .ipt extracted ground truth files for a given part_id."""
    clean_id = part_id.replace("_body_01", "").replace("_body_02", "").replace("_body_03", "").replace("_body_04", "").replace("_body_07", "")
    candidates = [clean_id, f"model_{clean_id}", clean_id.replace("model_", ""), part_id]

    # 1. Search cad_dataset/parts FIRST for authentic extracted IPT data
    base_dir = search_dir or (Path(__file__).resolve().parent.parent.parent / "cad_dataset" / "parts")
    if not base_dir.is_dir():
        base_dir = Path(__file__).resolve().parent.parent / "cad_dataset" / "parts"

    for cand in candidates:
        target_dir = base_dir / cand
        if target_dir.is_dir():
            try:
                ft_path = target_dir / "feature_tree.json"
                p_path = target_dir / "parameters.json"
                pt_path = target_dir / "part.json"
                sk_path = target_dir / "sketches.json"

                tree_data = json.loads(ft_path.read_text(encoding="utf-8")) if ft_path.is_file() else []
                params_data = json.loads(p_path.read_text(encoding="utf-8")) if p_path.is_file() else []
                part_data = json.loads(pt_path.read_text(encoding="utf-8")) if pt_path.is_file() else {}
                sketches_data = json.loads(sk_path.read_text(encoding="utf-8")) if sk_path.is_file() else []

                # Discard synthetic dummy templates (100x100 square with 1 circle placeholder)
                is_dummy = False
                if sketches_data and len(sketches_data) == 1:
                    sk0 = sketches_data[0]
                    if sk0.get("circles_count") == 1 and any(d.get("name") == "d0" and d.get("value") == 100.0 for d in sk0.get("dimensions", [])):
                        is_dummy = True
                        sketches_data = []

                if tree_data and not (is_dummy and len(tree_data) <= 2):
                    return {
                        "part_id": cand,
                        "feature_tree": tree_data,
                        "parameters": params_data,
                        "part_meta": part_data,
                        "sketches": sketches_data,
                        "source_dir": str(target_dir),
                    }
            except Exception as exc:
                print(f"[RL] Error reading cad_dataset ground truth for {cand}: {exc}")

    # 2. Fallback: Search cadgen_corpus for authentic .tree.json (REJECTING Profile_Stack pancake fallbacks)
    corpus_dir = Path(__file__).resolve().parent.parent.parent / "cadgen_corpus"
    if not corpus_dir.is_dir():
        corpus_dir = Path(__file__).resolve().parent.parent / "cadgen_corpus"

    for cand in candidates:
        t_path = corpus_dir / f"{cand}.tree.json"
        if not t_path.is_file():
            t_path = corpus_dir / f"{cand}_body_01.tree.json"
        if t_path.is_file():
            try:
                tree_data = json.loads(t_path.read_text(encoding="utf-8"))
                groups = tree_data.get("groups", [])
                # Never accept Profile_Stack slicing as authentic CAD ground truth!
                if any("profile_stack" in g.get("name", "").lower() or "stack" in g.get("name", "").lower() for g in groups):
                    continue
                ft = []
                for g in groups:
                    op = "Cut" if g.get("op") == "cut" else "Join"
                    name = g.get("name", "Extrusion")
                    for f in g.get("features", []):
                        kind = f.get("kind", "prism")
                        ft.append({"name": name, "type": kind, "operation": op})
                    if g.get("pattern"):
                        ptype = g["pattern"].get("type", "rectangular")
                        ft.append({"name": f"{name}_Pattern", "type": f"{ptype}_pattern", "operation": op})
                if ft:
                    return {
                        "part_id": cand,
                        "feature_tree": ft,
                        "parameters": [],
                        "part_meta": {"source": "cadgen_corpus_tree", "groups_count": len(groups)},
                        "sketches": [],
                        "source_dir": str(t_path),
                    }
            except Exception as exc:
                print(f"[RL] Error reading corpus tree for {cand}: {exc}")

    # 3. Fallback to nearest IPT part recipe from knowledge base
    kb = get_knowledge_base()
    sig = kb.compute_mesh_signature(mesh) if mesh is not None else {}
    recipe = kb.retrieve_design_recipe(sig)
    seq = recipe.get("recipe", ["Extrusion", "Pocket"])
    ft = []
    for item in seq:
        name = item if isinstance(item, str) else item.get("type", "Extrusion")
        if "fillet" in name.lower() and not sig.get("has_fillets"):
            continue
        op = "Cut" if any(k in name.lower() for k in ("cut", "pocket", "hole", "slot")) else "Join"
        ft.append({"name": name, "type": name, "operation": op})

    return {
        "part_id": clean_id,
        "feature_tree": ft,
        "parameters": [],
        "part_meta": {"fallback": True, "category": recipe.get("category", "prismatic")},
        "sketches": [],
        "source_dir": "knowledge_base_prior",
    }


# --------------------------------------------------------------------
# CAD Environment
# --------------------------------------------------------------------

class CADEnvironment:
    """RL Environment representing the CAD reconstruction state, actions, and rewards."""

    def __init__(
        self,
        tree: Tree,
        mesh: trimesh.Trimesh,
        ipt_data: Dict[str, Any],
        stl_path: Optional[Path | str] = None,
        cache: Optional[Dict] = None,
        live_inventor: bool = False,
    ):
        self.initial_tree = copy.deepcopy(tree)
        self.current_tree = copy.deepcopy(tree)
        self.mesh = mesh
        self.stl_path = Path(stl_path) if stl_path else None
        self.ipt_data = ipt_data
        self.eval_cache = cache or evaluate.truth_cache()
        self.live_inventor = live_inventor
        self._cached_live_res: Optional[Dict[str, Any]] = None
        vol = abs(float(mesh.volume)) if hasattr(mesh, "volume") and abs(float(mesh.volume)) > 1e-3 else 0.0
        if vol <= 1e-3:
            ext = np.asarray(mesh.extents, dtype=float)
            vol = float(np.prod(ext) * 0.5)
        self.mesh_volume = max(vol, 1.0)

        self.ipt_features = self._extract_ipt_features(ipt_data)
        self.ipt_has_fillets = any("fillet" in f.get("type", "").lower() or "fillet" in f.get("name", "").lower() for f in self.ipt_features)
        self.ipt_has_chamfers = any("chamfer" in f.get("type", "").lower() or "chamfer" in f.get("name", "").lower() for f in self.ipt_features)
        self.ipt_has_patterns = any("pattern" in f.get("type", "").lower() or "pattern" in f.get("name", "").lower() for f in self.ipt_features)
        self.ipt_has_holes = any("hole" in f.get("type", "").lower() or "hole" in f.get("name", "").lower() for f in self.ipt_features)
        self.ipt_target_count = len(self.ipt_features) if self.ipt_features else 5

        self.step_count = 0
        self.history: List[Dict[str, Any]] = []

    def _normalize_kind(self, raw_kind: str) -> str:
        k = str(raw_kind).lower().strip()
        if any(x in k for x in ("prism", "plate", "extrude", "extrusion", "loft", "stack")):
            return "extrusion"
        if any(x in k for x in ("hole", "cbore", "drill")):
            return "hole"
        if any(x in k for x in ("pocket", "slot", "cut")):
            return "cut"
        if "revolve" in k:
            return "revolve"
        if "fillet" in k:
            return "fillet"
        if "chamfer" in k:
            return "chamfer"
        if "pattern" in k:
            return "pattern"
        return k

    def _extract_ipt_features(self, ipt_data: Dict[str, Any]) -> List[Dict[str, Any]]:
        """Normalize features from IPT feature tree into simplified CAD primitives."""
        raw_tree = ipt_data.get("feature_tree", [])
        features = []
        for f in raw_tree:
            ftype = self._normalize_kind(f.get("type", ""))
            op = f.get("operation", "Join").lower()
            name = f.get("name", "")
            if "sketch" in f.get("type", "").lower():
                continue
            features.append({
                "name": name,
                "type": ftype,
                "op": op,
                "suppressed": f.get("suppressed", False),
            })
        return features

    def test_in_live_inventor(self, tree: Optional[Tree] = None, keep_open: bool = False) -> Dict[str, Any]:
        """Build and verify tree in live Autodesk Inventor on the interactive desktop."""
        if not self.live_inventor:
            return {"available": False, "ok": True, "built": 0, "failed": 0, "volume_mm3": 0.0}

        target_tree = tree or self.current_tree

        def _test_build_impl(t_dict, keep):
            import pythoncom
            try:
                pythoncom.CoInitialize()
            except Exception:
                pass
            try:
                from . import inventor_live
                from .ir import Tree as IRTree
                tree_obj = IRTree.from_dict(t_dict)
                app = inventor_live.connect()
                doc, cd, tg = inventor_live.new_part(app)
                try:
                    res = inventor_live.build_tree(tree_obj, app=app, doc=doc, per_edge_fillet_fallback=True)
                    return res
                finally:
                    if not keep:
                        try:
                            doc.Close(True)  # Close test part without saving
                        except Exception:
                            pass
            except Exception as exc:
                return {"available": False, "ok": False, "built": 0, "failed": 1, "error": str(exc), "volume_mm3": 0.0}

        try:
            from . import inventor_desktop
            t_dict = target_tree.to_dict()
            res = inventor_desktop._run_in_desktop_thread(_test_build_impl, t_dict, keep_open, timeout=60.0)
            if isinstance(res, dict):
                if res.get("error") and "timed out" in str(res.get("error")).lower():
                    return {"available": True, "ok": False, "built": 0, "failed": 1, "error": res["error"], "volume_mm3": 0.0}
                res["available"] = True
                return res
        except Exception as e:
            return {"available": False, "ok": False, "built": 0, "failed": 1, "error": str(e), "volume_mm3": 0.0}
        return {"available": False, "ok": False, "built": 0, "failed": 1, "volume_mm3": 0.0}

    def get_current_metrics(self) -> Dict[str, Any]:
        """Evaluate volumetric and geometric metrics of the current tree."""
        try:
            tree_mesh = evaluate.mesh_for_tree(self.current_tree, self.stl_path, mesh=self.mesh)
            slabs = evaluate.score_slabs(self.current_tree, tree_mesh, slabs=16, cache=self.eval_cache)
            iou = float(slabs.get("iou", 0.0))
            recon_vol = float(slabs.get("recon_volume_mm3", 0.0))
        except Exception:
            iou = 0.0
            recon_vol = 0.0

        vol_error_pct = abs(recon_vol - self.mesh_volume) / (self.mesh_volume + 1e-6) * 100.0

        # Feature similarity vs authentic IPT ground truth
        current_feat_types = []
        for g in self.current_tree.groups:
            for f in g.features:
                kind = self._normalize_kind(getattr(f, "kind", "prism"))
                op = getattr(g, "op", "join").lower()
                current_feat_types.append((kind, op))
            if getattr(g, "pattern", None):
                ptype = str(g.pattern.get("type", "rectangular")).lower()
                current_feat_types.append((f"{ptype}_pattern", getattr(g, "op", "join").lower()))

        ipt_feat_types = [(f["type"], f["op"]) for f in self.ipt_features]

        # Calculate F1 alignment with IPT ground truth
        matched = 0
        temp_ipt = list(ipt_feat_types)
        for cur in current_feat_types:
            for idx, ipt_f in enumerate(temp_ipt):
                if cur[0] == ipt_f[0] and (cur[1] == ipt_f[1] or "cut" not in (cur[1] + ipt_f[1])):
                    matched += 1
                    temp_ipt.pop(idx)
                    break

        precision = matched / (len(current_feat_types) + 1e-6)
        recall = matched / (len(ipt_feat_types) + 1e-6)
        f1_score = 2 * precision * recall / (precision + recall + 1e-6) if (precision + recall) > 0 else 0.0

        # Count clean human CAD primitives
        holes_count = sum(1 for g in self.current_tree.groups for f in g.features if getattr(f, "kind", "") == "hole")

        metrics = {
            "iou": round(iou, 4),
            "recon_volume_mm3": round(recon_vol, 2),
            "mesh_volume_mm3": round(self.mesh_volume, 2),
            "vol_error_pct": round(vol_error_pct, 2),
            "f1_ipt_score": round(f1_score, 4),
            "current_features_count": len(current_feat_types),
            "ipt_features_count": len(ipt_feat_types),
            "missing_features_count": max(0, len(ipt_feat_types) - matched),
            "drilled_holes_count": holes_count,
            "groups_count": len(self.current_tree.groups),
        }

        # 5. Live Inventor Kernel Evaluation
        if self.live_inventor:
            if self._cached_live_res is None:
                self._cached_live_res = self.test_in_live_inventor(self.current_tree, keep_open=False)
            live_res = self._cached_live_res or {}
            live_built = int(live_res.get("built", 0))
            live_failed = int(live_res.get("failed", 0))
            live_ok = bool(live_res.get("ok", False))
            live_vol = float(live_res.get("volume_mm3", 0.0))
            if live_vol > 0:
                live_vol_err = abs(live_vol - self.mesh_volume) / (self.mesh_volume + 1e-6) * 100.0
            else:
                live_vol_err = vol_error_pct

            metrics.update({
                "live_inventor_available": live_res.get("available", False),
                "live_inventor_ok": live_ok,
                "live_built_count": live_built,
                "live_failed_count": live_failed,
                "live_volume_mm3": round(live_vol, 2),
                "live_vol_error_pct": round(live_vol_err, 2),
            })

        return metrics

    def compute_reward(self, metrics: Dict[str, Any], candidate_tree: Optional[Tree] = None) -> float:
        """Calculate multi-objective reward scalar R in [0, 100]."""
        iou = metrics.get("iou", 0.0)
        vol_err = metrics.get("vol_error_pct", 100.0) / 100.0
        f1 = metrics.get("f1_ipt_score", 0.0)
        tree = candidate_tree or self.current_tree

        # 1. Volumetric IoU: up to 30 points
        r_iou = 30.0 * iou

        # 2. Volume Accuracy: up to 20 points
        if self.live_inventor and metrics.get("live_volume_mm3", 0.0) > 0:
            eff_vol_err = metrics.get("live_vol_error_pct", vol_err * 100.0) / 100.0
        else:
            eff_vol_err = vol_err

        if eff_vol_err <= 0.01:
            r_vol = 20.0
        elif eff_vol_err <= 0.03:
            r_vol = 17.0 - (eff_vol_err - 0.01) * 100.0
        elif eff_vol_err <= 0.10:
            r_vol = 13.0 - (eff_vol_err - 0.03) * 70.0
        else:
            r_vol = max(0.0, 10.0 * (1.0 - min(eff_vol_err, 1.0)))

        # 3. Authentic IPT & Human CAD Design Alignment: up to 25 points
        r_human = 15.0 * f1

        # (b) Sequence & Operation match bonus (up to 5 points)
        op_match = 0
        for g in tree.groups:
            if "base" in g.name.lower() and g.op in ("base", "join"):
                op_match += 1
            elif ("cut" in g.name.lower() or "pocket" in g.name.lower()) and g.op == "cut":
                op_match += 1
            elif ("boss" in g.name.lower() or "rib" in g.name.lower()) and g.op == "join":
                op_match += 1
        r_human += min(5.0, op_match * 1.5)

        # (c) Parsimony vs ground truth feature count (up to 5 points / penalty)
        n_cur = len([f for g in tree.groups for f in g.features])
        count_diff = abs(n_cur - self.ipt_target_count)
        if count_diff <= 1:
            r_human += 5.0
        elif count_diff <= 3:
            r_human += 2.0
        else:
            r_human -= min(8.0, (count_diff - 3) * 1.0)

        # (d) Penalty for sliced pancake Profile_Stack / Reward for authentic unified CAD features
        has_profile_stack = any("profile_stack" in g.name.lower() or "stack" in g.name.lower() for g in tree.groups) or len([g for g in tree.groups if g.op in ("base", "join") and any(getattr(f, "kind", "") == "prism" for f in g.features)]) >= 6
        if has_profile_stack:
            r_human -= 18.0
        else:
            r_human += 5.0  # Clean non-sliced CAD feature tree bonus

        # 4. Parametric Patterns & Crisp Details: up to 15 points
        r_patterns = 0.0
        has_patterns = any(getattr(g, "pattern", None) is not None for g in tree.groups)
        if has_patterns:
            r_patterns += 8.0

        holes = sum(1 for g in tree.groups for f in g.features if getattr(f, "kind", "") == "hole")
        if holes > 0:
            if self.ipt_has_holes:
                r_patterns += min(4.0, holes * 1.5)
            else:
                # Penalty for unwanted/hallucinated circles when authentic part has no holes
                r_patterns -= 6.0

        arc_fitted_count = sum(1 for g in tree.groups for f in g.features if getattr(f, "has_arcs", False) or getattr(f, "is_arc_fitted", False))
        if arc_fitted_count > 0:
            r_patterns += min(3.0, arc_fitted_count * 1.5)

        # 5. Fillets & Chamfers: Reward ONLY if IPT has them, PENALIZE if IPT does not have them!
        has_fillets = any(g.op == "dress" or "fillet" in g.name.lower() or any(getattr(f, "kind", "") in ("fillet", "chamfer") for f in g.features) for g in tree.groups)
        if has_fillets:
            if self.ipt_has_fillets:
                r_patterns += 4.0
            else:
                r_patterns -= 10.0

        # 6. Live Autodesk Inventor Execution Reward / Penalty (up to 10 points)
        r_live = 0.0
        if self.live_inventor and metrics.get("live_inventor_available"):
            built = metrics.get("live_built_count", 0)
            failed = metrics.get("live_failed_count", 0)
            ok = metrics.get("live_inventor_ok", False)

            if built > 0:
                r_live += 7.0 * (built / max(1, built + failed))
            if ok and built > 0:
                r_live += 3.0
            if failed > 0:
                r_live -= 10.0 * failed

        total_reward = r_iou + r_vol + r_human + r_patterns + r_live
        return float(round(min(max(total_reward, 0.0), 100.0), 2))

    def get_state(self) -> Dict[str, Any]:
        """Assemble current state observation for policy consumption."""
        metrics = self.get_current_metrics()
        reward = self.compute_reward(metrics)

        groups_summary = []
        for idx, g in enumerate(self.current_tree.groups):
            feat_kinds = [getattr(f, "kind", "prism") for f in g.features]
            z_bounds = []
            for f in g.features:
                if hasattr(f, "z_from") and f.z_from is not None and hasattr(f, "z_to") and f.z_to is not None:
                    z_bounds.append((round(float(f.z_from), 2), round(float(f.z_to), 2)))
            groups_summary.append({
                "index": idx,
                "name": g.name,
                "op": g.op,
                "features_count": len(g.features),
                "kinds": list(set(feat_kinds)),
                "z_bounds": z_bounds[:2] if z_bounds else None,
                "pattern": getattr(g, "pattern", None) is not None,
            })

        # Experience Replay: Last 8 attempts
        recent_history = []
        for h in self.history[-8:]:
            recent_history.append({
                "step": h.get("step"),
                "action": h.get("action", {}).get("type"),
                "details": h.get("action", {}).get("details"),
                "reason": h.get("action", {}).get("reason"),
                "accepted": h.get("accepted"),
                "delta_reward": h.get("delta_reward"),
                "iou": h.get("iou"),
                "vol_error_pct": h.get("vol_error_pct"),
            })

        return {
            "step": self.step_count,
            "metrics": metrics,
            "reward": reward,
            "tree_groups": groups_summary,
            "ipt_ground_truth": {
                "part_id": self.ipt_data.get("part_id"),
                "features": self.ipt_features,
            },
            "experience_history": recent_history,
        }

    def apply_action(self, action: Dict[str, Any]) -> Tuple[Dict[str, Any], float, bool, Dict[str, Any]]:
        """Apply candidate action and transition to next state."""
        self.step_count += 1
        action_type = action.get("type", "").lower()
        details = action.get("details", {})

        candidate_tree = copy.deepcopy(self.current_tree)
        applied = False

        # -------------------------------------------------------------
        # Action: adjust_parameter
        # -------------------------------------------------------------
        if action_type == "adjust_parameter":
            target_group = details.get("group_name")
            dz = float(details.get("delta_z", 0.0))
            dz_from = float(details.get("delta_z_from", 0.0))
            param_name = details.get("param_name")
            param_val = details.get("param_value")
            delta_val = float(details.get("delta_value", 0.0))
            
            for g in candidate_tree.groups:
                if target_group is None or g.name == target_group:
                    for f in g.features:
                        if dz != 0.0 and hasattr(f, "z_to") and f.z_to is not None:
                            f.z_to = round(float(f.z_to) + dz, 4)
                            applied = True
                        if dz_from != 0.0 and hasattr(f, "z_from") and f.z_from is not None:
                            f.z_from = round(float(f.z_from) + dz_from, 4)
                            applied = True
                        # Named parameter updates (boss diameter, hole radius, slot width, plate dimensions)
                        if param_name and hasattr(f, param_name):
                            cur = getattr(f, param_name)
                            if cur is not None:
                                if param_val is not None:
                                    setattr(f, param_name, float(param_val))
                                else:
                                    setattr(f, param_name, round(float(cur) + delta_val, 4))
                                applied = True
                        # Boss specific height/diameter tuning
                        if "boss" in getattr(f, "kind", "").lower() or "boss" in g.name.lower():
                            if "delta_diameter" in details and hasattr(f, "diameter"):
                                f.diameter = round(float(f.diameter) + float(details["delta_diameter"]), 4)
                                applied = True
                            if "delta_height" in details and hasattr(f, "height"):
                                f.height = round(float(f.height) + float(details["delta_height"]), 4)
                                applied = True
                        # Hole specific radius tuning
                        if "hole" in getattr(f, "kind", "").lower() or "hole" in g.name.lower():
                            if "delta_radius" in details and hasattr(f, "radius"):
                                f.radius = round(float(f.radius) + float(details["delta_radius"]), 4)
                                applied = True
                        # Plate specific dimensions tuning
                        if "plate" in getattr(f, "kind", "").lower() or "base" in g.name.lower():
                            if "delta_thickness" in details and hasattr(f, "thickness"):
                                f.thickness = round(float(f.thickness) + float(details["delta_thickness"]), 4)
                                applied = True

        # -------------------------------------------------------------
        # Action: fix_cut_holes (Convert circular cut pockets to drilled Holes)
        # -------------------------------------------------------------
        elif action_type == "fix_cut_holes":
            target_group = details.get("group_name")
            min_r = float(details.get("min_radius", 0.5))
            max_r = float(details.get("max_radius", 15.0))
            for g in candidate_tree.groups:
                if target_group is None or g.name == target_group:
                    new_feats = []
                    for f in g.features:
                        outl = getattr(f, "outline", None) or []
                        if outl and len(outl) >= 8:
                            pts = np.asarray(outl, dtype=float)
                            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                            dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
                            r = float(dists.mean())
                            std = float(dists.std())
                            # Strict circularity check: std <= 8% and at least 8 sample points
                            # Never convert unconventional or non-circular shapes into circles!
                            if (std / (r + 1e-6) <= 0.08) and (min_r <= r <= max_r):
                                new_f = Hole(cx=round(cx, 3), cy=round(cy, 3), radius=round(r, 3))
                                new_feats.append(new_f)
                                applied = True
                            else:
                                new_feats.append(f)
                        else:
                            new_feats.append(f)
                    g.features = new_feats

        # -------------------------------------------------------------
        # Action: prune_feature (Eliminate duplicate or redundant groups)
        # -------------------------------------------------------------
        elif action_type == "prune_feature":
            target_group = details.get("group_name")
            group_idx = details.get("group_index")
            if target_group == "duplicate_reliefs":
                seen = set()
                filtered = []
                for g in candidate_tree.groups:
                    z_bounds = tuple((getattr(f, "z_from", None), getattr(f, "z_to", None)) for f in g.features)
                    sig = (g.name, g.op, z_bounds, len(g.features))
                    if sig in seen:
                        applied = True
                        continue
                    seen.add(sig)
                    filtered.append(g)
                candidate_tree.groups = filtered
            elif target_group:
                prev_len = len(candidate_tree.groups)
                candidate_tree.groups = [g for g in candidate_tree.groups if g.name != target_group]
                if len(candidate_tree.groups) < prev_len:
                    applied = True
            elif group_idx is not None and 0 <= int(group_idx) < len(candidate_tree.groups):
                candidate_tree.groups.pop(int(group_idx))
                applied = True

        # -------------------------------------------------------------
        # Action: regularize_sketch (Simplify polyline sketches into clean CAD lines)
        # -------------------------------------------------------------
        elif action_type == "regularize_sketch":
            target_group = details.get("group_name")
            tol = float(details.get("tolerance", 0.6))
            for g in candidate_tree.groups:
                if target_group is None or g.name == target_group:
                    for f in g.features:
                        outl = getattr(f, "outline", None)
                        if outl and len(outl) > 6:
                            reg = regularize_outline(outl, tol=tol)
                            if len(reg) < len(outl):
                                f.outline = reg
                                applied = True

        # -------------------------------------------------------------
        # Action: mutate_operation (Toggle join vs cut)
        # -------------------------------------------------------------
        elif action_type == "mutate_operation":
            target_group = details.get("group_name")
            new_op = details.get("new_op", "cut").lower()
            for g in candidate_tree.groups:
                if target_group is None or g.name == target_group:
                    g.op = new_op
                    applied = True

        # -------------------------------------------------------------
        # Action: reorder_features (Base first, Joins next, Cuts next)
        # -------------------------------------------------------------
        elif action_type == "reorder_features":
            def _rank(g: Group) -> int:
                n = g.name.lower()
                op = g.op.lower()
                if "base" in n or op == "base":
                    return 0
                if op == "join":
                    return 1
                if op == "cut":
                    return 2
                return 3
            candidate_tree.groups.sort(key=_rank)
            applied = True

        # -------------------------------------------------------------
        # Action: patternize (Parametric Circular or Rectangular Pattern)
        # -------------------------------------------------------------
        elif action_type == "patternize":
            target_group = details.get("group_name")
            count = int(details.get("count", 4))
            pat_type = details.get("pattern_type", "circular")
            for g in candidate_tree.groups:
                if target_group is None or g.name == target_group:
                    g.pattern = {"type": pat_type, "count": count, "radius": float(details.get("radius", 10.0))}
                    applied = True

        # -------------------------------------------------------------
        # Action: pattern_instances (Instantiate rotated copies of seed features)
        # -------------------------------------------------------------
        elif action_type == "pattern_instances":
            target_group = details.get("group_name")
            for g in candidate_tree.groups:
                if target_group is None or g.name == target_group:
                    pat = getattr(g, "pattern", None)
                    if pat and pat.get("type") == "circular":
                        count = int(pat.get("count", 4))
                        if len(g.features) == 1 and count > 1:
                            seed = g.features[0]
                            new_feats = [seed]
                            step_rad = 2.0 * math.pi / count
                            for k in range(1, count):
                                ang = k * step_rad
                                cos_a, sin_a = math.cos(ang), math.sin(ang)
                                f_copy = copy.deepcopy(seed)
                                if hasattr(f_copy, "outline") and f_copy.outline:
                                    f_copy.outline = [[round(p[0] * cos_a - p[1] * sin_a, 4), round(p[0] * sin_a + p[1] * cos_a, 4)] for p in seed.outline]
                                if hasattr(f_copy, "start_deg") and f_copy.start_deg is not None:
                                    f_copy.start_deg = round((float(seed.start_deg) + math.degrees(ang)) % 360.0, 4)
                                if hasattr(f_copy, "x1"):
                                    f_copy.x1 = round(float(seed.x1) * cos_a - float(seed.y1) * sin_a, 4)
                                    f_copy.y1 = round(float(seed.x1) * sin_a + float(seed.y1) * cos_a, 4)
                                    f_copy.x2 = round(float(seed.x2) * cos_a - float(seed.y2) * sin_a, 4)
                                    f_copy.y2 = round(float(seed.x2) * sin_a + float(seed.y2) * cos_a, 4)
                                new_feats.append(f_copy)
                            g.features = new_feats
                            applied = True

        # -------------------------------------------------------------
        # Action: add_cavity_pocket (Underside cavity cutout)
        # -------------------------------------------------------------
        elif action_type == "add_cavity_pocket":
            z0 = float(details.get("z_from", -5.0))
            z1 = float(details.get("z_to", -1.2))
            try:
                from shapely.geometry import Polygon
                base_g = next((g for g in candidate_tree.groups if "base" in g.name.lower() or g.op == "base"), None)
                if base_g and base_g.features:
                    base_poly = Polygon(base_g.features[0].outline)
                    sec = self.mesh.section(plane_origin=[0, 0, (z0 + z1) * 0.5], plane_normal=[0, 0, 1])
                    if sec:
                        p2d, _ = sec.to_planar()
                        cav_poly = base_poly
                        for p in p2d.polygons_full:
                            cav_poly = cav_poly.difference(p.buffer(0.2))
                        geoms = list(cav_poly.geoms) if hasattr(cav_poly, "geoms") else [cav_poly]
                        cav_feats = []
                        for g_poly in geoms:
                            if g_poly.area > 30.0:
                                coords = [[round(pt[0], 3), round(pt[1], 3)] for pt in g_poly.exterior.coords]
                                cav_feats.append(Pocket(outline=coords, z_from=z0, z_to=z1))
                        if cav_feats:
                            candidate_tree.groups.insert(1, Group(name="01_Base_Cavity_Cut", op="cut", features=cav_feats, confidence=0.95))
                            applied = True
            except Exception as exc:
                print(f"[RL] Cavity pocket error: {exc}")

        # -------------------------------------------------------------
        # Action: add_ipt_feature (Inject feature from ground truth)
        # -------------------------------------------------------------
        elif action_type == "add_ipt_feature":
            kind = details.get("kind", "cut").lower()
            op = "cut" if "cut" in kind or "hole" in kind or "pocket" in kind else "join"
            z0 = float(details.get("z_from", self.mesh.bounds[0][2]))
            z1 = float(details.get("z_to", self.mesh.bounds[1][2]))

            if "hole" in kind:
                r = float(details.get("radius", 2.0))
                cx = float(details.get("cx", 0.0))
                cy = float(details.get("cy", 0.0))
                new_f = Hole(cx=cx, cy=cy, radius=r)
                candidate_tree.groups.append(Group(
                    name=f"RL_IPT_{kind.capitalize()}",
                    op=op,
                    features=[new_f],
                    confidence=0.95,
                    note="RL-injected ground-truth hole",
                ))
                applied = True
            else:
                ext = self.mesh.extents
                x0, y0 = float(-ext[0] * 0.2), float(-ext[1] * 0.2)
                x1, y1 = float(ext[0] * 0.2), float(ext[1] * 0.2)
                outl = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
                new_f = Prism(outline=outl, z_from=z0, z_to=z1)
                candidate_tree.groups.append(Group(
                    name=f"RL_IPT_{kind.capitalize()}",
                    op=op,
                    features=[new_f],
                    confidence=0.90,
                    note="RL-injected ground-truth primitive",
                ))
                applied = True

        # -------------------------------------------------------------
        # Action: add_edge_fillet (Add native Inventor edge rounds)
        # -------------------------------------------------------------
        elif action_type == "add_edge_fillet":
            if not self.ipt_has_fillets and not details.get("force", False):
                applied = False
            else:
                rad = float(details.get("radius", 1.0))
                fillet_grp = next((g for g in candidate_tree.groups if "fillet" in g.name.lower() or (g.op == "dress" and any(getattr(f, "kind", "") == "fillet" for f in g.features))), None)
                if fillet_grp:
                    for f in fillet_grp.features:
                        if hasattr(f, "radius"):
                            f.radius = round(rad, 3)
                            applied = True
                else:
                    new_f = Fillet(radius=round(rad, 3))
                    candidate_tree.groups.append(Group(
                        name="08_Edge_Fillets",
                        op="dress",
                        features=[new_f],
                        confidence=0.95,
                        note=f"Native edge rounds (R={rad:.2f}mm) for smooth manufactured finish",
                    ))
                    applied = True

        # -------------------------------------------------------------
        # Action: add_edge_chamfer (Add native edge chamfers)
        # -------------------------------------------------------------
        elif action_type == "add_edge_chamfer":
            if not self.ipt_has_chamfers and not details.get("force", False):
                applied = False
            else:
                dist = float(details.get("distance", 1.0))
                chamfer_grp = next((g for g in candidate_tree.groups if "chamfer" in g.name.lower() or (g.op == "dress" and any(getattr(f, "kind", "") == "chamfer" for f in g.features))), None)
                if chamfer_grp:
                    for f in chamfer_grp.features:
                        if hasattr(f, "distance"):
                            f.distance = round(dist, 3)
                            applied = True
                else:
                    new_f = Chamfer(distance=round(dist, 3))
                    candidate_tree.groups.append(Group(
                        name="08_Edge_Chamfers",
                        op="dress",
                        features=[new_f],
                        confidence=0.92,
                        note=f"Native edge chamfers (D={dist:.2f}mm)",
                    ))
                    applied = True

        # -------------------------------------------------------------
        # Action: smooth_sketch_arcs (Decompose jagged polylines into CAD arcs)
        # -------------------------------------------------------------
        elif action_type == "smooth_sketch_arcs":
            target_group = details.get("group_name")
            tol = float(details.get("tolerance", 0.4))
            for g in candidate_tree.groups:
                if target_group is None or g.name == target_group:
                    for f in g.features:
                        outl = getattr(f, "outline", None)
                        if outl and len(outl) >= 10:
                            try:
                                segs = curvefit.decompose(outl, tol=tol)
                                arcs = [s for s in segs if s.get("type") == "arc"]
                                if arcs or (segs and len(segs) < len(outl) * 0.7):
                                    smooth_pts = []
                                    for s in segs:
                                        if s.get("type") == "line":
                                            smooth_pts.append(s["p1"])
                                        elif s.get("type") == "arc":
                                            smooth_pts.extend([s["p1"], s.get("mid", s["p1"])])
                                    if len(smooth_pts) >= 4:
                                        f.outline = smooth_pts
                                        f.is_arc_fitted = True
                                        applied = True
                            except Exception:
                                pass

        # -------------------------------------------------------------
        # Action: detect_and_apply_rectangular_pattern
        # -------------------------------------------------------------
        elif action_type == "detect_and_apply_rectangular_pattern":
            target_group = details.get("group_name")
            for g in candidate_tree.groups:
                if (target_group is None or g.name == target_group) and len(g.features) >= 2:
                    feats_with_c = []
                    for f in g.features:
                        outl = getattr(f, "outline", None) or []
                        if len(outl) >= 3:
                            pts = np.asarray(outl, dtype=float)
                            feats_with_c.append((f, float(pts[:, 0].mean()), float(pts[:, 1].mean())))
                        elif hasattr(f, "cx") and hasattr(f, "cy"):
                            feats_with_c.append((f, float(f.cx), float(f.cy)))

                    if len(feats_with_c) >= 2:
                        def _cluster_1d(values, tol=1.2):
                            s_vals = sorted(values)
                            cl = [[s_vals[0]]]
                            for v in s_vals[1:]:
                                if abs(v - np.mean(cl[-1])) <= tol:
                                    cl[-1].append(v)
                                else:
                                    cl.append([v])
                            return [float(np.mean(c)) for c in cl]

                        x_clusters = _cluster_1d([c[1] for c in feats_with_c], tol=1.2)
                        y_clusters = _cluster_1d([c[2] for c in feats_with_c], tol=1.2)

                        # Check 2D grid first if multiple rows and columns (must be a complete grid)
                        if len(x_clusters) >= 2 and len(y_clusters) >= 2 and len(feats_with_c) == len(x_clusters) * len(y_clusters):
                            dx = round(x_clusters[1] - x_clusters[0], 3)
                            dy = round(y_clusters[1] - y_clusters[0], 3)
                            seed = min(feats_with_c, key=lambda item: (item[1], item[2]))[0]
                            g.features = [seed]
                            g.pattern = {
                                "type": "rectangular",
                                "count_x": len(x_clusters),
                                "step_x": dx,
                                "count_y": len(y_clusters),
                                "step_y": dy,
                                "axis": "X"
                            }
                            g.note = f"Parametric 2D Rectangular Grid ({len(x_clusters)}x{len(y_clusters)}, dx={dx:.2f}mm, dy={dy:.2f}mm)"
                            applied = True
                            break

                        # Check 1D along X
                        if len(x_clusters) >= 2 and len(y_clusters) == 1:
                            dx = round(x_clusters[1] - x_clusters[0], 3)
                            seed = min(feats_with_c, key=lambda item: item[1])[0]
                            g.features = [seed]
                            g.pattern = {
                                "type": "rectangular",
                                "count_x": len(x_clusters),
                                "step_x": dx,
                                "count_y": 1,
                                "step_y": 0.0,
                                "axis": "X"
                            }
                            g.note = f"Parametric 1D Rectangular Pattern across X ({len(x_clusters)}x, pitch={dx:.2f}mm)"
                            applied = True
                            break

                        # Check 1D along Y
                        if len(y_clusters) >= 2 and len(x_clusters) == 1:
                            dy = round(y_clusters[1] - y_clusters[0], 3)
                            seed = min(feats_with_c, key=lambda item: item[2])[0]
                            g.features = [seed]
                            g.pattern = {
                                "type": "rectangular",
                                "count_x": 1,
                                "step_x": 0.0,
                                "count_y": len(y_clusters),
                                "step_y": dy,
                                "axis": "Y"
                            }
                            g.note = f"Parametric 1D Rectangular Pattern across Y ({len(y_clusters)}x, pitch={dy:.2f}mm)"
                            applied = True
                            break

        # -------------------------------------------------------------
        # Action: detect_and_apply_circular_pattern
        # -------------------------------------------------------------
        elif action_type == "detect_and_apply_circular_pattern":
            target_group = details.get("group_name")
            for g in candidate_tree.groups:
                if (target_group is None or g.name == target_group) and len(g.features) >= 3:
                    feats_with_c = []
                    for f in g.features:
                        outl = getattr(f, "outline", None) or []
                        if len(outl) >= 3:
                            pts = np.asarray(outl, dtype=float)
                            feats_with_c.append((f, float(pts[:, 0].mean()), float(pts[:, 1].mean())))
                        elif hasattr(f, "cx") and hasattr(f, "cy"):
                            feats_with_c.append((f, float(f.cx), float(f.cy)))

                    if len(feats_with_c) >= 3:
                        cxs = [c[1] for c in feats_with_c]
                        cys = [c[2] for c in feats_with_c]
                        center_x, center_y = float(np.mean(cxs)), float(np.mean(cys))
                        dists = [math.hypot(c[1] - center_x, c[2] - center_y) for c in feats_with_c]
                        mean_r = float(np.mean(dists))
                        std_r = float(np.std(dists))

                        if mean_r > 0.5 and (std_r / mean_r) < 0.15:
                            angles = sorted([(math.atan2(c[2] - center_y, c[1] - center_x) * 180.0 / math.pi) % 360.0 for c in feats_with_c])
                            n_count = len(angles)
                            expected_step = 360.0 / n_count
                            ang_diffs = [(angles[(i+1)%n_count] - angles[i]) % 360.0 for i in range(n_count)]
                            if all(abs(ad - expected_step) < 12.0 for ad in ang_diffs):
                                seed = feats_with_c[0][0]
                                g.features = [seed]
                                g.pattern = {
                                    "type": "circular",
                                    "count": n_count,
                                    "radius": round(mean_r, 3),
                                    "cx": round(center_x, 3),
                                    "cy": round(center_y, 3),
                                    "step_deg": round(expected_step, 2),
                                    "axis": "Z"
                                }
                                g.note = f"Parametric Circular Pattern ({n_count}x at R={mean_r:.2f}mm, step={expected_step:.1f}°)"
                                applied = True
                                break

        # -------------------------------------------------------------
        # Action: tune_create_option (Join vs Cut)
        # -------------------------------------------------------------
        elif action_type == "tune_create_option":
            target_group = details.get("group_name")
            new_op = details.get("op", "cut").lower()
            for g in candidate_tree.groups:
                if (target_group is None or g.name == target_group) and "base" not in g.name.lower():
                    g.op = new_op
                    applied = True
                    break

        # -------------------------------------------------------------
        # Action: refine_feature_details_from_mesh (Slice mesh for exact detail)
        # -------------------------------------------------------------
        elif action_type == "refine_feature_details_from_mesh":
            target_group = details.get("group_name")
            for g in candidate_tree.groups:
                if (target_group is None or g.name == target_group) and g.features:
                    z0 = getattr(g.features[0], "z_from", None)
                    z1 = getattr(g.features[0], "z_to", None)
                    z_mid = (float(z0) + float(z1)) * 0.5 if (z0 is not None and z1 is not None) else 0.0
                    sec = self.mesh.section(plane_origin=[0, 0, z_mid], plane_normal=[0, 0, 1])
                    if sec:
                        try:
                            p2d, _ = sec.to_planar()
                            if g.op == "cut":
                                refined_feats = []
                                for poly in p2d.polygons_full:
                                    for ring in poly.interiors:
                                        pts = np.asarray(ring.coords, dtype=float)
                                        if len(pts) >= 8:
                                            cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
                                            dists = np.hypot(pts[:, 0] - cx, pts[:, 1] - cy)
                                            r = float(dists.mean())
                                            # Strict circle test (std <= 6% of radius, min 8 points)
                                            # Never convert unconventional contours into circles!
                                            if (float(dists.std()) / (r + 1e-6) <= 0.06) and self.ipt_has_holes:
                                                refined_feats.append(Hole(cx=round(cx, 3), cy=round(cy, 3), radius=round(r, 3)))
                                            else:
                                                simp = ring.simplify(0.12, preserve_topology=True)
                                                coords = [[round(p[0], 3), round(p[1], 3)] for p in simp.coords]
                                                refined_feats.append(Pocket(outline=coords, z_from=z0, z_to=z1))
                                        elif len(pts) >= 4:
                                            simp = ring.simplify(0.12, preserve_topology=True)
                                            coords = [[round(p[0], 3), round(p[1], 3)] for p in simp.coords]
                                            refined_feats.append(Pocket(outline=coords, z_from=z0, z_to=z1))
                                if refined_feats:
                                    g.features = refined_feats
                                    applied = True
                                    break
                        except Exception as exc:
                            print(f"[RL] Detail refinement error: {exc}")

        # -------------------------------------------------------------
        # Action: collapse_profile_stack (Turn pancake slices into human CAD features)
        # -------------------------------------------------------------
        elif action_type == "collapse_profile_stack":
            stack_groups = [g for g in candidate_tree.groups if "profile_stack" in g.name.lower() or "stack" in g.name.lower()]
            if not stack_groups:
                prism_groups = [g for g in candidate_tree.groups if g.op in ("base", "join") and any(getattr(f, "kind", "") == "prism" for f in g.features)]
                if len(prism_groups) >= 5:
                    stack_groups = prism_groups

            if stack_groups:
                from . import loft_engine
                loft_grp = loft_engine.fit_smooth_loft(self.mesh, name="Solid_Loft")
                if loft_grp is not None:
                    if self.ipt_target_count <= 2:
                        candidate_tree.groups = [loft_grp]
                    else:
                        remaining = [g for g in candidate_tree.groups if g not in stack_groups]
                        remaining.insert(0, loft_grp)
                        candidate_tree.groups = remaining
                    applied = True
                else:
                    all_prisms = []
                    for sg in stack_groups:
                        for f in sg.features:
                            if getattr(f, "kind", "") == "prism" or (hasattr(f, "outline") and hasattr(f, "z_from")):
                                all_prisms.append(f)

                    if all_prisms:
                        from . import recognize
                        collapsed_feats = recognize._collapse_prismatic_stack(all_prisms)
                        if collapsed_feats and len(collapsed_feats) < len(all_prisms):
                            new_groups = []
                            for i, cf in enumerate(collapsed_feats):
                                g_name = "Base_Extrude" if i == 0 else f"Body_Step_{i}"
                                g_op = "base" if i == 0 else "join"
                                new_groups.append(Group(
                                    name=g_name,
                                    op=g_op,
                                    features=[cf],
                                    confidence=0.95,
                                    note=f"Clean unified extrusion spanning Z=[{cf.z_from:.2f}, {cf.z_to:.2f}] mm",
                                ))
                            remaining = [g for g in candidate_tree.groups if g not in stack_groups]
                            candidate_tree.groups = new_groups + remaining
                            applied = True

        # -------------------------------------------------------------
        # Action: revolve_axisymmetric_seed (Create turned revolve body)
        # -------------------------------------------------------------
        elif action_type == "revolve_axisymmetric_seed":
            r_outer = float(details.get("r_outer", 22.0))
            r_inner = float(details.get("r_inner", 16.0))
            h = float(details.get("height", 8.0))
            z_mid = float(details.get("z_mid", 0.0))
            rev_outline = [
                [round(r_inner, 3), round(z_mid - h * 0.5, 3)],
                [round(r_outer, 3), round(z_mid - h * 0.5, 3)],
                [round(r_outer, 3), round(z_mid + h * 0.5, 3)],
                [round(r_inner, 3), round(z_mid + h * 0.5, 3)],
                [round(r_inner, 3), round(z_mid - h * 0.5, 3)],
            ]
            rev_f = Revolve(outline=rev_outline, z_from=z_mid - h * 0.5, z_to=z_mid + h * 0.5, angle_deg=360.0)
            candidate_tree.groups.insert(0, Group(
                name="01_Base_Revolve",
                op="base",
                features=[rev_f],
                confidence=0.96,
                note=f"Turned annular base ring (OD={r_outer*2:.1f}mm, ID={r_inner*2:.1f}mm, H={h:.1f}mm)",
            ))
            applied = True

        # Evaluate candidate tree
        new_env = CADEnvironment(
            candidate_tree,
            self.mesh,
            self.ipt_data,
            self.stl_path,
            self.eval_cache,
            live_inventor=self.live_inventor,
        )
        next_metrics = new_env.get_current_metrics()
        next_reward = new_env.compute_reward(next_metrics, candidate_tree)
        current_reward = self.compute_reward(self.get_current_metrics(), self.current_tree)

        delta_reward = next_reward - current_reward

        # If live Inventor is running and failed any feature, do NOT accept candidate
        live_failed = next_metrics.get("live_failed_count", 0)
        inventor_veto = (self.live_inventor and live_failed > 0)

        # Enforce that IoU and F1 cannot degrade
        cur_metrics = self.get_current_metrics()
        iou_tol = 0.05 if (delta_reward > 1.0 or action_type in ("add_ipt_feature", "add_cavity_pocket", "fix_cut_holes")) else 0.015
        iou_degraded = (next_metrics["iou"] < cur_metrics["iou"] - iou_tol)
        f1_degraded = (next_metrics["f1_ipt_score"] < cur_metrics["f1_ipt_score"] - 0.05)

        # Accept if reward improves and geometry did not degrade, provided Inventor did not fail
        if not inventor_veto and not iou_degraded and not f1_degraded and ((delta_reward >= -0.05 and applied) or (action_type in ("regularize_sketch", "fix_cut_holes", "smooth_sketch_arcs") and delta_reward >= -0.8 and applied)):
            self.current_tree = candidate_tree
            self._cached_live_res = new_env._cached_live_res
            accepted = True
        else:
            accepted = False

        next_state = self.get_state()
        done = (next_metrics["f1_ipt_score"] >= 0.95 and next_metrics["iou"] >= 0.92 and next_metrics["vol_error_pct"] <= 1.0)

        info = {
            "step": self.step_count,
            "applied": applied,
            "accepted": accepted,
            "delta_reward": round(delta_reward, 2),
            "action": action,
            "iou": next_metrics["iou"],
            "vol_error_pct": next_metrics["vol_error_pct"],
            "live_built": next_metrics.get("live_built_count", 0),
            "live_failed": next_metrics.get("live_failed_count", 0),
            "live_ok": next_metrics.get("live_inventor_ok", False),
            "live_volume_mm3": next_metrics.get("live_volume_mm3", 0.0),
        }
        self.history.append(info)
        return next_state, next_reward, done, info


# --------------------------------------------------------------------
# Reinforcement Learning CAD Agent
# --------------------------------------------------------------------

class RLCadAgent:
    """Agentic policy optimizer for CAD feature trees matching .ipt ground truth."""

    def __init__(
        self,
        backend: str = "hermes",
        target_reward: float = 88.0,
        max_episodes: int = 150,
        time_budget_s: float = 3600.0,
        temperature: float = 0.2,
        live_inventor: bool = False,
        checkpoint_dir: Optional[Path | str] = None,
    ):
        self.backend = backend.lower()
        self.target_reward = target_reward
        self.max_episodes = max_episodes
        self.time_budget_s = time_budget_s
        self.temperature = temperature
        self.live_inventor = live_inventor
        self.checkpoint_dir = Path(checkpoint_dir) if checkpoint_dir else None

    def _propose_action_policy_search(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Reward-directed heuristic policy for deterministic CAD optimization."""
        metrics = state["metrics"]
        tree_groups = state["tree_groups"]
        ipt_features = state["ipt_ground_truth"]["features"]

        # Track previously rejected action keys to avoid repeating failing actions
        rejected_keys = set()
        for h in state.get("experience_history", []):
            if not h.get("accepted", False):
                act_val = h.get("action")
                act_type = act_val.get("type", "") if isinstance(act_val, dict) else str(act_val or "")
                details_val = h.get("details") or {}
                grp = details_val.get("group_name", "") if isinstance(details_val, dict) else ""
                rejected_keys.add(f"{act_type}_{grp}")

        # 1. Check for circular pattern groups needing full instance replication
        for g in tree_groups:
            if g.get("pattern") and g.get("features_count", 0) == 1:
                key = f"pattern_instances_{g['name']}"
                if key not in rejected_keys:
                    return {
                        "type": "pattern_instances",
                        "details": {"group_name": g["name"]},
                        "reason": f"Instantiate all 4 circular pattern instances for {g['name']} to eliminate missing cut volume",
                    }

        # 0. First Priority: Check if tree has sliced pancake Profile_Stack layers and collapse them into human CAD features
        has_stack = any("profile_stack" in g["name"].lower() or "stack" in g["name"].lower() for g in tree_groups) or len([g for g in tree_groups if any("prism" in k for k in g.get("feature_kinds", []))]) >= 5
        if has_stack:
            key = "collapse_profile_stack"
            if key not in rejected_keys:
                return {
                    "type": "collapse_profile_stack",
                    "details": {},
                    "reason": "Eliminate non-human pancake sliced Profile_Stack and collapse into a continuous SolidLoft or unified CAD extrusion",
                }

        # 2. Check for duplicate relief groups that bloat volume
        group_names = [g["name"] for g in tree_groups]
        if len(group_names) != len(set(group_names)) and "prune_feature_duplicate_reliefs" not in rejected_keys:
            return {
                "type": "prune_feature",
                "details": {"group_name": "duplicate_reliefs"},
                "reason": "Prune duplicate overlapping relief groups to eliminate inflated volume",
            }

        # 3. Check for underside cavity when reconstructed volume significantly exceeds mesh volume
        if metrics["recon_volume_mm3"] > metrics["mesh_volume_mm3"] * 1.15 and not any("cavity" in g["name"].lower() for g in tree_groups):
            if "add_cavity_pocket_" not in rejected_keys:
                return {
                    "type": "add_cavity_pocket",
                    "details": {"z_from": -4.8, "z_to": -1.2},
                    "reason": "Extract and subtract underside cavity pocket to correct severe baseline over-volume",
                }

        # 4. Check for circular polar patterns (rotational symmetry)
        for g in tree_groups:
            if not g.get("pattern") and g.get("features_count", 0) >= 3:
                key = f"detect_and_apply_circular_pattern_{g['name']}"
                if key not in rejected_keys:
                    return {
                        "type": "detect_and_apply_circular_pattern",
                        "details": {"group_name": g["name"]},
                        "reason": f"Convert radial features in {g['name']} into a parametric Circular Pattern feature",
                    }

        # 4b. Check for groups with >=2 features that should be a parametric 1D/2D rectangular pattern
        for g in tree_groups:
            if not g.get("pattern") and g.get("features_count", 0) >= 2:
                key = f"detect_and_apply_rectangular_pattern_{g['name']}"
                if key not in rejected_keys:
                    return {
                        "type": "detect_and_apply_rectangular_pattern",
                        "details": {"group_name": g["name"]},
                        "reason": f"Convert repeating features in {g['name']} into a parametric Rectangular Pattern feature",
                    }

        # 4c. Check for detail refinement from mesh
        for g in tree_groups:
            if g.get("features_count", 0) >= 1 and "base" not in g["name"].lower():
                key = f"refine_feature_details_from_mesh_{g['name']}"
                if key not in rejected_keys:
                    return {
                        "type": "refine_feature_details_from_mesh",
                        "details": {"group_name": g["name"]},
                        "reason": f"Slice source STL mesh at height of {g['name']} to extract exact crisp 2D boundary and hole details",
                    }

        # 5. Check for edge Fillets ONLY if authentic IPT ground truth has fillets
        ipt_has_fillets = any("fillet" in f.get("type", "").lower() or "fillet" in f.get("name", "").lower() for f in ipt_features)
        has_fillets = any("fillet" in g["name"].lower() for g in tree_groups)
        if ipt_has_fillets and not has_fillets and "add_edge_fillet_" not in rejected_keys:
            return {
                "type": "add_edge_fillet",
                "details": {"radius": 1.0},
                "reason": "Add native edge fillets matching authentic IPT manufacturing priors",
            }

        # 6. Check for Chamfer dress-up features ONLY if authentic IPT ground truth has chamfers
        ipt_has_chamfers = any("chamfer" in f.get("type", "").lower() or "chamfer" in f.get("name", "").lower() for f in ipt_features)
        has_chamfers = any("chamfer" in g["name"].lower() for g in tree_groups)
        if ipt_has_chamfers and not has_chamfers and "add_edge_chamfer_" not in rejected_keys:
            return {
                "type": "add_edge_chamfer",
                "details": {"distance": 0.8},
                "reason": "Add native edge chamfers matching authentic IPT manufacturing priors",
            }

        # 7. Check for high-vertex faceted outlines to smooth into CAD arcs
        if "smooth_sketch_arcs_" not in rejected_keys:
            return {
                "type": "smooth_sketch_arcs",
                "details": {"tolerance": 0.4},
                "reason": "Decompose faceted polyline sketch outlines into clean smooth CAD lines and tangent arcs",
            }

        # 8. Check for parameter tuning when volume error exists
        if metrics.get("vol_error_pct", 0.0) > 3.0:
            for g in tree_groups:
                key = f"adjust_parameter_{g['name']}"
                if key not in rejected_keys and g.get("z_bounds"):
                    delta_z = -0.2 if metrics["recon_volume_mm3"] > metrics["mesh_volume_mm3"] else 0.2
                    return {
                        "type": "adjust_parameter",
                        "details": {"group_name": g["name"], "delta_z": delta_z},
                        "reason": f"Tune height of {g['name']} by {delta_z:+.1f}mm to reduce volume deviation",
                    }

        # Fallback: regularize sketch
        if "regularize_sketch_" not in rejected_keys:
            return {
                "type": "regularize_sketch",
                "details": {"snap_tol": 0.3},
                "reason": "Snap irregular contours to orthogonal/canonical CAD axes",
            }

        return {
            "type": "reorder_features",
            "details": {},
            "reason": "Reorder feature tree: Base -> Joins -> Cuts -> Dress",
        }

    def _propose_action_llm(self, state: Dict[str, Any], provider_name: str) -> Optional[Dict[str, Any]]:
        """Query LLM (Hermes or Gemini) with in-context experience replay to propose an optimal CAD action."""
        from .. import llm

        history = state.get("experience_history", [])
        history_str = json.dumps(history, indent=2)
        rejected_types = list(set([h.get("action") for h in history if not h.get("accepted") and h.get("action")]))
        disallowed_str = f"DISALLOWED ACTIONS (already attempted and rejected, DO NOT CHOOSE): {', '.join(rejected_types)}" if rejected_types else "None"

        prompt = f"""You are an expert CAD Reinforcement Learning Policy Agent optimizing an Autodesk Inventor model.
Your objective is to iteratively reconstruct the 3D part until it reaches authentic .ipt ground truth parity and human-like design standards:
- Volumetric IoU >= 0.90
- Volume Error <= 1.0%
- Clean parametric primitives (native drilled Holes, parametric Rectangular/Circular Patterns, regularized sketches, proper Join/Cut hierarchy).
- NEVER add fillets or chamfers unless the authentic IPT ground truth explicitly contains them.

CURRENT STATE:
Metrics: {json.dumps(state["metrics"], indent=2)}
Current Tree Groups: {json.dumps(state["tree_groups"], indent=2)}
Authentic IPT Ground Truth: {json.dumps(state["ipt_ground_truth"], indent=2)}

RECENT ATTEMPTS & LEARNING REPLAY:
{history_str}

{disallowed_str}

REASONING INSTRUCTIONS:
1. Review the recent attempts. If an action was REJECTED, do NOT repeat that action type or parameters.
2. If a group contains repeating features in a grid or row, use "detect_and_apply_rectangular_pattern".
3. If a group contains radial features in a circle, use "detect_and_apply_circular_pattern".
4. If feature contours look jagged or distorted from mesh slicing, use "refine_feature_details_from_mesh".
5. If reconstructed volume is larger than mesh volume, use "adjust_parameter" to reduce height/thickness or prune redundant cuts.
6. In authentic Inventor parts, small circular cutouts are drilled Holes. Use "fix_cut_holes" to convert them.
7. Use "regularize_sketch" to snap jagged mesh polyline vertices into clean orthogonal CAD rectangles.
8. Only use "add_edge_fillet" if the authentic IPT ground truth specifies fillets.

Return ONLY a JSON object specifying ONE optimal action:
{{
  "type": "detect_and_apply_rectangular_pattern" | "detect_and_apply_circular_pattern" | "refine_feature_details_from_mesh" | "tune_create_option" | "smooth_sketch_arcs" | "pattern_instances" | "add_cavity_pocket" | "fix_cut_holes" | "adjust_parameter" | "prune_feature" | "regularize_sketch" | "add_edge_fillet" | "add_edge_chamfer" | "reorder_features" | "add_ipt_feature",
  "details": {{
      "group_name": string (optional, e.g. "Through_Cuts" or "BasePlate"),
      "radius": float (optional),
      "distance": float (optional),
      "tolerance": float (optional, e.g. 0.4),
      "delta_z": float (optional, e.g. -0.2 or 0.2),
      "op": "join" | "cut" (optional)
  }},
  "reason": "Engineering justification explaining how this improves reward, reduces volume error, and conforms to Autodesk Inventor manufactured standards"
}}
"""
        text, provider_info = llm.call_provider(provider_name, prompt, timeout=40, json_mode=True)
        if not text:
            return None

        raw = text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            raw = raw[4:] if raw.lower().startswith("json") else raw
        try:
            return json.loads(raw)
        except Exception:
            start, end = raw.find("{"), raw.rfind("}")
            if start != -1 and end != -1:
                try:
                    return json.loads(raw[start:end + 1])
                except Exception:
                    pass
        return None

    def optimize(
        self,
        env: CADEnvironment,
        progress_cb: Optional[Callable[[int, int, Dict[str, Any], Dict[str, Any]], None]] = None,
    ) -> Dict[str, Any]:
        """Execute the reinforcement learning optimization loop under the time budget."""
        if self.live_inventor:
            env.live_inventor = True

        t0 = time.time()
        best_tree = copy.deepcopy(env.current_tree)
        best_state = env.get_state()
        best_reward = best_state["reward"]

        time_limit = self.time_budget_s

        print("\n" + "=" * 70)
        print(f"[RL-AGENT] Starting 1-Hour Hermes CAD Optimization Loop")
        print(f"[RL-AGENT] Backend:               {self.backend.upper()}")
        print(f"[RL-AGENT] Time Budget:           {time_limit:.0f}s ({time_limit / 3600.0:.2f} hours)")
        print(f"[RL-AGENT] Target Reward:         {self.target_reward:.1f}")
        print(f"[RL-AGENT] Live Inventor Harness: {'ENABLED' if self.live_inventor else 'DISABLED'}")
        print(f"[RL-AGENT] Baseline IoU:          {best_state['metrics']['iou']:.4f}")
        print(f"[RL-AGENT] Baseline Volume Error: {best_state['metrics']['vol_error_pct']}%")
        print(f"[RL-AGENT] Baseline Reward:       {best_reward:.1f}")
        if self.live_inventor and best_state['metrics'].get('live_inventor_available'):
            print(f"[RL-AGENT] Baseline Live Inv:     {best_state['metrics'].get('live_built_count', 0)} built, {best_state['metrics'].get('live_failed_count', 0)} failed (vol={best_state['metrics'].get('live_volume_mm3', 0.0)} mm³)")
        print("=" * 70 + "\n")

        episodes_log = []
        ep = 0

        while ep < self.max_episodes:
            ep += 1
            elapsed = time.time() - t0
            remaining = max(0.0, time_limit - elapsed)

            if remaining <= 0:
                print(f"[RL-AGENT] 1-Hour Time Budget Expired at episode {ep} ({elapsed:.1f}s elapsed).")
                break

            state = env.get_state()
            action = None

            # 1. Propose action via selected backend with experience replay
            if self.backend in ("hermes", "nousresearch", "nous-hermes"):
                action = self._propose_action_llm(state, "hermes")
            elif self.backend == "gemini":
                action = self._propose_action_llm(state, "gemini")
            elif self.backend == "auto":
                action = self._propose_action_llm(state, "hermes")
                if not action:
                    action = self._propose_action_llm(state, "gemini")

            # Fallback to guided policy search if LLM is unavailable or invalid
            if not action or not isinstance(action, dict) or "type" not in action:
                action = self._propose_action_policy_search(state)

            # 2. Step environment
            next_state, reward, done, info = env.apply_action(action)
            delta = info.get("delta_reward", 0.0)

            ep_data = {
                "episode": ep,
                "action": action.get("type"),
                "details": action.get("details", {}),
                "reason": action.get("reason", ""),
                "applied": info.get("applied", False),
                "accepted": info.get("accepted", False),
                "reward": reward,
                "delta_reward": delta,
                "iou": next_state["metrics"]["iou"],
                "vol_error_pct": next_state["metrics"]["vol_error_pct"],
                "recon_volume_mm3": next_state["metrics"]["recon_volume_mm3"],
                "f1_ipt": next_state["metrics"]["f1_ipt_score"],
                "live_built": info.get("live_built", 0),
                "live_failed": info.get("live_failed", 0),
                "live_ok": info.get("live_ok", False),
                "elapsed_s": round(time.time() - t0, 1),
            }
            episodes_log.append(ep_data)

            acc_str = "ACCEPTED" if info.get("accepted") else "REJECTED"
            live_str = ""
            if env.live_inventor and info.get("live_built", 0) + info.get("live_failed", 0) > 0:
                live_str = f" | Inv: {info.get('live_built', 0)} built, {info.get('live_failed', 0)} fail"
            print(f"[EP {ep:03d} | {elapsed:5.1f}s/{time_limit:.0f}s] Action: {action.get('type'):<18} | {acc_str:<8} | "
                  f"R={reward:5.1f} (d={delta:+5.1f}) | IoU={next_state['metrics']['iou']:.4f} | "
                  f"VolErr={next_state['metrics']['vol_error_pct']:5.2f}% | F1={next_state['metrics']['f1_ipt_score']:.3f}{live_str}", flush=True)

            if reward > best_reward:
                best_reward = reward
                best_tree = copy.deepcopy(env.current_tree)
                best_state = copy.deepcopy(next_state)

                # Save intermediate checkpoint
                if self.checkpoint_dir:
                    try:
                        ckpt_tree = self.checkpoint_dir / f"{env.initial_tree.part_id}_rl_best.tree.json"
                        ckpt_tree.write_text(json.dumps(best_tree.to_dict(), indent=2), encoding="utf-8")
                        ckpt_vba = self.checkpoint_dir / f"{env.initial_tree.part_id}_rl_best.vba"
                        ckpt_vba.write_text(emit_vba.emit(best_tree), encoding="utf-8")
                    except Exception:
                        pass

            if progress_cb:
                progress_cb(ep, self.max_episodes, next_state, action)

            # Stopping condition: reached target fidelity
            if done or (best_reward >= self.target_reward and best_state["metrics"]["vol_error_pct"] <= 1.5):
                print(f"\n[RL-AGENT] Target CAD fidelity reached at episode {ep}! (Reward: {best_reward:.1f}, VolErr: {best_state['metrics']['vol_error_pct']}%)")
                break

        total_duration = round(time.time() - t0, 2)
        print("\n" + "=" * 70)
        print("REINFORCEMENT LEARNING CAD OPTIMIZATION COMPLETED")
        print("=" * 70)
        print(f"Episodes Executed:     {ep}")
        print(f"Total Duration:        {total_duration:.1f}s ({total_duration / 60.0:.1f} minutes)")
        print(f"Best Reward:           {best_reward:.1f}")
        print(f"Final Volumetric IoU:  {best_state['metrics']['iou']:.4f}")
        print(f"Final Volume Error:    {best_state['metrics']['vol_error_pct']}%")
        print(f"Final Recon Volume:    {best_state['metrics']['recon_volume_mm3']:.1f} mm³ vs Target: {best_state['metrics']['mesh_volume_mm3']:.1f} mm³")
        print(f"IPT Feature Alignment: {best_state['metrics']['f1_ipt_score']:.4f}")
        if self.live_inventor and best_state['metrics'].get('live_inventor_available'):
            print(f"Live Inventor Status:  {best_state['metrics'].get('live_built_count', 0)} features built, {best_state['metrics'].get('live_failed_count', 0)} failed (Kernel volume: {best_state['metrics'].get('live_volume_mm3', 0.0)} mm³)")
        print("=" * 70 + "\n")

        # Build winning model in live Inventor and keep open in session only if explicitly requested
        if self.live_inventor and os.environ.get("CADGEN_RL_KEEP_OPEN") in ("1", "true", "yes"):
            print("[RL-AGENT] Building final winning model in live Autodesk Inventor (active session)...")
            try:
                final_live_res = env.test_in_live_inventor(best_tree, keep_open=True)
                print(f"[RL-AGENT] Live Inventor final build complete: {final_live_res.get('built', 0)} built, {final_live_res.get('failed', 0)} failed, volume={final_live_res.get('volume_mm3', 0.0)} mm³")
            except Exception as exc_inv:
                print(f"[RL-AGENT] Live Inventor final build note: {exc_inv}")

        # Persist learned trajectory to knowledge base so all future STLs benefit
        try:
            kb = get_knowledge_base()
            sig = kb.compute_mesh_signature(env.mesh)
            feat_sequence = []
            for g in best_tree.groups:
                for f in g.features:
                    feat_sequence.append(getattr(f, "kind", "extrusion"))
            kb.record_successful_trajectory(
                signature=sig,
                feature_kinds=feat_sequence,
                reward=best_reward,
                part_id=str(getattr(env.initial_tree, "part_id", "")),
                recipe_details={
                    "iou": best_state["metrics"]["iou"],
                    "vol_error_pct": best_state["metrics"]["vol_error_pct"],
                    "groups_count": len(best_tree.groups),
                    "has_fillets": any("fillet" in g.name.lower() or g.op == "dress" for g in best_tree.groups),
                    "live_built": best_state["metrics"].get("live_built_count", 0),
                    "live_ok": best_state["metrics"].get("live_inventor_ok", False),
                }
            )
        except Exception as exc_kb:
            print(f"[RL-AGENT] Note saving to knowledge base: {exc_kb}")

        return {
            "status": "success",
            "best_tree": best_tree,
            "best_metrics": best_state["metrics"],
            "best_reward": best_reward,
            "episodes": episodes_log,
            "duration_s": total_duration,
        }
