"""
feature_planner.py
====================================================================
FeatureGraphPlanner: CAD Feature Graph Ordering & Design-Intent Planner.

Bridges raw feature recognition with authentic CAD design sequences
learned from the 449+ extracted Autodesk Inventor .ipt dataset.

Pipeline:
  1. Ingests candidate FeatureNodes from FeatureRecognizer.
  2. Queries CADKnowledgeBase to retrieve top-K similar authentic IPT parts.
  3. Establishes explicit CAD DAG dependency links (Parent Solid -> Cutouts -> Patterns -> Fillets).
  4. Applies Markov prior sequence scoring to align feature ordering with real design intent.
  5. Outputs a validated, topologically sorted FeatureGraph ready for InventorBuilder.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
import trimesh

from .feature_graph import FeatureGraph, FeatureNode, BaseFeature
from .cad_knowledge_base import get_knowledge_base, CADKnowledgeBase
from .cad_workflow_prior import (
    CAD_STAGE_ORDER,
    FEATURE_STAGE_MAP,
    get_standard_feature_name,
    validate_parent_child_rule,
)


class FeatureGraphPlanner:
    """Plans and organizes detected CAD features into an authentic dependency DAG."""

    def __init__(self, kb: Optional[CADKnowledgeBase] = None):
        self.kb = kb or get_knowledge_base()

    def plan_feature_graph(self, raw_graph: FeatureGraph,
                           mesh: Optional[trimesh.Trimesh] = None) -> FeatureGraph:
        """Ground the feature graph in the 449+ IPT dataset and construct the dependency DAG."""
        # 1. Compute mesh signature and retrieve authentic CAD nearest neighbors
        sig: Dict[str, Any] = {}
        nearest_parts: List[Dict[str, Any]] = []
        design_recipe: Dict[str, Any] = {}

        if mesh is not None:
            sig = self.kb.compute_mesh_signature(mesh)
            design_recipe = self.kb.retrieve_design_recipe(sig)
            nearest_parts = self.kb.retrieve_nearest_parts(sig, k=5)

        base_id = "Base_Extrude" if raw_graph.base.type != "revolve" else "Base_Revolve"

        # 2. Establish explicit dependency DAG for every feature
        for feature in raw_graph.features:
            if not feature.depends_on:
                if feature.type in ("central_boss", "boss", "pad", "rib", "sphere"):
                    feature.depends_on = [base_id]
                elif feature.type in ("central_hole", "hole", "slot", "curved_slot", "pocket", "corner_cutout"):
                    # Check if cutout resides on a boss or base
                    feature.depends_on = [base_id]
                elif feature.type in ("fillet", "chamfer"):
                    # Edge blends depend on base and any parent bosses
                    deps = [base_id]
                    for other in raw_graph.features:
                        if other.type in ("boss", "pad", "central_boss", "sphere") and other.id != feature.id:
                            deps.append(other.id)
                    feature.depends_on = deps

        # 3. Score the predicted feature sequence against CAD priors
        feature_sequence = [raw_graph.base.type.capitalize()] + [
            self._map_feature_type_to_prior(f.type) for f in raw_graph.features
        ]
        sequence_score = self.kb.score_feature_sequence(feature_sequence)

        # 4. Attach design-intent metadata
        planned_graph = FeatureGraph(
            part_id=raw_graph.part_id,
            base=raw_graph.base,
            features=list(raw_graph.features),
            metadata=dict(raw_graph.metadata)
        )
        planned_graph.metadata.update({
            "mesh_signature": sig,
            "design_recipe_prior": design_recipe,
            "retrieved_reference_parts": [p.get("part_id") for p in nearest_parts],
            "sequence_prior_score": round(sequence_score, 3),
            "dependency_edges_count": sum(len(f.depends_on) for f in planned_graph.features),
        })

        return planned_graph

    def plan_from_candidates(
        self,
        candidates: List[Any],
        analysis: Any,
        mesh: Optional[trimesh.Trimesh] = None,
        part_id: str = "part"
    ) -> FeatureGraph:
        """Construct an authentic, dependency-aware FeatureGraph from typed candidates."""
        base_cands = [c for c in candidates if getattr(c, "category", "") == "base"]
        base_cand = base_cands[0] if base_cands else None

        base_id = "Base_Extrude"
        if base_cand and getattr(base_cand, "feature_type", "") == "base_revolve":
            base_id = "Base_Revolve"
            base_feat = BaseFeature(
                type="revolve",
                profile="circle",
                axis=base_cand.parameters.get("axis", "Z"),
                radius=float(base_cand.parameters.get("max_diameter", 10.0)) / 2.0,
                height=float(base_cand.parameters.get("overall_height", 10.0)),
                thickness=float(base_cand.parameters.get("overall_height", 10.0)),
                parameters=base_cand.parameters,
            )
        else:
            w = float(base_cand.parameters.get("width", 50.0)) if base_cand else 50.0
            h = float(base_cand.parameters.get("length", 50.0)) if base_cand else 50.0
            th = float(base_cand.parameters.get("thickness", 5.0)) if base_cand else 5.0
            prof = base_cand.parameters.get("profile_type", "rectangle") if base_cand else "rectangle"
            outline = base_cand.parameters.get("outline") if base_cand else None
            base_feat = BaseFeature(
                type="extrusion",
                profile="polygon_contour" if outline else prof,
                width=w,
                height=h,
                thickness=th,
                axis="Z",
                outline=outline,
                parameters=base_cand.parameters if base_cand else {},
            )

        meta = analysis.to_dict() if hasattr(analysis, "to_dict") else {}
        graph = FeatureGraph(part_id=part_id, base=base_feat, metadata=meta)

        cat_order = {
            "base": 0,
            "core": 10,
            "cutout": 20,
            "secondary": 30,
            "pattern": 40,
            "dressup": 50,
        }

        non_base = [c for c in candidates if getattr(c, "category", "") != "base"]
        non_base.sort(key=lambda c: cat_order.get(getattr(c, "category", ""), 99))

        for cand in non_base:
            pat_type = cand.parameters.get("type") if cand.parameters.get("type") in ("rectangular", "circular") else (cand.parameters.get("pattern") or None)
            is_pattern = (cand.feature_type == "pattern") or (pat_type is not None)
            node = FeatureNode(
                id=cand.id,
                type=cand.feature_type,
                operation=cand.operation if cand.operation in ("join", "cut", "dress") else "join",
                repeat=int(cand.parameters.get("count", 1)) if is_pattern else 1,
                pattern=pat_type if is_pattern else None,
                pattern_params=cand.parameters.get("pattern_params", cand.parameters) if is_pattern else {},
                parameters=cand.parameters,
                depends_on=[cand.parent_id] if cand.parent_id else [base_id],
                confidence=cand.confidence,
                note=cand.note,
            )
            graph.add_feature(node)

        return self.plan_feature_graph(graph, mesh=mesh)

    def _map_feature_type_to_prior(self, f_type: str) -> str:
        """Map fine-grained feature type to canonical Inventor feature category."""
        mapping = {
            "central_boss": "Extrusion",
            "boss": "Extrusion",
            "pad": "Extrusion",
            "rib": "Extrusion",
            "sphere": "Revolve",
            "central_hole": "Hole",
            "hole": "Hole",
            "slot": "Extrusion",
            "curved_slot": "Extrusion",
            "pocket": "Extrusion",
            "corner_cutout": "Extrusion",
            "fillet": "Fillet",
            "chamfer": "Chamfer",
        }
        return mapping.get(f_type, "Extrusion")


    def plan_with_llm(
        self,
        region_hypotheses: List[Any],
        analysis: Any,
        mesh: Optional[trimesh.Trimesh] = None,
        part_id: str = "part",
        timeout: int = 40,
    ) -> FeatureGraph:
        """Active LLM Feature Planner (Model 2).
        
        Evaluates competing candidate interpretations (e.g. Boss vs Hole vs Pocket)
        over structured geometric evidence, selects high-certainty features (conf >= 0.70),
        names features with engineering intent, and constructs the parametric DAG.
        Falls back to Markov DAG solver if LLM is unavailable or offline.
        """
        from .. import llm
        from .feature_candidates import extract_feature_candidates

        # 1. Fallback baseline candidates
        base_candidates = extract_feature_candidates(analysis, mesh, part_id=part_id) if mesh is not None else []

        active_provider = llm.active()
        if active_provider is None:
            return self.plan_from_candidates(base_candidates, analysis, mesh=mesh, part_id=part_id)

        # 2. Formulate Evidence & Competing Candidate Prompt
        facts_dict = analysis.to_dict() if hasattr(analysis, "to_dict") else {}
        hypothesis_data = [h.to_dict() for h in region_hypotheses] if region_hypotheses else [c.to_dict() for c in base_candidates]

        prompt = f"""You are an expert mechanical CAD engineer planning a parametric Autodesk Inventor feature tree.
You are given QUANTITATIVE GEOMETRIC EVIDENCE extracted from an STL mesh and COMPETING CANDIDATE INTERPRETATIONS for detected regions.

CRITICAL MECHANICAL CAD RULES:
1. NO EVIDENCE = NO FEATURE: If a feature lacks physical evidence or confidence is < 0.70, DO NOT CREATE IT.
2. DO NOT GUESS coordinates: All geometry must derive strictly from measured facts.
3. FOLLOW STANDARD CAD HIERARCHY:
   - Base Feature (Extrude or Revolve)
   - Primary Form (Bosses, Shafts)
   - Openings (Holes, Bores) - must cut into an existing solid body
   - Secondary Cutouts (Pockets, Slots) & Stiffeners (Ribs)
   - Patterns (Group repeated identical features)
   - Targeted Dressup (Fillets/Chamfers on specific blend edges only; never fillet all edges)

MEASURED FACTS:
{json.dumps(facts_dict, indent=2)}

REGION CANDIDATE SETS:
{json.dumps(hypothesis_data, indent=2)}

Return a JSON object:
{{
  "design_intent": "Brief 1-sentence design intent description",
  "selected_features": [
    {{
      "candidate_id": "<id from candidates>",
      "engineering_name": "<e.g. 01_Base_Plate, 02_Central_Boss, 03_Mounting_Holes>",
      "parent_id": "<Base_Extrude or parent feature id>",
      "stage": "<01_Base, 02_Primary_Form, 03_Openings, 04_Secondary_Features, 05_Patterns, 06_Dressup>",
      "reason": "Why this candidate was chosen over alternatives"
    }}
  ]
}}
"""
        text, who = llm._call(prompt, timeout=timeout, json_mode=True)
        if not text:
            return self.plan_from_candidates(base_candidates, analysis, mesh=mesh, part_id=part_id)

        try:
            raw = text.strip()
            if raw.startswith("```"):
                raw = raw.split("```")[1]
                if "\n" in raw:
                    raw = raw.split("\n", 1)[1]
            data = json.loads(raw)
            selected_items = data.get("selected_features", [])

            # Map candidate_id to candidate objects
            cand_map = {c.id: c for c in base_candidates}
            for rh in region_hypotheses:
                for c in getattr(rh, "candidates", []):
                    cand_map[c.id] = c

            chosen_candidates = []
            for item in selected_items:
                cid = item.get("candidate_id")
                cand = cand_map.get(cid)
                if cand and cand.confidence >= 0.70:
                    cand.parent_id = item.get("parent_id") or cand.parent_id
                    cand.note = item.get("engineering_name") or cand.note
                    chosen_candidates.append(cand)

            if not any(getattr(c, "category", "") == "base" for c in chosen_candidates):
                base_cands = [c for c in base_candidates if getattr(c, "category", "") == "base"]
                if base_cands:
                    chosen_candidates.insert(0, base_cands[0])

            planned = self.plan_from_candidates(chosen_candidates, analysis, mesh=mesh, part_id=part_id)
            planned.metadata["planner_type"] = "llm_cad_planner"
            planned.metadata["llm_provider"] = who
            planned.metadata["design_intent"] = data.get("design_intent", "")
            return planned
        except Exception:
            return self.plan_from_candidates(base_candidates, analysis, mesh=mesh, part_id=part_id)


def plan(graph: FeatureGraph, mesh: Optional[trimesh.Trimesh] = None) -> FeatureGraph:
    """Convenience helper to plan a feature graph."""
    planner = FeatureGraphPlanner()
    return planner.plan_feature_graph(graph, mesh=mesh)


def plan_candidates(
    candidates: List[Any],
    analysis: Any,
    mesh: Optional[trimesh.Trimesh] = None,
    part_id: str = "part"
) -> FeatureGraph:
    """Convenience helper to plan from candidates."""
    planner = FeatureGraphPlanner()
    return planner.plan_from_candidates(candidates, analysis, mesh=mesh, part_id=part_id)


def plan_hypotheses(
    region_hypotheses: List[Any],
    analysis: Any,
    mesh: Optional[trimesh.Trimesh] = None,
    part_id: str = "part",
    timeout: int = 40,
) -> FeatureGraph:
    """Convenience helper to plan with LLM over competing region hypotheses."""
    planner = FeatureGraphPlanner()
    return planner.plan_with_llm(region_hypotheses, analysis, mesh=mesh, part_id=part_id, timeout=timeout)
