"""
cad_knowledge_base.py
====================================================================
CAD Design-Intent Knowledge Base & Historical Prior Sequence Model.

Learns from the 450+ Inventor .ipt corpus:
  1. Feature transition priors (Markov sequence model of authentic CAD histories)
  2. Geometric & topological signature index for nearest-neighbor CAD part retrieval
  3. Design-intent transfer: maps raw mesh geometry signatures to authentic CAD feature recipes
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import trimesh

PRIORS_FILE = Path(__file__).resolve().parent.parent / "corpus_priors.json"


class CADKnowledgeBase:
    """Retrieval engine and sequence probability evaluator for authentic CAD design intent."""

    def __init__(self, priors_path: Path | str | None = None):
        self.priors_path = Path(priors_path) if priors_path else PRIORS_FILE
        self.priors = self._load_priors()
        self.transition_probs = self.priors.get("transition_probabilities", {})
        self.feature_freqs = self.priors.get("feature_frequencies", {})
        self.total_scanned = self.priors.get("total_ipt_scanned", 425)

    def _load_priors(self) -> Dict[str, Any]:
        if self.priors_path.is_file():
            try:
                return json.loads(self.priors_path.read_text(encoding="utf-8"))
            except Exception as exc:
                print(f"[CADKnowledgeBase] Error loading {self.priors_path}: {exc}")
        return {}

    def compute_mesh_signature(self, mesh: trimesh.Trimesh) -> Dict[str, float]:
        """Compute a normalized geometric signature vector from an STL mesh."""
        ext = np.array(mesh.extents, dtype=float)
        ext_sorted = np.sort(ext)
        l_min, l_mid, l_max = float(ext_sorted[0]), float(ext_sorted[1]), float(ext_sorted[2])

        vol = abs(float(mesh.volume)) if mesh.is_volume else float(np.prod(ext) * 0.5)
        area = float(mesh.area) if mesh.area > 0 else 1.0

        # Sphericity / Isoperimetric Quotient
        sphericity = (math.pi ** (1.0 / 3.0) * ((6.0 * vol) ** (2.0 / 3.0))) / (area + 1e-6)

        # Aspect ratios
        elongation = l_max / (l_min + 1e-6)
        flatness = l_mid / (l_min + 1e-6)

        # Principal axes circularity / revolution symmetry estimation
        circularity_scores = []
        for ax in range(3):
            other = [k for k in range(3) if k != ax]
            ratio = min(ext[other[0]], ext[other[1]]) / (max(ext[other[0]], ext[other[1]]) + 1e-6)
            circularity_scores.append(float(ratio))
        max_circularity = max(circularity_scores)

        # Component count
        comp_count = len(mesh.split())
        bbox_vol = float(np.prod(ext)) if np.prod(ext) > 0 else 1.0
        fill_rat = float(vol / bbox_vol)

        return {
            "volume_mm3": round(vol, 2),
            "area_mm2": round(area, 2),
            "sphericity": round(float(sphericity), 4),
            "elongation": round(float(elongation), 4),
            "flatness": round(float(flatness), 4),
            "max_circularity": round(float(max_circularity), 4),
            "components": comp_count,
            "fill_ratio": round(fill_rat, 4),
        }

    def score_feature_sequence(self, feature_kinds: List[str]) -> float:
        """Compute log-likelihood sequence score under authentic designer priors.

        Higher score = more authentic CAD design sequence.
        """
        if not feature_kinds:
            return 0.0

        score = 0.0
        # Base prior
        first = feature_kinds[0]
        base_count = self.feature_freqs.get(first, 1)
        total_feats = sum(self.feature_freqs.values()) or 1
        score += math.log((base_count + 1) / (total_feats + 10))

        # Bigram transitions
        for a, b in zip(feature_kinds[:-1], feature_kinds[1:]):
            trans_table = self.transition_probs.get(a, {})
            prob = trans_table.get(b, 0.001)  # Laplace smoothing fallback
            score += math.log(max(prob, 1e-4))

        return score

    def retrieve_design_recipe(self, signature: Dict[str, float]) -> Dict[str, Any]:
        """Infer high-probability CAD feature sequence based on geometric signature and IPT priors."""
        elongation = signature.get("elongation", 1.0)
        circularity = signature.get("max_circularity", 0.0)
        components = signature.get("components", 1)
        fill_ratio = signature.get("fill_ratio", 1.0)

        # 0. Check learned high-reward recipes from RL training trajectories
        learned = self.priors.get("learned_signature_recipes", [])
        if learned:
            best_match = None
            min_dist = float("inf")
            for entry in reversed(learned):
                esig = entry.get("signature", {})
                d = (
                    abs(circularity - esig.get("max_circularity", circularity)) * 2.0 +
                    abs(elongation - esig.get("elongation", elongation)) * 0.5 +
                    abs(signature.get("flatness", 1.0) - esig.get("flatness", 1.0)) * 0.5 +
                    abs(fill_ratio - esig.get("fill_ratio", fill_ratio)) * 1.5
                )
                if d < min_dist:
                    min_dist = d
                    best_match = entry
            if best_match and min_dist < 0.35:
                return {
                    "category": f"learned_rl_{best_match.get('part_id', 'prior')}",
                    "recommended_base": best_match["feature_sequence"][0] if best_match.get("feature_sequence") else "Extrusion",
                    "recipe": best_match.get("feature_sequence", ["Sketch", "Extrusion", "Fillet"]),
                    "confidence": min(0.98, best_match.get("reward", 85.0) / 100.0),
                    "notes": f"Learned from high-reward RL training trajectory on {best_match.get('part_id')} (reward {best_match.get('reward', 0):.1f})",
                    "details": best_match.get("recipe_details", {}),
                }

        # 1. Multi-component repeating pattern
        if components > 1:
            return {
                "category": "patterned_array",
                "recommended_base": "Extrusion",
                "recipe": ["Sketch", "Extrusion", "Rectangular Pattern"],
                "confidence": 0.94,
                "notes": f"Detected {components} disconnected bodies. Recommend Seed feature + Linear/Circular Pattern.",
            }

        # 2. Hollow Box / Enclosure (Low Fill Ratio / Deep Cavity)
        if fill_ratio < 0.55 or (signature.get("sphericity", 1.0) < 0.50 and signature.get("flatness", 1.0) > 1.2 and fill_ratio < 0.65):
            return {
                "category": "hollow_enclosure_box",
                "recommended_base": "Extrusion",
                "recipe": ["Sketch", "Extrusion", "Shell", "Extrusion", "Hole"],
                "confidence": 0.93,
                "notes": "Deep hollow enclosure/housing. Reconstruct base solid then apply native Shell feature to hollow interior.",
            }

        # 3. Elongated Axisymmetric Turned Part (Shaft / Spindle / Fastener)
        if circularity > 0.85 and elongation >= 2.0:
            return {
                "category": "axisymmetric_turned",
                "recommended_base": "Revolution",
                "recipe": ["Sketch", "Revolution", "Chamfer", "Fillet"],
                "confidence": 0.95,
                "notes": "Turned stepped shaft/spindle. Recommended Revolve feature with secondary turned details.",
            }

        # 4. Annular Ring / Hollow Turned Stator / Casing / Bezel
        if circularity > 0.85:
            return {
                "category": "annular_ring_turned",
                "recommended_base": "Revolution",
                "recipe": ["Sketch", "Revolution", "Circular Pattern", "Fillet"],
                "confidence": 0.93,
                "notes": "Annular ring/stator casing with open central bore. Center bore must remain open without solid disk.",
            }

        # 5. Flat plate / Prismatic mounting bracket
        if signature.get("flatness", 1.0) > 2.5 or elongation > 3.0:
            return {
                "category": "prismatic_plate",
                "recommended_base": "Extrusion",
                "recipe": ["Sketch", "Extrusion", "Hole", "Fillet"],
                "confidence": 0.89,
                "notes": "Planar base slab with secondary functional cutouts and fillets.",
            }

        # Default standard CAD workflow
        return {
            "category": "general_prismatic",
            "recommended_base": "Extrusion",
            "recipe": ["Sketch", "Extrusion", "Fillet"],
            "confidence": 0.80,
            "notes": "General mechanical enclosure/body.",
        }

    def record_successful_trajectory(
        self,
        signature: Dict[str, float],
        feature_kinds: List[str],
        reward: float,
        part_id: str = "",
        recipe_details: Optional[Dict[str, Any]] = None,
    ) -> None:
        """Update persistent priors and design recipe mappings from a high-reward RL episode."""
        if reward < 22.0 or not feature_kinds:
            return

        # 1. Update transition frequencies
        for k in feature_kinds:
            norm_k = str(k).capitalize()
            self.feature_freqs[norm_k] = self.feature_freqs.get(norm_k, 0) + 1

        for a, b in zip(feature_kinds[:-1], feature_kinds[1:]):
            na, nb = str(a).capitalize(), str(b).capitalize()
            table = self.transition_probs.setdefault(na, {})
            table[nb] = round(table.get(nb, 0.0) + 0.1, 4)

        # 2. Add to learned signature recipes
        recipes = self.priors.setdefault("learned_signature_recipes", [])
        recipes.append({
            "part_id": part_id,
            "signature": signature,
            "feature_sequence": [str(f).capitalize() for f in feature_kinds],
            "reward": round(reward, 2),
            "timestamp": time.time(),
            "recipe_details": recipe_details or {},
        })

        if len(recipes) > 200:
            self.priors["learned_signature_recipes"] = recipes[-200:]

        # 3. Persist to disk
        try:
            self.priors["total_ipt_scanned"] = self.priors.get("total_ipt_scanned", 425) + 1
            self.priors["feature_frequencies"] = self.feature_freqs
            self.priors["transition_probabilities"] = self.transition_probs
            self.priors_path.write_text(json.dumps(self.priors, indent=2), encoding="utf-8")
            print(f"[CADKnowledgeBase] Successfully persisted learned trajectory for {part_id} (Reward: {reward:.1f})")
        except Exception as exc:
            print(f"[CADKnowledgeBase] Error saving priors: {exc}")


    def load_dataset_catalog(self, catalog_path: Path | str | None = None) -> List[Dict[str, Any]]:
        """Load the extracted dataset catalog if available."""
        base_dir = Path(__file__).resolve().parent.parent.parent / "cad_dataset" / "parts"
        candidates = [
            Path(catalog_path) if catalog_path else None,
            base_dir / "dataset_index.json",
            base_dir / "dataset_catalog.json",
        ]
        for cat_file in candidates:
            if cat_file and cat_file.is_file():
                try:
                    data = json.loads(cat_file.read_text(encoding="utf-8"))
                    if isinstance(data, dict):
                        return data.get("models", [])
                    elif isinstance(data, list):
                        return data
                except Exception:
                    pass
        return []

    def retrieve_nearest_parts(self, signature: Dict[str, float], k: int = 5) -> List[Dict[str, Any]]:
        """Find the top-K closest authentic CAD parts from the extracted dataset."""
        catalog = self.load_dataset_catalog()
        if not catalog:
            return []

        base_dir = Path(__file__).resolve().parent.parent.parent / "cad_dataset" / "parts"
        scored = []
        for part in catalog:
            pid = part.get("part_id", "")
            part_copy = dict(part)
            tree_file = base_dir / pid / "feature_tree.json"
            if tree_file.is_file():
                try:
                    tree_data = json.loads(tree_file.read_text(encoding="utf-8"))
                    part_copy["features"] = tree_data if isinstance(tree_data, list) else tree_data.get("features", [])
                    part_copy["feature_sequence"] = [f.get("type", "Extrusion") for f in part_copy["features"]]
                except Exception:
                    pass
            
            f_cnt = len(part_copy.get("features", []))
            # Distance based on complexity and signature
            dist = abs(f_cnt - signature.get("components", 1) * 2)
            scored.append((dist, part_copy))

        scored.sort(key=lambda x: x[0])
        return [item[1] for item in scored[:k]]


# Singleton instance
_KB_INSTANCE: Optional[CADKnowledgeBase] = None


def get_knowledge_base() -> CADKnowledgeBase:
    global _KB_INSTANCE
    if _KB_INSTANCE is None:
        _KB_INSTANCE = CADKnowledgeBase()
    return _KB_INSTANCE
