"""
model_selection.py
====================================================================
Detailed Model Selection Policy for CadGen CAD Reconstruction.

User Mandate:
"and for all the future model changes take some detail one"

This module enforces detailed/complex mechanical model selection across
all automated suites, benchmark gates, RL agent trials, and CAD tests.

Criteria for Detailed Models:
  1. High Feature Richness: Minimum 8+ total features (preferably 10-50+).
  2. Multi-Group Complexity: Minimum 4+ distinct feature groups (e.g., BasePlate,
     Through-Cuts, Multi-tier Pockets, Rib Structures, Boss Arrays, Patterns).
  3. Geometric Diversity: Models with combinations of extrusions, cuts, holes,
     circular patterns, rectangular patterns, stepped reliefs, or secondary bodies.
  4. Trivial Model Exclusion: Disqualifies simple boxes, flat plates, and single-cylinder
     prisms with < 5 features.
"""

import os
import json
import glob
from typing import List, Dict, Any, Optional


def is_detailed_model(tree_data: Dict[str, Any], min_groups: int = 4, min_features: int = 8) -> bool:
    """Check if a candidate model meets the complexity policy."""
    groups = tree_data.get("groups", [])
    if len(groups) < min_groups:
        return False
        
    total_features = sum(len(g.get("features", [])) for g in groups)
    if total_features < min_features:
        return False
        
    # Check for non-trivial operations (cuts, joins, patterns, reliefs)
    ops = set(g.get("op", "") for g in groups)
    has_subtractive = "cut" in ops or any("hole" in g.get("name", "").lower() for g in groups)
    has_additive = "join" in ops or any("boss" in g.get("name", "").lower() or "rib" in g.get("name", "").lower() for g in groups)
    
    return bool(has_subtractive or has_additive or len(groups) >= 6)


def get_detailed_models_catalog(corpus_dir: str = "cadgen_corpus",
                               min_groups: int = 4,
                               min_features: int = 8) -> List[Dict[str, Any]]:
    """Scan the corpus and return detailed models ranked by complexity."""
    candidates = []
    tree_files = glob.glob(os.path.join(corpus_dir, "*.tree.json"))
    
    for tf in tree_files:
        basename = os.path.basename(tf)
        if "_refined" in basename or "_rl" in basename:
            continue
            
        part_id = basename.replace(".tree.json", "")
        try:
            with open(tf, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            continue
            
        groups = data.get("groups", [])
        total_features = sum(len(g.get("features", [])) for g in groups)
        
        if is_detailed_model(data, min_groups=min_groups, min_features=min_features):
            candidates.append({
                "part_id": part_id,
                "tree_path": tf,
                "group_count": len(groups),
                "feature_count": total_features,
                "ops": list(set(g.get("op", "") for g in groups)),
                "kinds": list(set(g.get("kind", g.get("name", "")) for g in groups)),
                "description": data.get("description", "Detailed Mechanical Component")
            })
            
    # Sort descending by complexity: feature count, then group count
    candidates.sort(key=lambda c: (c["feature_count"], c["group_count"]), reverse=True)
    return candidates


if __name__ == "__main__":
    catalog = get_detailed_models_catalog()
    print(f"Discovered {len(catalog)} detailed models matching complexity policy:")
    for i, c in enumerate(catalog[:15], 1):
        print(f"  {i}. {c['part_id']}: {c['feature_count']} features, {c['group_count']} groups | {c['kinds'][:4]}")
