"""
cad_workflow_prior.py
====================================================================
Human CAD Modeling Workflow Priors derived from CAD 1000 Hours and
Autodesk Inventor Part Datasets (449+ ground-truth models).

Captures:
  1. Standard Mechanical CAD Feature Sequencing:
     Base -> Primary Additive (Boss/Shaft) -> Primary Cuts (Bores/Holes) ->
     Secondary Cutouts (Pockets/Slots) -> Reinforcements (Ribs) ->
     Patterns (Circular/Rectangular) -> Dress-up (Fillets/Chamfers)
  2. Parent-Child Dependency Rules (e.g., Hole requires supporting Base/Boss).
  3. Primitive Preference Hierarchy (Native Hole > Extrude Cut, Pattern > Discrete Instances).
  4. Standard Parametric Dimension Naming Conventions.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple


#: Standard engineering feature sequence stages
CAD_STAGE_ORDER = [
    "01_Base",
    "02_Primary_Form",
    "03_Openings",
    "04_Secondary_Features",
    "05_Patterns",
    "06_Dressup",
]

#: Mapping from feature type to engineering stage
FEATURE_STAGE_MAP: Dict[str, str] = {
    "base_extrude": "01_Base",
    "base_revolve": "01_Base",
    "boss": "02_Primary_Form",
    "shaft": "02_Primary_Form",
    "hole": "03_Openings",
    "bore": "03_Openings",
    "through_hole": "03_Openings",
    "blind_hole": "03_Openings",
    "counterbore": "03_Openings",
    "pocket": "04_Secondary_Features",
    "slot": "04_Secondary_Features",
    "cutout": "04_Secondary_Features",
    "rib": "04_Secondary_Features",
    "stiffener": "04_Secondary_Features",
    "pattern": "05_Patterns",
    "circular_pattern": "05_Patterns",
    "rectangular_pattern": "05_Patterns",
    "fillet": "06_Dressup",
    "chamfer": "06_Dressup",
}

#: Transition likelihood matrix between consecutive CAD modeling operations
#: Learned from CAD 1000 Hours workflow events & 449+ Inventor .ipt trees
CAD_TRANSITION_PRIORS: Dict[str, Dict[str, float]] = {
    "base": {"boss": 0.45, "hole": 0.25, "pocket": 0.15, "fillet": 0.08, "rib": 0.07},
    "boss": {"hole": 0.50, "fillet": 0.22, "pattern": 0.15, "pocket": 0.08, "boss": 0.05},
    "hole": {"pattern": 0.42, "fillet": 0.28, "chamfer": 0.18, "pocket": 0.12},
    "pocket": {"pattern": 0.35, "hole": 0.25, "fillet": 0.25, "rib": 0.15},
    "rib": {"pattern": 0.48, "fillet": 0.32, "chamfer": 0.12, "hole": 0.08},
    "pattern": {"fillet": 0.55, "chamfer": 0.25, "hole": 0.12, "pocket": 0.08},
    "fillet": {"chamfer": 0.45, "fillet": 0.35, "end": 0.20},
    "chamfer": {"fillet": 0.30, "end": 0.70},
}


def get_standard_feature_name(
    feature_type: str,
    index: int,
    intent: Optional[str] = None
) -> str:
    """Generate professional, human-like engineering feature name.
    
    Examples:
      '01_Base_Plate'
      '02_Central_Boss'
      '03_Mounting_Holes'
      '05_CircularPattern_Holes'
      '06_Top_Edge_Fillet'
    """
    stage = FEATURE_STAGE_MAP.get(feature_type.lower(), "04_Secondary_Features")
    stage_prefix = stage.split("_")[0]
    
    clean_type = feature_type.replace("_", " ").title().replace(" ", "")
    if intent:
        clean_intent = intent.replace("_", " ").title().replace(" ", "")
        return f"{stage_prefix}_{clean_intent}"
    return f"{stage_prefix}_{clean_type}_{index:02d}"


def get_standard_parameter_name(
    feature_type: str,
    dimension_role: str,
    feature_idx: int = 1
) -> str:
    """Generate clean Inventor UserParameter names.
    
    Examples:
      'Base_Length', 'Base_Thickness', 'Boss_Diameter', 'Hole_Depth'
    """
    role_clean = dimension_role.replace("_", " ").title().replace(" ", "")
    type_clean = feature_type.replace("_", " ").title().replace(" ", "")
    if feature_idx == 1:
        return f"{type_clean}_{role_clean}"
    return f"{type_clean}_{feature_idx}_{role_clean}"


def validate_parent_child_rule(parent_type: Optional[str], child_type: str) -> Tuple[bool, str]:
    """Enforce physical CAD parent-child constraints.
    
    A hole cannot exist in empty space without a parent solid.
    A fillet cannot exist without a solid body.
    """
    c_type = child_type.lower()
    p_type = (parent_type or "").lower()

    if c_type in ("hole", "through_hole", "blind_hole", "counterbore", "pocket", "slot"):
        if not p_type or p_type in ("fillet", "chamfer"):
            return False, f"Subtractive feature '{c_type}' requires a solid parent body, got '{parent_type}'"

    if c_type in ("fillet", "chamfer"):
        if not p_type:
            return False, f"Dress-up feature '{c_type}' requires an existing solid body"

    if c_type == "pattern":
        if not p_type:
            return False, "Pattern feature requires a valid seed feature"

    return True, "Valid parent-child relationship"
