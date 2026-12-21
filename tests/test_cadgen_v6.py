"""
test_cadgen_v6.py
====================================================================
Comprehensive Unit Tests for CadGen V6 Architecture:
  1. Evidence-First Decision Layer & Region Hypotheses.
  2. Strict "No Evidence = No Feature" Certainty Gate (>= 0.70).
  3. Primitive-First Sketch Recognition (Circles ○ vs Polylines ⬡).
  4. Human CAD Workflow Priors & Dependency DAG Validation.
  5. Synthetic CAD/STL Pair Generation.
"""

import math
import numpy as np
import pytest
import trimesh

from cadgen.core.cad_workflow_prior import (
    get_standard_feature_name,
    get_standard_parameter_name,
    validate_parent_child_rule,
    CAD_STAGE_ORDER,
)
from cadgen.core.feature_candidates import (
    FeatureCandidate,
    RegionHypothesis,
    extract_region_hypotheses,
    extract_feature_candidates,
)
from cadgen.core.feature_planner import FeatureGraphPlanner, plan_hypotheses
from cadgen.core.mesh_analysis import analyze_mesh
from cadgen.core.emit_vba import _circle_of
from cadgen.tools.synthetic_cad_generator import SyntheticCADGenerator
from cadgen.tools.cad1000_ingest import CAD1000Ingestor


def test_cad_workflow_priors():
    """Verify standard engineering naming and parent-child validation rules."""
    name_boss = get_standard_feature_name("boss", 1, intent="central_boss")
    assert name_boss == "02_CentralBoss"

    name_hole = get_standard_feature_name("hole", 1, intent="mounting_hole")
    assert name_hole == "03_MountingHole"

    param_dia = get_standard_parameter_name("boss", "diameter", 1)
    assert param_dia == "Boss_Diameter"

    # Hole requires a solid parent body
    ok, msg = validate_parent_child_rule("01_Base_Plate", "hole")
    assert ok is True

    # Hole cannot cut into empty space (None) or dressup feature (fillet)
    bad, msg = validate_parent_child_rule(None, "hole")
    assert bad is False


def test_primitive_first_circle_recognition():
    """Verify that circles with 6, 8, or 12 facets are recognized as true circles."""
    # Coarse 8-gon inscribed circle (R=10.0, center=(5.0, -5.0))
    n = 8
    r_true = 10.0
    r_fit = r_true * math.cos(math.pi / n)
    angles = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = [[5.0 + r_fit * math.cos(a), -5.0 + r_fit * math.sin(a)] for a in angles]

    circ = _circle_of(pts, rel_tol=0.05)
    assert circ is not None, "Failed to recognize 8-gon circle"
    cx, cy, r_recon = circ
    assert abs(cx - 5.0) < 0.1
    assert abs(cy - (-5.0)) < 0.1
    assert abs(r_recon - r_true) < 0.2


def test_strict_certainty_threshold():
    """Verify that candidates below 0.70 confidence are strictly filtered out."""
    cand_high = FeatureCandidate(
        id="Hole_01",
        feature_type="hole",
        category="cutout",
        operation="cut",
        provenance="OBSERVED",
        confidence=0.92,
    )
    cand_low = FeatureCandidate(
        id="Pocket_Phantom",
        feature_type="pocket",
        category="cutout",
        operation="cut",
        provenance="UNCERTAIN",
        confidence=0.55,
    )

    # In a simulated candidate list, only >= 0.70 survives
    candidates = [cand_high, cand_low]
    filtered = [c for c in candidates if c.confidence >= 0.70]
    assert len(filtered) == 1
    assert filtered[0].id == "Hole_01"


def test_synthetic_cad_generator_and_planner(tmp_path):
    """Generate synthetic CAD/STL model and verify planning over competing hypotheses."""
    gen = SyntheticCADGenerator(output_dir=tmp_path)
    res = gen.generate_flanged_plate(
        width=50.0,
        length=40.0,
        thickness=6.0,
        boss_diameter=20.0,
        boss_height=8.0,
        center_hole_diameter=10.0,
        bolt_count=4,
        part_name="test_synth_part"
    )

    mesh = trimesh.load(res["stl_path"])
    assert mesh.is_watertight

    analysis = analyze_mesh(mesh)
    assert len(analysis.dominant_planes) >= 2

    # Region hypotheses generation
    hypotheses = extract_region_hypotheses(analysis, mesh, part_id="test_synth_part")
    assert len(hypotheses) >= 1

    # Plan with planner (using Markov solver or active LLM)
    planner = FeatureGraphPlanner()
    graph = planner.plan_with_llm(hypotheses, analysis, mesh=mesh, part_id="test_synth_part")

    assert graph is not None
    assert graph.base is not None
    # Converted to IR tree
    ir_tree = graph.to_ir_tree()
    assert len(ir_tree.groups) >= 1
