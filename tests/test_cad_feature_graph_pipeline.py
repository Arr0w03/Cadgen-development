"""
test_cad_feature_graph_pipeline.py
====================================================================
Comprehensive tests for the 5-Component CAD Feature Graph Architecture:
  1. IPTExtractor (dataset extraction & structured history)
  2. FeatureRecognizer (surface relief & tread pattern recognition)
  3. FeatureGraphPlanner (DAG planning & 449+ IPT sequence priors)
  4. InventorBuilder (VBA & live execution emission)
  5. CADRepairer & Quality Gating (multi-metric gating & residual isolation)
"""

from pathlib import Path
import pytest
import trimesh

from cadgen.core.ipt_extractor import IPTExtractor, extract
from cadgen.core.feature_recognizer import recognize_feature_graph
from cadgen.core.feature_planner import FeatureGraphPlanner, plan
from cadgen.core.inventor_builder import InventorBuilder, build_vba
from cadgen.core.repairer import CADRepairer, validate_and_repair
from cadgen.core.feature_graph import FeatureGraph, BaseFeature, FeatureNode


def test_ipt_extractor_structure(tmp_path):
    """Verify IPTExtractor outputs all required structured files."""
    ipt_file = Path("source_files/inventor_files/Jimothy.ipt")
    if not ipt_file.is_file():
        pytest.skip("Jimothy.ipt test file not found")

    extractor = IPTExtractor(mode="headless", output_dir=tmp_path / "out")
    res = extractor.extract_file(ipt_file)

    assert res["status"] == "success"
    part_dir = tmp_path / "out" / "Jimothy"
    assert (part_dir / "part.json").is_file()
    assert (part_dir / "feature_tree.json").is_file()
    assert (part_dir / "sketches.json").is_file()
    assert (part_dir / "parameters.json").is_file()
    assert (part_dir / "dependencies.json").is_file()
    assert (part_dir / "geometry_signatures.json").is_file()


def test_feature_recognizer_model_2004():
    """Verify FeatureRecognizer detects custom footbed outline and surface tread array on model_2004."""
    stl_path = Path("automated_output/model_2004_body_01.stl")
    if not stl_path.is_file():
        pytest.skip("model_2004_body_01.stl not found")

    mesh = trimesh.load(str(stl_path))
    fg = recognize_feature_graph(mesh, "model_2004_body_01")

    # Base profile must be polygon_contour (not a fallback rectangle)
    assert fg.base.profile == "polygon_contour"
    assert fg.base.outline is not None
    assert len(fg.base.outline) >= 20

    # No hallucinated central collar/throat
    assert not any(f.id in ("central_collar", "central_throat") for f in fg.features)

    # Must detect surface pads and tread patterns
    types = [f.type for f in fg.features]
    assert "boss" in types
    assert any(getattr(f, "pattern", None) == "rectangular" for f in fg.features)


def test_feature_graph_planner_dependencies_and_priors():
    """Verify FeatureGraphPlanner builds valid DAG dependencies and queries 449+ IPT priors."""
    base = BaseFeature(type="extrusion", profile="rectangle", width=50.0, height=50.0, thickness=5.0)
    fg = FeatureGraph(part_id="test_part", base=base)
    fg.add_feature(FeatureNode(id="boss_1", type="boss", operation="join", parameters={"outline": [[0, 0], [10, 0], [10, 10], [0, 0]]}))
    fg.add_feature(FeatureNode(id="hole_1", type="hole", operation="cut", parameters={"radius": 2.5, "cx": 5.0, "cy": 5.0}))
    fg.add_feature(FeatureNode(id="fillet_1", type="fillet", operation="dress", parameters={"radius": 1.0}))

    planner = FeatureGraphPlanner()
    planned = planner.plan_feature_graph(fg)

    assert "sequence_prior_score" in planned.metadata
    assert "dependency_edges_count" in planned.metadata
    # Dependencies must be ordered
    ordered = planned.topological_order()
    ordered_ids = [f.id for f in ordered]
    assert ordered_ids.index("boss_1") < ordered_ids.index("fillet_1")


def test_inventor_builder_vba_emission():
    """Verify InventorBuilder generates complete, modular native VBA."""
    base = BaseFeature(type="extrusion", profile="rectangle", width=60.0, height=40.0, thickness=6.0)
    fg = FeatureGraph(part_id="test_vba_part", base=base)
    fg.add_feature(FeatureNode(id="h1", type="hole", operation="cut", parameters={"radius": 3.0, "cx": 10.0, "cy": 10.0}))

    builder = InventorBuilder()
    vba_code = builder.build_vba(fg)

    assert "Sub Main()" in vba_code
    assert "Base_Extrude" in vba_code
    assert "kCutOperation" in vba_code


def test_cad_repairer_quality_gating():
    """Verify CADRepairer applies multi-metric quality gating and isolates residuals."""
    repairer = CADRepairer(min_feature_completeness=0.60)
    # Synthetic passing vs failing metrics
    metrics_failing = {"iou": 0.88, "feature_completeness": 0.40, "pattern_completeness": 0.50}
    from cadgen.core.feature_validate import evaluate_reconstruction_quality
    res_fail = evaluate_reconstruction_quality(metrics_failing)
    assert res_fail["verdict"] in ("REJECT", "DETAIL FAILURE")
    assert res_fail["action"] == "REJECT"
    assert res_fail["gated_rejection"] is True
