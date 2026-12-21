import pytest
import trimesh
import numpy as np
from pathlib import Path

from cadgen.core.geometry_classifier import detect_linear_pattern_mesh, classify_mesh
from cadgen.core.agentic_reconstructor import AgenticReconstructor
from cadgen.core.feature_validate import evaluate_reconstruction_quality
from cadgen.core.ir import Tree, Group, Prism


def test_linear_pattern_mesh_detection():
    """Verify that multi-component meshes like model_2011 are recognized as linear arrays."""
    stl_path = Path("automated_output/model_2011_body_01.stl")
    if not stl_path.is_file():
        pytest.skip("model_2011_body_01.stl not found in automated_output")

    m = trimesh.load(str(stl_path))
    pat = detect_linear_pattern_mesh(m)
    assert pat is not None, "Failed to detect linear pattern on 3-fin mesh"
    assert pat["count"] == 3
    assert pat["axis"] == "X"
    assert 3.0 < pat["step"] < 3.2
    assert pat["seed_comp"] is not None


def test_quality_gating_rejects_missing_surface_detail():
    """Verify that a high volume IoU with low feature completeness is rejected."""
    metrics = {
        "iou": 0.91,
        "feature_completeness": 0.45,  # Missing fine surface treads/grooves
        "pattern_completeness": 1.0,
        "missing_fraction": 0.08,
        "excess_fraction": 0.02,
    }
    res = evaluate_reconstruction_quality(metrics)
    assert res["verdict"] in ("REJECT", "DETAIL FAILURE")
    assert res["action"] == "REJECT"
    assert res["gated_rejection"] is True
    assert "surface/feature detail reconstruction is incomplete" in res["reason"]


def test_quality_gating_passes_complete_reconstruction():
    """Verify that a reconstruction with high IoU and high feature completeness passes."""
    metrics = {
        "iou": 0.92,
        "feature_completeness": 0.85,
        "pattern_completeness": 1.0,
        "missing_fraction": 0.04,
        "excess_fraction": 0.04,
    }
    res = evaluate_reconstruction_quality(metrics)
    assert res["verdict"] == "PASS"
    assert res["action"] == "ACCEPT"
    assert res["gated_rejection"] is False


def test_agentic_reconstructor_linear_pattern_hypothesis():
    """Verify AgenticReconstructor reconstructs model_2011 using linear_pattern strategy."""
    stl_path = Path("automated_output/model_2011_body_01.stl")
    if not stl_path.is_file():
        pytest.skip("model_2011_body_01.stl not found in automated_output")

    recon = AgenticReconstructor(use_llm=False, use_rl=False)
    res = recon.reconstruct(str(stl_path))
    assert res["strategy"] == "linear_pattern"
    assert len(res["tree"]["groups"]) == 1
    assert res["tree"]["groups"][0].get("pattern", {}).get("type") == "rectangular"
    assert "RectangularPatternFeatures" in res["vba"]
