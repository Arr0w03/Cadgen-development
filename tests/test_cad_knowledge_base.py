"""
test_cad_knowledge_base.py
====================================================================
Unit tests for the CAD Design-Intent Knowledge Base and Sequence Model.
"""

import numpy as np
import pytest
import trimesh

from cadgen.core.cad_knowledge_base import CADKnowledgeBase, get_knowledge_base


def test_knowledge_base_singleton():
    kb1 = get_knowledge_base()
    kb2 = get_knowledge_base()
    assert kb1 is kb2
    assert kb1.total_scanned >= 400
    assert "Extrusion" in kb1.feature_freqs


def test_mesh_signature_computation():
    kb = get_knowledge_base()
    # Create a simple box mesh
    box = trimesh.creation.box(extents=[10.0, 20.0, 30.0])
    sig = kb.compute_mesh_signature(box)

    assert "volume_mm3" in sig
    assert "area_mm2" in sig
    assert "sphericity" in sig
    assert "elongation" in sig
    assert sig["components"] == 1
    assert sig["elongation"] == pytest.approx(30.0 / 10.0, rel=1e-2)


def test_sequence_scoring():
    kb = get_knowledge_base()
    # Standard realistic sequence: Extrusion -> Fillet -> Hole
    score_realistic = kb.score_feature_sequence(["Extrusion", "Fillet", "Hole"])
    # Random sequence
    score_random = kb.score_feature_sequence(["Thread", "Loft", "Delete Face"])

    assert isinstance(score_realistic, float)
    assert isinstance(score_random, float)
    # Extrusion -> Fillet is extremely common in the 450+ corpus
    assert score_realistic > score_random


def test_design_recipe_retrieval():
    kb = get_knowledge_base()

    # Highly elongated turned part
    turned_sig = {
        "elongation": 2.5,
        "max_circularity": 0.95,
        "components": 1,
    }
    recipe_turned = kb.retrieve_design_recipe(turned_sig)
    assert recipe_turned["category"] == "axisymmetric_turned"
    assert recipe_turned["recommended_base"] == "Revolution"

    # Multi-component pattern
    pattern_sig = {
        "elongation": 4.0,
        "max_circularity": 0.3,
        "components": 4,
    }
    recipe_pat = kb.retrieve_design_recipe(pattern_sig)
    assert recipe_pat["category"] == "patterned_array"
    assert "Rectangular Pattern" in recipe_pat["recipe"]
