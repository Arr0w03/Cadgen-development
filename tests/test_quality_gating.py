"""
test_quality_gating.py
====================================================================
Unit tests for the three-tier quality gating and volumetric residual diagnostics.
"""

import numpy as np
import pytest
import trimesh

from cadgen.core.feature_validate import evaluate_reconstruction_quality, compute_volumetric_residuals
from cadgen.core.ir import Tree, Group, Plate


def test_quality_gate_tiers():
    # Tier 1: PASS (>= 0.85)
    pass_eval = evaluate_reconstruction_quality({"iou": 0.92, "missing_fraction": 0.05, "excess_fraction": 0.03})
    assert pass_eval["verdict"] == "PASS"
    assert pass_eval["action"] == "ACCEPT"
    assert not pass_eval["gated_rejection"]

    # Tier 2: MARGINAL (0.60 <= IoU < 0.85)
    marginal_eval = evaluate_reconstruction_quality({"iou": 0.72, "missing_fraction": 0.20, "excess_fraction": 0.08})
    assert marginal_eval["verdict"] == "MARGINAL"
    assert marginal_eval["action"] == "REVIEW"
    assert not marginal_eval["gated_rejection"]

    # Tier 3: REJECT (< 0.60)
    reject_eval = evaluate_reconstruction_quality({"iou": 0.2678, "missing_fraction": 0.73, "excess_fraction": 0.04})
    assert reject_eval["verdict"] == "REJECT"
    assert reject_eval["action"] == "REJECT"
    assert reject_eval["gated_rejection"] is True


def test_compute_volumetric_residuals():
    # Source mesh is 100 x 100 x 20
    mesh = trimesh.creation.box(extents=[100.0, 100.0, 20.0])

    # Reconstructed tree is only 50 x 50 x 20 (half-size plate)
    tree = Tree(part_id="test_part")
    tree.groups.append(Group(
        name="BasePlate",
        op="base",
        features=[Plate(width=50.0, depth=50.0, thickness=20.0, cx=0.0, cy=0.0, cz=0.0)]
    ))

    diag = compute_volumetric_residuals(tree, mesh, sample_points=10000)
    assert diag["mesh_volume_mm3"] > 0
    assert diag["recon_volume_mm3"] > 0
    assert diag["missing_volume_mm3"] > 0
    # The reconstruction missed roughly 75% of the volume
    assert diag["missing_ratio"] > 0.60
    assert len(diag["residual_regions"]) > 0
