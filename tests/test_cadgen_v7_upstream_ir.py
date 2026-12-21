"""
test_cadgen_v7_upstream_ir.py
====================================================================
Unit tests for CadGen V7:
  - SurfaceGraph (connected planar and freeform surface patch segmentation)
  - ContourGraph (nested 2D containment DAG and depth-verified through hole test)
  - DepthGraph (vertical stratum management along dominant axis)
  - Pre-emission geometric sanity gate & _circle_of sanity checks
  - Triple-score candidate evaluation (recognition_confidence, geometry_fit, mesh_support)
"""

import math
import numpy as np
import pytest
import trimesh
from shapely.geometry import Polygon, box

from cadgen.core.surface_graph import build_surface_graph, SurfaceGraph
from cadgen.core.contour_graph import (
    build_contour_graph_from_polygons,
    verify_loop_through_penetration,
    ContourGraph
)
from cadgen.core.depth_graph import build_depth_graph, DepthGraph
from cadgen.core.emit_vba import _circle_of, pre_emission_sanity_gate
from cadgen.core.feature_validate import evaluate_candidate_triple
from cadgen.core.ir import Tree, Group, Prism, Hole


def test_surface_graph_box():
    """Test SurfaceGraph on a simple box mesh."""
    mesh = trimesh.creation.box(extents=[100.0, 50.0, 10.0])
    sg = build_surface_graph(mesh)
    assert isinstance(sg, SurfaceGraph)
    assert len(sg.patches) >= 6
    planar_patches = sg.get_planar_patches(min_area=50.0)
    assert len(planar_patches) >= 6
    base_patch = sg.get_base_patch(axis=2)
    assert base_patch is not None
    assert base_patch.normal[2] < -0.85
    top_plateaus = sg.get_top_plateaus(axis=2)
    assert len(top_plateaus) >= 1
    assert top_plateaus[0].normal[2] > 0.85


def test_contour_graph_containment():
    """Test ContourGraph nested containment: outer boundary -> island -> engraving."""
    outer = box(0, 0, 100, 100)
    inner_island = box(20, 20, 80, 80)
    inner_vein = box(40, 40, 60, 60)

    cg = build_contour_graph_from_polygons(
        [outer, inner_island, inner_vein],
        z_from=0.0,
        z_to=5.0
    )
    assert len(cg.nodes) == 3
    outer_nodes = cg.get_outer_boundaries()
    assert len(outer_nodes) == 1
    assert outer_nodes[0].level == 0

    raised_nodes = cg.get_raised_regions()
    assert len(raised_nodes) >= 1
    # Check parent-child linkage
    assert len(outer_nodes[0].children_ids) >= 1


def test_depth_graph_strata():
    """Test DepthGraph decomposition on a stepped slab."""
    box1 = trimesh.creation.box(extents=[100.0, 50.0, 5.0])
    box1.apply_translation([0, 0, 2.5])
    box2 = trimesh.creation.box(extents=[60.0, 30.0, 5.0])
    box2.apply_translation([0, 0, 7.5])
    mesh = trimesh.util.concatenate([box1, box2])

    dg = build_depth_graph(mesh, axis_idx=2)
    assert isinstance(dg, DepthGraph)
    assert len(dg.strata) >= 2
    base_strat = dg.get_base_stratum()
    assert base_strat is not None
    assert base_strat.z_from == pytest.approx(0.0, abs=0.1)


def test_circle_of_rejects_huge_radius_arc():
    """Verify that _circle_of strictly rejects curved arcs with huge radii (the model_3063 bug)."""
    # A slightly curved strip (small span, but large fitted circle radius)
    xs = np.linspace(-10, 10, 25)
    # y = R - sqrt(R^2 - x^2) for R = 300 mm
    R_fake = 300.0
    ys = R_fake - np.sqrt(R_fake**2 - xs**2)
    pts_top = np.column_stack([xs, ys])
    pts_bottom = np.column_stack([xs[::-1], ys[::-1] - 2.0])
    polygon_points = np.vstack([pts_top, pts_bottom])

    res = _circle_of(polygon_points.tolist())
    assert res is None, "Curved strip must NOT be classified as a full circle!"


def test_circle_of_accepts_true_circle():
    """Verify that _circle_of accepts genuine 360-degree circles."""
    ts = np.linspace(0, 2 * math.pi, 24, endpoint=False)
    cx, cy, r_true = 15.0, 25.0, 8.0
    xs = cx + r_true * np.cos(ts)
    ys = cy + r_true * np.sin(ts)
    circle_pts = np.column_stack([xs, ys]).tolist()

    res = _circle_of(circle_pts)
    assert res is not None, "Genuine circle must be accepted!"
    c_fit_x, c_fit_y, r_fit = res
    assert c_fit_x == pytest.approx(cx, abs=0.2)
    assert c_fit_y == pytest.approx(cy, abs=0.2)
    assert r_fit == pytest.approx(r_true, abs=0.2)


def test_pre_emission_sanity_gate():
    """Verify that pre_emission_sanity_gate strips absurd features."""
    tree = Tree(part_id="test_part")
    tree.measurements = {
        "bounds": [[-50.0, -25.0, 0.0], [50.0, 25.0, 10.0]],
        "extents": [100.0, 50.0, 10.0]
    }
    # Plausible base
    base_f = Prism(outline=[[-50, -25], [50, -25], [50, 25], [-50, 25]], z_from=0, z_to=5)
    g_base = Group(name="Base", op="base", features=[base_f])

    # Absurd hole (radius 200 mm on a 100 mm part)
    absurd_hole = Hole(cx=0, cy=0, radius=200.0)
    g_bad = Group(name="BadHole", op="cut", features=[absurd_hole])

    tree.groups = [g_base, g_bad]
    clean_tree = pre_emission_sanity_gate(tree)
    assert len(clean_tree.groups) == 1
    assert clean_tree.groups[0].name == "Base"


def test_evaluate_candidate_triple():
    """Verify triple-score evaluation."""
    mesh = trimesh.creation.box(extents=[100.0, 50.0, 10.0])
    valid_f = Prism(outline=[[-20, -10], [20, -10], [20, 10], [-20, 10]], z_from=0, z_to=5)
    valid_f.kind = "prism"
    score_valid = evaluate_candidate_triple(valid_f, mesh, recognition_confidence=0.95)
    assert score_valid["final_decision"] == "ACCEPT"
    assert score_valid["geometry_fit"] >= 0.80

    absurd_f = Prism(outline=[[-500, -500], [500, -500], [500, 500], [-500, 500]], z_from=0, z_to=5)
    absurd_f.kind = "prism"
    score_absurd = evaluate_candidate_triple(absurd_f, mesh, recognition_confidence=0.95)
    assert score_absurd["final_decision"] == "REJECT"
    assert score_absurd["geometry_fit"] <= 0.20
