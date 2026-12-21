"""
test_feature_graph.py
====================================================================
Unit tests for FeatureGraph schema, topological DAG ordering, and IR Tree compilation.
"""

import json
import pytest
from cadgen.core.feature_graph import BaseFeature, FeatureNode, FeatureGraph
from cadgen.core import emit_vba


def test_feature_graph_schema_and_serialization():
    base = BaseFeature(
        type="extrusion",
        profile="rectangle",
        width=112.8,
        height=109.8,
        thickness=3.0,
        axis="Z",
        origin=[0.0, 0.0, 1.5],
    )
    graph = FeatureGraph(part_id="model_test_graph", base=base)

    graph.add_feature(FeatureNode(
        id="boss_1",
        type="central_boss",
        operation="join",
        parameters={"radius": 15.0, "height": 10.0}
    ))
    graph.add_feature(FeatureNode(
        id="hole_1",
        type="central_hole",
        operation="cut",
        parameters={"radius": 5.0, "cx": 0.0, "cy": 0.0},
        depends_on=["boss_1"]
    ))
    graph.add_feature(FeatureNode(
        id="curved_slots",
        type="curved_slot",
        operation="cut",
        repeat=8,
        pattern="circular",
        pattern_params={"count": 8, "radius": 35.0, "axis": "Z"},
        parameters={"radius": 35.0, "sweep_deg": 30.0, "start_deg": 0.0, "width": 4.0}
    ))
    graph.add_feature(FeatureNode(
        id="corner_cutouts",
        type="corner_cutout",
        operation="cut",
        repeat=4,
        pattern="mirror",
        parameters={"outline": [[-56, -56], [-46, -56], [-56, -46], [-56, -56]]}
    ))
    graph.add_feature(FeatureNode(
        id="fillet_1",
        type="fillet",
        operation="dress",
        parameters={"radius": 2.0}
    ))

    d = graph.to_dict()
    assert d["part_id"] == "model_test_graph"
    assert d["base"]["type"] == "extrusion"
    assert d["base"]["width"] == 112.8
    assert d["base"]["height"] == 109.8
    assert d["base"]["thickness"] == 3.0

    # Verify topological ordering: boss -> hole -> curved_slot -> corner_cutout -> fillet
    feat_ids = [f["id"] for f in d["features"]]
    assert feat_ids.index("boss_1") < feat_ids.index("hole_1")
    assert feat_ids.index("hole_1") < feat_ids.index("fillet_1")

    # Verify JSON serializability
    json_str = graph.to_json()
    parsed = json.loads(json_str)
    assert parsed["base"]["profile"] == "rectangle"
    assert len(parsed["features"]) == 5


def test_feature_graph_to_ir_tree_and_vba_emission():
    base = BaseFeature(
        type="plate",
        profile="rectangle",
        width=100.0,
        height=80.0,
        thickness=5.0,
        axis="Z",
        origin=[0.0, 0.0, 0.0]
    )
    graph = FeatureGraph(part_id="model_test_emitter", base=base)
    graph.add_feature(FeatureNode(
        id="curved_slots",
        type="curved_slot",
        operation="cut",
        repeat=4,
        pattern="circular",
        pattern_params={"count": 4, "radius": 30.0, "axis": "Z"},
        parameters={"radius": 30.0, "sweep_deg": 45.0, "start_deg": 0.0, "width": 3.0}
    ))

    tree = graph.to_ir_tree()
    assert len(tree.groups) >= 2
    assert tree.groups[0].name == "Base_Extrude"
    assert "Curved_Slot" in tree.groups[1].name

    vba = emit_vba.emit(tree)
    assert "Option Explicit" in vba
    assert "Sub Build_model_test_emitter()" in vba
    assert "End Sub" in vba


def test_revolve_feature_graph_to_ir_tree():
    base = BaseFeature(
        type="revolve",
        profile="circle",
        radius=5.0,
        thickness=20.0,
        axis="Z",
        origin=[0.0, 0.0, 0.0],
        parameters={"r_outer": 5.0, "length": 20.0, "axis": "Z", "z0": 0.0, "z1": 20.0, "r_inner": 2.0}
    )
    graph = FeatureGraph(part_id="model_test_revolve", base=base)
    tree = graph.to_ir_tree()

    assert len(tree.groups) == 1
    grp = tree.groups[0]
    assert grp.op == "base"
    assert grp.features[0].kind == "revolve"
    assert grp.features[0].axis_index == 2

    vba = emit_vba.emit(tree)
    assert "RevolveFeatures" in vba
