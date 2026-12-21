"""
test_cadgen_vba.py
====================================================================
Tests for CADGEN VBA Code Generation.
"""

import pytest
from cadgen.core.ir import Plate, Hole, Group, Tree
from cadgen.core import emit_vba


def test_emit_vba_basic_plate():
    f1 = Plate(cx=0.0, cy=0.0, cz=5.0, width=50.0, depth=30.0, thickness=10.0)
    g1 = Group(name="BasePlate", op="base", features=[f1], confidence=0.95)
    tree = Tree(part_id="model_test_01", groups=[g1])
    
    metrics = {"iou": 0.98, "mesh_volume_mm3": 15000.0, "recon_volume_mm3": 15000.0}
    vba = emit_vba.emit(tree, metrics)
    
    assert "Option Explicit" in vba
    assert "Sub Build_model_test_01()" in vba
    assert "End Sub" in vba
