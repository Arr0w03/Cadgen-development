"""
test_cadgen_ir.py
====================================================================
Tests for CADGEN Intermediate Representation (IR).
"""

import pytest
from cadgen.core.ir import (Plate, Prism, Pocket, StraightSlot, ArcSlot,
                            Hole, CBoreHole, TiltedTube, Group, Tree)


def test_plate_creation_and_dict():
    plate = Plate(cx=0.0, cy=0.0, cz=5.0, width=50.0, depth=30.0, thickness=10.0)
    assert plate.kind == "plate"
    assert plate.width == 50.0
    assert plate.thickness == 10.0


def test_pocket_and_slots():
    pocket = Pocket(outline=[[0, 0], [10, 0], [10, 10], [0, 10]],
                    z_from=10.0, z_to=5.0)
    assert pocket.kind == "pocket"
    assert len(pocket.outline) == 4

    slot = StraightSlot(x1=-5.0, y1=0.0, x2=5.0, y2=0.0, width=4.0)
    assert slot.kind == "straight_slot"
    assert slot.width == 4.0


def test_tree_structure_and_serialization():
    f1 = Plate(cx=0.0, cy=0.0, cz=2.5, width=40.0, depth=40.0, thickness=5.0)
    f2 = Hole(cx=0.0, cy=0.0, radius=5.0)
    
    g1 = Group(name="BasePlate", op="base", features=[f1], confidence=0.95)
    g2 = Group(name="Holes", op="cut", features=[f2], confidence=0.90)
    
    tree = Tree(part_id="test_part", groups=[g1, g2])
    d = tree.to_dict()
    
    assert d["part_id"] == "test_part"
    assert len(d["groups"]) == 2
    assert d["groups"][0]["name"] == "BasePlate"
    assert d["groups"][1]["features"][0]["kind"] == "hole"
    assert tree.confidence == 0.90
