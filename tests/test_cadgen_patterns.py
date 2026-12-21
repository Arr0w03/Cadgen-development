import numpy as np
import pytest
from shapely.geometry import Polygon
from cadgen.core.ir import Tree, Group, Pocket, Plate
from cadgen.core.recognize import _circular_pattern_pockets, split_patterned_pockets
from cadgen.core import emit_vba


def test_circular_pattern_pockets():
    pockets = []
    base_petal = np.array([
        [5.0, -1.0], [7.0, -1.5], [8.0, 0.0], [7.0, 1.5], [5.0, 1.0], [4.0, 0.0]
    ])
    for i in range(5):
        angle = np.radians(i * 72.0)
        c, s = np.cos(angle), np.sin(angle)
        rot = np.column_stack([
            base_petal[:, 0] * c - base_petal[:, 1] * s,
            base_petal[:, 0] * s + base_petal[:, 1] * c
        ])
        pockets.append(Pocket(outline=rot.tolist(), z_from=-2.5, z_to=0.0))

    circ_groups, claimed = _circular_pattern_pockets(pockets)
    assert len(circ_groups) == 1
    assert len(claimed) == 5
    feats, pat = circ_groups[0]
    assert pat["type"] == "circular"
    assert pat["count"] == 5
    assert pat["step_deg"] == pytest.approx(72.0, abs=0.1)

    parts = split_patterned_pockets(pockets)
    assert len(parts) == 1
    assert parts[0][1] is not None
    assert parts[0][1]["count"] == 5


def test_circular_pattern_vba_emission():
    tree = Tree(part_id="test_circular_part")
    plate = Plate(width=40.0, depth=40.0, thickness=10.0,
                  outline=[[20.0 * np.cos(t), 20.0 * np.sin(t)] for t in np.linspace(0, 2*np.pi, 16, endpoint=False)])
    g_base = Group(name="BasePlate", op="base", features=[plate])

    pockets = [
        Pocket(outline=[[4.0, -1.0], [8.0, -1.0], [8.0, 1.0], [4.0, 1.0]], z_from=-2.0, z_to=0.0),
        Pocket(outline=[[-1.0, 4.0], [-1.0, 8.0], [1.0, 8.0], [1.0, 4.0]], z_from=-2.0, z_to=0.0),
        Pocket(outline=[[-8.0, -1.0], [-4.0, -1.0], [-4.0, 1.0], [-8.0, 1.0]], z_from=-2.0, z_to=0.0),
        Pocket(outline=[[-1.0, -8.0], [-1.0, -4.0], [1.0, -4.0], [1.0, -8.0]], z_from=-2.0, z_to=0.0),
    ]
    g_pockets = Group(name="Petal_Pattern", op="cut", features=pockets,
                      pattern={"type": "circular", "count": 4, "axis": "Z", "step_deg": 90.0, "total_angle_deg": 360.0})

    tree.groups = [g_base, g_pockets]
    vba = emit_vba.emit(tree)

    assert "CircularPatternFeatures.Add" in vba
    assert "Petal_Pattern_Pattern" in vba
    assert "Petal_Pattern_Count" in vba
