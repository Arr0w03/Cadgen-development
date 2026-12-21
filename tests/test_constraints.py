import math
import numpy as np
import pytest
from cadgen.core import constraints

def test_snap_nominal():
    assert constraints.snap_nominal(39.02) == 39.0
    assert constraints.snap_nominal(24.98) == 25.0
    assert constraints.snap_nominal(10.49) == 10.5
    assert constraints.snap_nominal(0.0001) == 0.0

def test_snap_segments_orthogonal():
    segs = [
        {"type": "line", "p1": [0.0, 0.01], "p2": [10.0, -0.02]},
        {"type": "line", "p1": [10.0, -0.02], "p2": [9.99, 5.01]},
        {"type": "line", "p1": [9.99, 5.01], "p2": [0.02, 4.99]},
        {"type": "line", "p1": [0.02, 4.99], "p2": [0.0, 0.01]},
    ]
    snapped = constraints.snap_segments_orthogonal(segs)
    assert snapped[0]["p1"][1] == snapped[0]["p2"][1]  # horizontal
    assert snapped[1]["p1"][0] == snapped[1]["p2"][0]  # vertical
    assert snapped[2]["p1"][1] == snapped[2]["p2"][1]  # horizontal
    assert snapped[3]["p1"][0] == snapped[3]["p2"][0]  # vertical

def test_detect_linear_pattern():
    positions = [(0.0, 0.0, 0.0), (50.0, 0.0, 0.0), (100.0, 0.0, 0.0), (150.0, 0.0, 0.0)]
    res = constraints.detect_linear_pattern(positions)
    assert res is not None
    assert res["count"] == 4
    assert res["spacing"] == 50.0

def test_detect_circular_pattern():
    # 6 holes on 60mm PCD
    r = 30.0
    centers = []
    for i in range(6):
        theta = i * 2.0 * math.pi / 6
        centers.append((r * math.cos(theta), r * math.sin(theta)))
    
    res = constraints.detect_circular_pattern(centers)
    assert res is not None
    assert res["count"] == 6
    assert abs(res["pcd"] - 60.0) < 0.1
