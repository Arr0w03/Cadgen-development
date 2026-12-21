"""
synthetic_cad_generator.py
====================================================================
Procedural Ground-Truth CAD/STL Dataset Generator.

Generates paired training/benchmark samples:
  Parametric Feature DAG (JSON) <--> Watertight Triangulated Mesh (.STL)

Families generated:
  1. Flanged Plates with Bolt Hole Patterns (Circular & Rectangular arrays).
  2. Stepped Turned Revolved Shafts with keyways and cross holes.
  3. Ribbed Brackets and Cavity Enclosures with mounting standoffs.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np
import trimesh
from shapely.geometry import Polygon, Point


class SyntheticCADGenerator:
    """Procedurally generates paired Parametric CAD trees and watertight STLs."""

    def __init__(self, output_dir: Optional[Path] = None):
        self.output_dir = output_dir or Path(__file__).resolve().parent.parent / "data" / "synthetic"
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def generate_flanged_plate(
        self,
        width: float = 80.0,
        length: float = 60.0,
        thickness: float = 8.0,
        boss_diameter: float = 30.0,
        boss_height: float = 12.0,
        center_hole_diameter: float = 14.0,
        bolt_count: int = 4,
        bolt_diameter: float = 6.0,
        bolt_circle_radius: float = 24.0,
        part_name: str = "synthetic_plate_001"
    ) -> Dict[str, Any]:
        """Generate a flanged plate with central boss, center hole, and circular bolt pattern."""
        # 1. Base Plate Solid
        box = trimesh.creation.box(extents=[width, length, thickness])
        # Shift so bottom is at Z=0
        box.apply_translation([0, 0, thickness / 2.0])

        # 2. Central Boss
        boss = trimesh.creation.cylinder(radius=boss_diameter / 2.0, height=boss_height, sections=48)
        boss.apply_translation([0, 0, thickness + boss_height / 2.0])

        solid = box.union(boss)

        # 3. Center Hole
        total_h = thickness + boss_height + 4.0
        c_hole = trimesh.creation.cylinder(radius=center_hole_diameter / 2.0, height=total_h, sections=36)
        c_hole.apply_translation([0, 0, total_h / 2.0 - 2.0])
        solid = solid.difference(c_hole)

        # 4. Bolt Hole Array
        bolt_holes = []
        bolt_coords = []
        for i in range(bolt_count):
            angle = (2.0 * math.pi * i) / bolt_count
            bx = bolt_circle_radius * math.cos(angle)
            by = bolt_circle_radius * math.sin(angle)
            bolt_coords.append([round(bx, 3), round(by, 3)])
            bh = trimesh.creation.cylinder(radius=bolt_diameter / 2.0, height=thickness + 4.0, sections=32)
            bh.apply_translation([bx, by, thickness / 2.0])
            bolt_holes.append(bh)

        for bh in bolt_holes:
            solid = solid.difference(bh)

        # Ground Truth Feature DAG
        dag = {
            "part_id": part_name,
            "features": [
                {
                    "id": "01_Base_Plate",
                    "type": "base_extrude",
                    "operation": "base",
                    "parameters": {"width": width, "length": length, "thickness": thickness},
                    "confidence": 1.0,
                },
                {
                    "id": "02_Central_Boss",
                    "type": "boss",
                    "operation": "join",
                    "parent_id": "01_Base_Plate",
                    "parameters": {"diameter": boss_diameter, "height": boss_height},
                    "confidence": 1.0,
                },
                {
                    "id": "03_Center_Hole",
                    "type": "hole",
                    "operation": "cut",
                    "parent_id": "02_Central_Boss",
                    "parameters": {"diameter": center_hole_diameter, "through": True},
                    "confidence": 1.0,
                },
                {
                    "id": "05_CircularPattern_Bolts",
                    "type": "pattern",
                    "operation": "cut",
                    "parent_id": "01_Base_Plate",
                    "parameters": {
                        "type": "circular",
                        "count": bolt_count,
                        "radius": bolt_circle_radius,
                        "bolt_diameter": bolt_diameter,
                        "instances": bolt_coords,
                    },
                    "confidence": 1.0,
                }
            ]
        }

        # Export
        stl_path = self.output_dir / f"{part_name}.stl"
        json_path = self.output_dir / f"{part_name}.json"
        solid.export(str(stl_path))
        json_path.write_text(json.dumps(dag, indent=2), encoding="utf-8")

        return {"stl_path": str(stl_path), "json_path": str(json_path), "dag": dag}


if __name__ == "__main__":
    gen = SyntheticCADGenerator()
    res = gen.generate_flanged_plate()
    print(f"Generated synthetic part: {res['stl_path']}")
