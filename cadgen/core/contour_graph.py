"""
contour_graph.py
====================================================================
Contour Graph & Depth Containment Hierarchy.

Represents the complete 2D contour containment topology for any planar
slice or surface projection:

    ContourGraph:
      Outer Boundary (Level 0)
        ├── Island / Raised Region (Level 1, Additive)
        │     ├── Sub-Island / Petal (Level 2, Additive)
        │     └── Engraving / Vein (Level 2, Subtractive)
        ├── Debossed Cavity / Pocket (Level 1, Subtractive)
        └── Verified Through Hole (Level 1, Penetrates to z_min)

STRICT RULE: A closed contour is NEVER classified as a Hole merely
because it is closed. It must be verified by through-depth ray probing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import shapely
from shapely.geometry import MultiPolygon, Polygon
import trimesh

from .contour_engine import decompose_outline_to_entities, fit_circle_taubin


@dataclass
class ContourNode:
    """A single contour in a 2D containment hierarchy."""
    id: str
    outline: list[list[float]]
    area: float
    bbox: tuple[float, float, float, float]  # minx, miny, maxx, maxy
    z_from: float
    z_to: float
    role: str  # "outer_boundary", "through_hole", "raised_region", "engraving", "island"
    parent_id: Optional[str] = None
    children_ids: list[str] = field(default_factory=list)
    level: int = 0
    entities: Optional[list[dict]] = None
    holes: list[list[list[float]]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "role": self.role,
            "area": round(self.area, 3),
            "bbox": [round(x, 3) for x in self.bbox],
            "z_from": round(self.z_from, 3),
            "z_to": round(self.z_to, 3),
            "parent_id": self.parent_id,
            "children_ids": self.children_ids,
            "level": self.level,
            "hole_count": len(self.holes),
            "entity_count": len(self.entities) if self.entities else 0
        }


@dataclass
class ContourGraph:
    """Directed acyclic graph of nested contours for a layer or part."""
    nodes: List[ContourNode] = field(default_factory=list)
    root_ids: List[str] = field(default_factory=list)
    z_from: float = 0.0
    z_to: float = 0.0

    def get_node(self, node_id: str) -> Optional[ContourNode]:
        for n in self.nodes:
            if n.id == node_id:
                return n
        return None

    def get_outer_boundaries(self) -> List[ContourNode]:
        return [n for n in self.nodes if n.role == "outer_boundary"]

    def get_through_holes(self) -> List[ContourNode]:
        return [n for n in self.nodes if n.role == "through_hole"]

    def get_raised_regions(self) -> List[ContourNode]:
        return [n for n in self.nodes if n.role in ("raised_region", "island")]

    def get_engravings(self) -> List[ContourNode]:
        return [n for n in self.nodes if n.role == "engraving"]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "node_count": len(self.nodes),
            "root_count": len(self.root_ids),
            "z_from": round(self.z_from, 3),
            "z_to": round(self.z_to, 3),
            "nodes": [n.to_dict() for n in self.nodes]
        }


def verify_loop_through_penetration(
    poly: Polygon,
    mesh: trimesh.Trimesh,
    z_from: float,
    z_to: float,
    axis_idx: int = 2,
    sample_count: int = 9
) -> bool:
    """Ray-probe inside poly to verify if it is an authentic through-penetrating hole."""
    try:
        # Sample points inside polygon
        minx, miny, maxx, maxy = poly.bounds
        xs = np.linspace(minx + 0.1 * (maxx - minx), maxx - 0.1 * (maxx - minx), int(math.sqrt(sample_count)))
        ys = np.linspace(miny + 0.1 * (maxy - miny), maxy - 0.1 * (maxy - miny), int(math.sqrt(sample_count)))
        pts_2d = []
        for x in xs:
            for y in ys:
                pt = shapely.geometry.Point(x, y)
                if poly.contains(pt):
                    pts_2d.append([x, y])

        if not pts_2d:
            c = poly.centroid
            if poly.contains(c):
                pts_2d = [[c.x, c.y]]
            else:
                pts_2d = [[(minx + maxx) / 2.0, (miny + maxy) / 2.0]]

        # Cast rays through the mesh along axis_idx
        ray_origins = []
        ray_directions = []
        dir_vec = [0.0, 0.0, 0.0]
        dir_vec[axis_idx] = -1.0

        for pt in pts_2d:
            orig = [0.0, 0.0, 0.0]
            other = [i for i in range(3) if i != axis_idx]
            orig[other[0]] = pt[0]
            orig[other[1]] = pt[1]
            orig[axis_idx] = float(z_to + 0.1)
            ray_origins.append(orig)
            ray_directions.append(dir_vec)

        origins = np.array(ray_origins, dtype=float)
        directions = np.array(ray_directions, dtype=float)

        # Check if ray hits solid material between z_from and z_to
        locations, index_ray, _ = mesh.ray.intersects_location(
            ray_origins=origins,
            ray_directions=directions
        )

        if len(locations) == 0:
            # Ray passed completely through without hitting anything inside!
            return True

        # Check if ray hits any surface in the mid-section [z_from, z_to]
        hits_in_mid = 0
        for loc in locations:
            z_hit = loc[axis_idx]
            if z_from + 0.05 < z_hit < z_to - 0.05:
                hits_in_mid += 1

        # If hits in the middle section, there is solid material inside -> NOT a through hole!
        return hits_in_mid == 0
    except Exception:
        return False


def build_contour_graph_from_polygons(
    polygons: List[Polygon],
    z_from: float,
    z_to: float,
    mesh: Optional[trimesh.Trimesh] = None,
    base_bottom_z: Optional[float] = None,
    axis_idx: int = 2
) -> ContourGraph:
    """Build nested ContourGraph from a collection of shapely Polygons."""
    clean_polys: List[Polygon] = []
    for p in polygons:
        if p is None or p.is_empty:
            continue
        if isinstance(p, MultiPolygon):
            for sub in p.geoms:
                if not sub.is_empty and sub.area > 0.05:
                    clean_polys.append(sub.buffer(0) if not sub.is_valid else sub)
        else:
            if p.area > 0.05:
                clean_polys.append(p.buffer(0) if not p.is_valid else p)

    if not clean_polys:
        return ContourGraph(z_from=z_from, z_to=z_to)

    # Sort descending by area
    clean_polys.sort(key=lambda p: p.area, reverse=True)
    n = len(clean_polys)

    # Determine containment
    is_contained = np.zeros((n, n), dtype=bool)
    for i in range(n):
        for j in range(n):
            if i != j and clean_polys[j].contains(clean_polys[i]):
                is_contained[i, j] = True

    nodes: List[ContourNode] = []
    for i, poly in enumerate(clean_polys):
        node_id = f"cnt_{i:03d}"
        outline = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in poly.exterior.coords[:-1]]

        # Holes inside this polygon
        holes = []
        for h in poly.interiors:
            if len(h.coords) >= 3:
                h_coords = [[round(float(c[0]), 4), round(float(c[1]), 4)] for c in h.coords[:-1]]
                holes.append(h_coords)

        # Immediate parent (smallest container)
        containers = [j for j in range(n) if is_contained[i, j]]
        if containers:
            imm_parent = min(containers, key=lambda j: clean_polys[j].area)
            parent_id = f"cnt_{imm_parent:03d}"
            level = len(containers)
        else:
            imm_parent = None
            parent_id = None
            level = 0

        # Classify role
        if level == 0:
            role = "outer_boundary"
        elif level % 2 == 1:
            # Check if verified through hole
            is_through = False
            if mesh is not None and base_bottom_z is not None:
                is_through = verify_loop_through_penetration(
                    poly, mesh, z_from=base_bottom_z, z_to=z_to, axis_idx=axis_idx
                )
            if is_through:
                role = "through_hole"
            else:
                # Relief feature: raised island or shallow engraving
                role = "raised_region" if (z_to > z_from) else "engraving"
        else:
            # Level 2 or higher: island inside pocket or vein inside petal
            role = "island"

        entities = decompose_outline_to_entities(outline)

        nodes.append(ContourNode(
            id=node_id,
            outline=outline,
            area=float(poly.area),
            bbox=(float(poly.bounds[0]), float(poly.bounds[1]), float(poly.bounds[2]), float(poly.bounds[3])),
            z_from=z_from,
            z_to=z_to,
            role=role,
            parent_id=parent_id,
            level=level,
            entities=entities,
            holes=holes
        ))

    # Link children
    id_to_node = {node.id: node for node in nodes}
    root_ids = []
    for node in nodes:
        if node.parent_id and node.parent_id in id_to_node:
            id_to_node[node.parent_id].children_ids.append(node.id)
        else:
            root_ids.append(node.id)

    return ContourGraph(
        nodes=nodes,
        root_ids=root_ids,
        z_from=z_from,
        z_to=z_to
    )
