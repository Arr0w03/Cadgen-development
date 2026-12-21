"""
feature_graph.py
====================================================================
Intermediate Feature Graph & Dependency Ordering for Parametric CAD.

Serves as the structured bridge between raw STL mesh geometry recognition
and CAD code emission (Autodesk Inventor VBA, iLogic, Python, etc.).

Instead of emitting hundreds of arbitrary slice extrusions (Profile_Stack_*),
the recognizer builds a semantic Feature Graph:
    1. Base Feature (Extrusion / Revolve / Plate / Sweep)
    2. Core Geometric Features (Central Boss, Central Hole/Bore, Shell)
    3. Internal Cutouts (Curved Slots, Straight Slots, Pockets, Holes)
    4. Perimeter Cutouts (Corner Notches, Edge Reliefs)
    5. Secondary Features (Bosses, Ribs)
    6. Symmetry & Patterns (Circular Pattern, Mirror, Rectangular Grid)
    7. Edge Blends (Targeted Fillets, Chamfers)

The Dependency Graph orders features into a topologically sorted DAG,
guaranteeing valid parametric CAD history.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any, Literal
import numpy as np


@dataclass
class BaseFeature:
    """The foundational geometric solid."""
    type: Literal["extrusion", "revolve", "plate", "loft", "sweep"]
    profile: Literal["rectangle", "circle", "polygon_contour", "custom"]
    width: float | None = None          # X extent or diameter
    height: float | None = None         # Y extent or length
    thickness: float | None = None      # Z depth or extrusion distance
    radius: float | None = None         # For circular base / cylinder
    axis: str = "Z"                     # Primary extrusion / revolution axis
    origin: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    outline: list[list[float]] | None = None
    holes: list = field(default_factory=list)
    parameters: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "type": self.type,
            "profile": self.profile,
        }
        if self.width is not None:
            d["width"] = round(float(self.width), 3)
        if self.height is not None:
            d["height"] = round(float(self.height), 3)
        if self.thickness is not None:
            d["thickness"] = round(float(self.thickness), 3)
        if self.radius is not None:
            d["radius"] = round(float(self.radius), 3)
        d["axis"] = self.axis
        if self.origin != [0.0, 0.0, 0.0]:
            d["origin"] = [round(float(v), 3) for v in self.origin]
        if self.outline:
            d["outline_pts"] = len(self.outline)
            if len(self.outline) <= 12:
                d["outline"] = [[round(float(c), 3) for c in pt] for pt in self.outline]
        if self.parameters:
            d["parameters"] = self.parameters
        return d


@dataclass
class FeatureNode:
    """A semantic parametric feature in the reconstruction graph."""
    id: str
    type: str  # central_boss, central_hole, slot, curved_slot, corner_cutout, pocket, hole, fillet, chamfer, rib
    operation: Literal["join", "cut", "dress"]
    repeat: int = 1
    pattern: Literal["circular", "rectangular", "mirror"] | None = None
    pattern_params: dict[str, Any] = field(default_factory=dict)
    parameters: dict[str, Any] = field(default_factory=dict)
    depends_on: list[str] = field(default_factory=list)
    confidence: float = 1.0
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "id": self.id,
            "type": self.type,
            "operation": self.operation,
        }
        if self.repeat > 1:
            d["repeat"] = self.repeat
        if self.pattern:
            d["pattern"] = self.pattern
            if self.pattern_params:
                d["pattern_params"] = self.pattern_params
        # Merge key parameters directly into dictionary for readability
        for k, v in self.parameters.items():
            if k == "outline" and isinstance(v, list):
                d["outline_pts"] = len(v)
                if len(v) <= 10:
                    d["outline"] = v
            elif isinstance(v, float):
                d[k] = round(v, 3)
            elif isinstance(v, (int, str, bool, list, dict)):
                d[k] = v
        if self.depends_on:
            d["depends_on"] = self.depends_on
        if self.confidence < 0.99:
            d["confidence"] = round(self.confidence, 3)
        if self.note:
            d["note"] = self.note
        return d


@dataclass
class FeatureGraph:
    """The complete parametric feature graph with DAG dependency ordering."""
    part_id: str
    base: BaseFeature
    features: list[FeatureNode] = field(default_factory=list)
    metadata: dict[str, Any] = field(default_factory=dict)

    def add_feature(self, feature: FeatureNode) -> None:
        self.features.append(feature)

    def topological_order(self) -> list[FeatureNode]:
        """Order features following CAD design intent and dependency constraints."""
        type_priority = {
            "central_boss": 10,
            "central_hole": 20,
            "bore": 20,
            "shell": 25,
            "slot": 30,
            "curved_slot": 30,
            "pocket": 40,
            "hole": 45,
            "corner_cutout": 50,
            "boss": 60,
            "rib": 65,
            "fillet": 80,
            "chamfer": 85,
        }

        # Build adjacency graph
        nodes_by_id = {f.id: f for f in self.features}
        in_degree = {f.id: 0 for f in self.features}
        adj: dict[str, list[str]] = {f.id: [] for f in self.features}

        for f in self.features:
            for dep in f.depends_on:
                if dep in adj:
                    adj[dep].append(f.id)
                    in_degree[f.id] += 1

        # Queue nodes with in_degree 0, sorted by type priority
        ready = [f for f in self.features if in_degree[f.id] == 0]
        ready.sort(key=lambda f: type_priority.get(f.type, 50))

        ordered: list[FeatureNode] = []
        while ready:
            curr = ready.pop(0)
            ordered.append(curr)
            for nxt_id in adj[curr.id]:
                in_degree[nxt_id] -= 1
                if in_degree[nxt_id] == 0:
                    ready.append(nodes_by_id[nxt_id])
            ready.sort(key=lambda f: type_priority.get(f.type, 50))

        # If cycles or unreached nodes remain, append by type priority
        if len(ordered) < len(self.features):
            remaining = [f for f in self.features if f not in ordered]
            remaining.sort(key=lambda f: type_priority.get(f.type, 50))
            ordered.extend(remaining)

        return ordered

    def to_dict(self) -> dict[str, Any]:
        """Export as clean JSON schema matching user requirement."""
        ordered = self.topological_order()
        return {
            "part_id": self.part_id,
            "base": self.base.to_dict(),
            "features": [f.to_dict() for f in ordered],
            "metadata": self.metadata,
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    def to_ir_tree(self) -> Any:
        """Convert FeatureGraph into cadgen IR Tree for evaluation and VBA emission."""
        from . import ir

        tree = ir.Tree(part_id=self.part_id)
        tree.measurements = dict(self.metadata)
        tree.measurements["feature_graph"] = True

        # 1. Base Feature Group
        if self.base.type in ("plate", "extrusion"):
            base_holes = self.base.holes or self.base.parameters.get("holes") or []
            if self.base.outline and len(self.base.outline) >= 3:
                plate = ir.Plate(
                    width=float(self.base.width or 10.0),
                    depth=float(self.base.height or 10.0),
                    thickness=float(self.base.thickness or 3.0),
                    cx=float(self.base.origin[0]),
                    cy=float(self.base.origin[1]),
                    cz=float(self.base.origin[2]),
                    outline=self.base.outline,
                    holes=base_holes,
                )
            else:
                # Default rectangular outline
                w = float(self.base.width or 10.0)
                h = float(self.base.height or 10.0)
                x0, y0 = -w / 2.0, -h / 2.0
                x1, y1 = w / 2.0, h / 2.0
                rect_outline = [[x0, y0], [x1, y0], [x1, y1], [x0, y1], [x0, y0]]
                plate = ir.Plate(
                    width=w, depth=h,
                    thickness=float(self.base.thickness or 3.0),
                    cx=float(self.base.origin[0]),
                    cy=float(self.base.origin[1]),
                    cz=float(self.base.origin[2]),
                    outline=rect_outline,
                )
            tree.groups.append(ir.Group(
                name="Base_Extrude",
                op="base",
                features=[plate],
                confidence=0.95,
                note=f"Base {self.base.profile} plate"
            ))

        elif self.base.type == "revolve":
            ax_char = str(self.base.axis).upper()
            ax_idx = "XYZ".index(ax_char) if ax_char in "XYZ" else 2
            cx, cy = self.base.origin[0], self.base.origin[1]
            rev_outline = self.base.outline
            r = float(self.base.radius or (self.base.width or 10.0) / 2.0)
            h = float(self.base.thickness or self.base.height or 10.0)
            z0 = float(self.base.parameters.get("z0", self.base.origin[2] if len(self.base.origin) > 2 else 0.0))
            z1 = z0 + h
            r_in = float(self.base.parameters.get("r_inner", 0.0))
            if not rev_outline:
                if r_in > 0.05:
                    rev_outline = [
                        [z0, r_in], [z1, r_in], [z1, r], [z0, r], [z0, r_in]
                    ]
                else:
                    rev_outline = [
                        [z0, 0.0], [z1, 0.0], [z1, r], [z0, r], [z0, 0.0]
                    ]
            z_min = min(pt[0] for pt in rev_outline)
            z_max = max(pt[0] for pt in rev_outline)
            rev_feat = ir.Prism(outline=rev_outline, z_from=z_min, z_to=z_max)
            rev_feat.kind = "revolve"
            rev_feat.axis_index = ax_idx
            rev_feat.axis_center = (float(cx), float(cy))
            tree.groups.append(ir.Group(
                name="Base_Revolve",
                op="base",
                features=[rev_feat],
                confidence=0.95,
                note=f"Revolve cylinder R={r:.2f}, H={h:.2f} along {ax_char} axis"
            ))

        # 2. Ordered Features
        ordered = self.topological_order()
        for f in ordered:
            p = f.parameters
            if f.type == "central_boss":
                # Raised central cylinder or throat
                r = float(p.get("radius", 15.0))
                h = float(p.get("height", 10.0))
                z_base = float(p.get("z_base", 0.0))
                tilt = float(p.get("tilt_deg", 0.0))
                azimuth = float(p.get("azimuth_deg", 0.0))
                r_in = float(p.get("r_inner", 0.0))

                if abs(tilt) > 1.0:
                    tube = ir.TiltedTube(
                        tilt_deg=tilt,
                        azimuth_deg=azimuth,
                        r_inner=r_in,
                        r_outer=r,
                        z_bottom=z_base,
                        z_top=z_base + h,
                        cx=float(p.get("cx", 0.0)),
                        cy=float(p.get("cy", 0.0)),
                    )
                    tree.groups.append(ir.Group(
                        name="Central_Boss_Throat",
                        op="join",
                        features=[tube],
                        confidence=0.92,
                        note=f"Tilted central throat R={r:.2f}, tilt={tilt:.1f} deg"
                    ))
                else:
                    taper_deg = float(p.get("taper_deg", 0.0))
                    boss = ir.Boss(
                        cx=float(p.get("cx", 0.0)),
                        cy=float(p.get("cy", 0.0)),
                        diameter=r * 2.0,
                        height=h,
                        z_base=z_base,
                        inner_diameter=r_in * 2.0,
                        taper_deg=taper_deg,
                    )
                    tree.groups.append(ir.Group(
                        name="Central_Boss",
                        op="join",
                        features=[boss],
                        confidence=0.95,
                        note=f"Central boss D={2*r:.2f}" + (f", taper={taper_deg:.1f}deg" if abs(taper_deg) > 0.5 else "")
                    ))

            elif f.type in ("central_hole", "hole"):
                all_holes = p.get("all_holes", [])
                if all_holes and len(all_holes) > 1:
                    hole_feats = [
                        ir.Hole(cx=float(h.get("cx", 0.0)), cy=float(h.get("cy", 0.0)), radius=float(h.get("radius", 5.0)))
                        for h in all_holes
                    ]
                else:
                    cx = float(p.get("cx", 0.0))
                    cy = float(p.get("cy", 0.0))
                    rad = float(p.get("radius", 5.0))
                    hole_feats = [ir.Hole(cx=cx, cy=cy, radius=rad)]

                grp = ir.Group(
                    name=f"Hole_{f.id}",
                    op="cut",
                    features=hole_feats,
                    confidence=f.confidence,
                    note=f"{len(hole_feats)}x Hole"
                )
                if f.pattern:
                    grp.pattern = {"type": f.pattern, **f.pattern_params}
                tree.groups.append(grp)

            elif f.type == "slot":
                # Straight slot
                x1 = float(p.get("x1", -10.0))
                y1 = float(p.get("y1", 0.0))
                x2 = float(p.get("x2", 10.0))
                y2 = float(p.get("y2", 0.0))
                w = float(p.get("width", 4.0))
                slot = ir.StraightSlot(x1=x1, y1=y1, x2=x2, y2=y2, width=w)
                grp = ir.Group(
                    name=f"Straight_Slot_{f.id}",
                    op="cut",
                    features=[slot],
                    confidence=f.confidence,
                    note=f"Straight slot width={w:.2f}"
                )
                if f.pattern:
                    grp.pattern = {"type": f.pattern, **f.pattern_params}
                tree.groups.append(grp)

            elif f.type == "curved_slot":
                # Arc slot
                rad = float(p.get("radius", 30.0))
                start_deg = float(p.get("start_deg", 0.0))
                sweep_deg = float(p.get("sweep_deg", 45.0))
                w = float(p.get("width", 4.0))
                arc_slot = ir.ArcSlot(
                    radius=rad,
                    start_deg=start_deg,
                    sweep_deg=sweep_deg,
                    width=w,
                    cx=float(p.get("cx", 0.0)),
                    cy=float(p.get("cy", 0.0))
                )
                grp = ir.Group(
                    name=f"Curved_Slot_{f.id}",
                    op="cut",
                    features=[arc_slot],
                    confidence=f.confidence,
                    note=f"Arc slot R={rad:.2f}, sweep={sweep_deg:.1f} deg"
                )
                if f.pattern:
                    grp.pattern = {"type": f.pattern, **f.pattern_params}
                tree.groups.append(grp)

            elif f.type == "corner_cutout":
                # Corner cutout / pocket
                outline = p.get("outline", [])
                z0 = float(p.get("z_from", -10.0))
                z1 = float(p.get("z_to", 10.0))
                if outline:
                    pocket = ir.Pocket(outline=outline, z_from=z0, z_to=z1)
                    grp = ir.Group(
                        name=f"Corner_Cutout_{f.id}",
                        op="cut",
                        features=[pocket],
                        confidence=f.confidence,
                        note="Corner relief cutout"
                    )
                    if f.pattern:
                        grp.pattern = {"type": f.pattern, **f.pattern_params}
                    tree.groups.append(grp)

            elif f.type == "pocket":
                all_outlines = p.get("all_outlines", [])
                all_holes = p.get("all_holes", [])
                holes = p.get("holes", [])
                z0 = float(p.get("z_from", 0.0))
                z1 = float(p.get("z_to", 5.0))
                all_z_from = p.get("all_z_from", [])
                all_z_to = p.get("all_z_to", [])
                if all_outlines and len(all_outlines) > 1:
                    pockets = [
                        ir.Pocket(
                            outline=outl,
                            z_from=(all_z_from[i] if i < len(all_z_from) else z0),
                            z_to=(all_z_to[i] if i < len(all_z_to) else z1),
                            holes=(all_holes[i] if i < len(all_holes) else [])
                        )
                        for i, outl in enumerate(all_outlines) if outl
                    ]
                else:
                    outline = p.get("outline", [])
                    pockets = [ir.Pocket(outline=outline, z_from=z0, z_to=z1, holes=holes)] if outline else []
                if pockets:
                    grp = ir.Group(
                        name=f"Pocket_{f.id}",
                        op="cut",
                        features=pockets,
                        confidence=f.confidence,
                        note=f.note or "Recessed pocket"
                    )
                    if f.pattern:
                        grp.pattern = {"type": f.pattern, **f.pattern_params}
                    tree.groups.append(grp)

            elif f.type in ("boss", "pad", "rib"):
                outline = p.get("outline", [])
                z0 = float(p.get("z_from", 0.0))
                z1 = float(p.get("z_to", float(p.get("height", 3.0)) + z0))
                if outline and len(outline) >= 3:
                    prism_feat = ir.Prism(outline=outline, z_from=z0, z_to=z1)
                    grp = ir.Group(
                        name=f"Boss_{f.id}",
                        op="join",
                        features=[prism_feat],
                        confidence=f.confidence,
                        note=f.note or f"Raised {f.type} feature"
                    )
                    if f.pattern:
                        grp.pattern = {"type": f.pattern, **f.pattern_params}
                    tree.groups.append(grp)
                elif "radius" in p:
                    r = float(p["radius"])
                    h = float(p.get("height", 5.0))
                    boss = ir.Boss(
                        cx=float(p.get("cx", 0.0)),
                        cy=float(p.get("cy", 0.0)),
                        diameter=r * 2.0,
                        height=h,
                        z_base=z0,
                    )
                    grp = ir.Group(
                        name=f"Boss_{f.id}",
                        op="join",
                        features=[boss],
                        confidence=f.confidence,
                        note=f.note or f"Boss D={2*r:.2f}"
                    )
                    if f.pattern:
                        grp.pattern = {"type": f.pattern, **f.pattern_params}
                    tree.groups.append(grp)

            elif f.type == "sphere":
                cx = float(p.get("cx", 0.0))
                cy = float(p.get("cy", 0.0))
                cz = float(p.get("cz", 0.0))
                rad = float(p.get("radius", 5.0))
                sphere_feat = ir.Sphere(cx=cx, cy=cy, cz=cz, radius=rad)
                tree.groups.append(ir.Group(
                    name=f"Sphere_{f.id}",
                    op="join",
                    features=[sphere_feat],
                    confidence=f.confidence,
                    note=f"Spherical bead R={rad:.2f}mm"
                ))

            elif f.type == "fillet":
                rad = float(p.get("radius", 2.0))
                fillet = ir.Fillet(radius=rad, length=float(p.get("length", 0.0)))
                tree.groups.append(ir.Group(
                    name=f"Fillet_{f.id}",
                    op="dress",
                    features=[fillet],
                    confidence=f.confidence,
                    note=f"Blend fillet R={rad:.2f}"
                ))

            elif f.type == "chamfer":
                dist = float(p.get("distance", p.get("radius", 1.0)))
                tree.groups.append(ir.Group(
                    name=f"Chamfer_{f.id}",
                    op="dress",
                    features=[],
                    confidence=f.confidence,
                    note=f"Chamfer d={dist:.2f}mm"
                ))
        try:
            from . import detail_engine
            tree = detail_engine.consolidate_tree_patterns(tree)
            tree = detail_engine.filter_detail_noise(tree)
        except Exception:
            pass

        return tree
