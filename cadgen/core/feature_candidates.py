"""
feature_candidates.py
====================================================================
Evidence-Grounded Feature Candidate Generator for CadGen V5.

Transforms raw geometric facts from `mesh_analysis` into typed CAD feature candidates:
  - BasePlate / RevolveSolid
  - Cylindrical & Prismatic Bosses
  - Drilled Holes & Bores (through vs blind)
  - Pockets & Step Cuts
  - Stiffener Ribs
  - Circular & Rectangular Patterns
  - Targeted Fillets & Chamfers

Each candidate carries:
  - Explicit CAD type
  - Parent/child topological link
  - Quantitative dimensions measured from mesh
  - Provenance: OBSERVED (directly measured), INFERRED (geometric pattern/blend), UNCERTAIN
  - Confidence score (0.0 to 1.0; candidates < 0.60 are rejected)
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Literal, Optional
import numpy as np
import trimesh

from .mesh_analysis import MeshAnalysisResult, PlanarSurface, CylindricalSurface, VerifiedHole


Provenance = Literal["OBSERVED", "INFERRED", "UNCERTAIN"]


@dataclass
class RegionHypothesis:
    """Competing CAD interpretations for a single detected geometric region."""
    region_id: str
    primitive_type: str  # "circle", "cylinder", "recess", "fin", "fillet_edge"
    geometry_facts: Dict[str, Any]
    candidates: List[FeatureCandidate] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "region_id": self.region_id,
            "primitive_type": self.primitive_type,
            "geometry_facts": self.geometry_facts,
            "candidates": [c.to_dict() for c in self.candidates],
        }


@dataclass
class FeatureCandidate:
    id: str
    feature_type: str  # "base_extrude", "base_revolve", "boss", "hole", "pocket", "rib", "pattern", "fillet", "chamfer"
    category: str      # "base", "core", "cutout", "secondary", "pattern", "dressup"
    operation: str     # "base", "join", "cut", "pattern", "dress"
    provenance: Provenance
    confidence: float
    parent_id: Optional[str] = None
    primitive_shape: str = "custom"  # "circle", "rectangle", "slot", "arc", "cylinder", "cone", "custom"
    parameters: Dict[str, Any] = field(default_factory=dict)
    evidence: str = ""
    note: str = ""

    def to_dict(self) -> Dict[str, Any]:
        d: Dict[str, Any] = {
            "id": self.id,
            "feature_type": self.feature_type,
            "category": self.category,
            "operation": self.operation,
            "provenance": self.provenance,
            "confidence": round(self.confidence, 3),
            "primitive_shape": self.primitive_shape,
            "parameters": self.parameters,
        }
        if self.parent_id:
            d["parent_id"] = self.parent_id
        if self.evidence:
            d["evidence"] = self.evidence
        if self.note:
            d["note"] = self.note
        return d


def extract_feature_candidates(
    analysis: MeshAnalysisResult,
    mesh: trimesh.Trimesh,
    part_id: str = "part"
) -> List[FeatureCandidate]:
    """Convert MeshAnalysisResult into structured, prioritized CAD Feature Candidates."""
    candidates: List[FeatureCandidate] = []
    base_id = "Base_Extrude"

    # 1. Base Feature Candidate
    # Detect whether part is rotational / revolve or prismatic plate
    rot_score = analysis.symmetry.get("rotational", {}).get("score", 0.0) if isinstance(analysis.symmetry.get("rotational"), dict) else 0.0
    is_rotational = (
        len(analysis.cylinders) >= 1 and
        any(c.radius > min(analysis.dimensions["overall_length"], analysis.dimensions["overall_width"]) * 0.35 for c in analysis.cylinders) and
        rot_score >= 0.75
    )

    if is_rotational:
        base_id = "Base_Revolve"
        base_cand = FeatureCandidate(
            id=base_id,
            feature_type="base_revolve",
            category="base",
            operation="base",
            provenance="OBSERVED",
            confidence=0.96,
            parameters={
                "axis": "Z",
                "angle_deg": 360.0,
                "overall_height": analysis.dimensions["overall_height"],
                "max_diameter": max(analysis.dimensions["overall_length"], analysis.dimensions["overall_width"]),
            },
            evidence="Rotational cylinder axis and axisymmetric boundary contour",
            note="Turned solid of revolution about primary axis",
        )
        candidates.append(base_cand)
    else:
        # Prismatic base plate
        from . import recognize
        plate, _ = recognize.find_plate(mesh)
        has_custom_outline = bool(plate and getattr(plate, "outline", None) and len(plate.outline) >= 3)
        b_outline = plate.outline if has_custom_outline else None

        base_plane = None
        base_candidates = [p for p in analysis.dominant_planes if p.is_base_candidate]
        if base_candidates:
            base_plane = max(base_candidates, key=lambda p: p.area)
        elif analysis.dominant_planes:
            base_plane = max(analysis.dominant_planes, key=lambda p: p.area)

        b_thick = float(plate.thickness) if plate else float(analysis.dimensions["overall_height"] * 0.25)
        if base_plane and base_plane.z is not None and not plate:
            other_z = [p.z for p in analysis.dominant_planes if p.z is not None and abs(p.z - base_plane.z) > 0.4]
            if other_z:
                b_thick = float(min(abs(z - base_plane.z) for z in other_z))

        b_w = float(plate.width) if plate else analysis.dimensions["overall_length"]
        b_l = float(plate.depth) if plate else analysis.dimensions["overall_width"]
        b_cx = float(plate.cx) if plate else 0.0
        b_cy = float(plate.cy) if plate else 0.0
        b_cz = float(plate.cz) if plate else (float(mesh.bounds[0][2]) + b_thick / 2.0)

        base_cand = FeatureCandidate(
            id=base_id,
            feature_type="base_extrude",
            category="base",
            operation="base",
            provenance="OBSERVED",
            confidence=0.98,
            parameters={
                "thickness": round(b_thick, 3),
                "width": round(b_w, 3),
                "length": round(b_l, 3),
                "cx": round(b_cx, 3),
                "cy": round(b_cy, 3),
                "cz": round(b_cz, 3),
                "profile_type": "polygon_contour" if has_custom_outline else "rectangle",
                "outline": b_outline,
                "axis": "Z",
            },
            evidence=f"Dominant planar floor {base_plane.id if base_plane else 'XY'} with area {base_plane.area if base_plane else 0:.1f} mm^2",
            note="Planar foundational solid plate",
        )
        candidates.append(base_cand)

        # 1b. Surface Relief & Repeated Tread Pattern Candidates
        try:
            from .feature_recognizer import _detect_surface_relief
            if plate is not None:
                hi_z = float(mesh.bounds[1][2])
                extents_list = [analysis.dimensions["overall_length"], analysis.dimensions["overall_width"], analysis.dimensions["overall_height"]]
                relief_nodes = _detect_surface_relief(mesh, plate, hi_z, extents_list)
                for r_node in relief_nodes:
                    cand = FeatureCandidate(
                        id=r_node.id,
                        feature_type="boss",
                        category="pattern" if getattr(r_node, "pattern", None) == "rectangular" else "secondary",
                        operation="join",
                        parent_id=base_id,
                        provenance="OBSERVED",
                        confidence=r_node.confidence,
                        parameters=dict(r_node.parameters),
                        evidence=r_node.note,
                        note=r_node.note,
                    )
                    if getattr(r_node, "pattern", None):
                        cand.parameters["type"] = r_node.pattern
                        cand.parameters["count"] = r_node.repeat
                        cand.parameters["pattern_params"] = getattr(r_node, "pattern_params", {})
                    candidates.append(cand)
        except Exception:
            pass

    # 2. Boss Feature Candidates (Convex Cylinders)
    boss_idx = 1
    min_dim = min(analysis.dimensions["overall_length"], analysis.dimensions["overall_width"])
    for cyl in analysis.cylinders:
        if cyl.orientation == "convex" and cyl.confidence >= 0.70:
            # Boundary contour arc or outer edge of plate is not an upright mounting boss
            if cyl.radius > min_dim * 0.40 and cyl.height < 3.0:
                continue
            b_id = f"Boss_{boss_idx:02d}"
            cand = FeatureCandidate(
                id=b_id,
                feature_type="boss",
                category="core",
                operation="join",
                parent_id=base_id,
                provenance="OBSERVED",
                confidence=cyl.confidence,
                parameters={
                    "type": "cylindrical",
                    "diameter": round(cyl.diameter, 3),
                    "radius": round(cyl.radius, 3),
                    "height": round(cyl.height, 3),
                    "center": [round(v, 3) for v in cyl.center],
                    "axis": [round(v, 3) for v in cyl.axis],
                },
                evidence=f"Convex cylindrical surface {cyl.id} (R={cyl.radius:.1f}mm, H={cyl.height:.1f}mm)",
                note=f"Upright cylindrical mounting boss D={cyl.diameter:.1f}mm",
            )
            candidates.append(cand)
            boss_idx += 1

    # 3. Verified Hole Feature Candidates
    hole_idx = 1
    for h in analysis.holes:
        if h.confidence >= 0.70:
            h_id = f"Hole_{hole_idx:02d}"
            # Check parent: does it drill into a specific boss?
            p_id = base_id
            for c in candidates:
                if c.feature_type == "boss":
                    b_cx = c.parameters.get("center", [0, 0, 0])[0]
                    b_cy = c.parameters.get("center", [0, 0, 0])[1]
                    b_r = c.parameters.get("radius", 0.0)
                    dist = math.hypot(h.center[0] - b_cx, h.center[1] - b_cy)
                    if dist < b_r * 0.6:
                        p_id = c.id
                        break

            cand = FeatureCandidate(
                id=h_id,
                feature_type="hole",
                category="cutout",
                operation="cut",
                parent_id=p_id,
                provenance="OBSERVED",
                confidence=h.confidence,
                parameters={
                    "diameter": round(h.diameter, 3),
                    "radius": round(h.radius, 3),
                    "depth": round(h.depth, 3),
                    "through": h.through,
                    "center": [round(v, 3) for v in h.center],
                    "axis": [round(v, 3) for v in h.axis],
                    "cbore_diameter": h.cbore_diameter,
                    "cbore_depth": h.cbore_depth,
                },
                evidence=f"Ray-probed {h.category} {h.id} (D={h.diameter:.1f}mm, through={h.through})",
                note=f"Native drilled hole D={h.diameter:.1f}mm into {p_id}",
            )
            candidates.append(cand)
            hole_idx += 1

    # 4. Pocket Feature Candidates
    for pk in analysis.pockets:
        if pk.confidence >= 0.75:
            cand = FeatureCandidate(
                id=f"Pocket_{pk.id}",
                feature_type="pocket",
                category="cutout",
                operation="cut",
                parent_id=base_id,
                provenance="OBSERVED",
                confidence=pk.confidence,
                parameters={
                    "depth": round(pk.depth, 3),
                    "area": round(pk.area, 2),
                    "is_through": pk.is_through,
                },
                evidence=f"Recessed planar floor {pk.plane_id} at depth {pk.depth:.2f}mm",
                note=f"Interior pocket cutout depth={pk.depth:.1f}mm",
            )
            candidates.append(cand)

    # 5. Stiffener Rib Candidates
    for rib in analysis.ribs:
        if rib.confidence >= 0.75:
            cand = FeatureCandidate(
                id=f"Rib_{rib.id}",
                feature_type="rib",
                category="secondary",
                operation="join",
                parent_id=base_id,
                provenance="OBSERVED",
                confidence=rib.confidence,
                parameters={
                    "thickness": round(rib.thickness, 3),
                    "length": round(rib.length, 3),
                    "height": round(rib.height, 3),
                    "orientation": rib.orientation,
                },
                evidence=f"Thin planar rib {rib.id} (thickness={rib.thickness:.1f}mm)",
                note=f"Structural stiffener rib {rib.thickness:.1f}x{rib.length:.1f}mm",
            )
            candidates.append(cand)

    # 6. Pattern Candidates
    pat_idx = 1
    circ_pats = analysis.patterns.get("circular", [])
    for cp in circ_pats:
        matched_feats = [c for c in candidates if c.id in cp.get("feature_ids", [])]
        seed_id = matched_feats[0].id if matched_feats else "Hole_01"
        cand = FeatureCandidate(
            id=f"CircularPattern_{pat_idx:02d}",
            feature_type="pattern",
            category="pattern",
            operation="pattern",
            parent_id=seed_id,
            provenance="INFERRED",
            confidence=0.96,
            parameters={
                "type": "circular",
                "count": cp["count"],
                "radius": cp["radius"],
                "angle_step_deg": cp["angle_step_deg"],
                "center": cp["center"],
                "seed_id": seed_id,
            },
            evidence=f"Circular bolt circle: {cp['count']} instances at R={cp['radius']:.1f}mm",
            note=f"Circular pattern of {seed_id} (count={cp['count']})",
        )
        candidates.append(cand)
        pat_idx += 1

    rect_pats = analysis.patterns.get("rectangular", [])
    for rp in rect_pats:
        matched_feats = [c for c in candidates if c.id in rp.get("feature_ids", [])]
        seed_id = matched_feats[0].id if matched_feats else "Hole_01"
        cand = FeatureCandidate(
            id=f"RectangularPattern_{pat_idx:02d}",
            feature_type="pattern",
            category="pattern",
            operation="pattern",
            parent_id=seed_id,
            provenance="INFERRED",
            confidence=0.96,
            parameters={
                "type": "rectangular",
                "count_x": rp["count_x"],
                "count_y": rp["count_y"],
                "spacing_x": rp["spacing_x"],
                "spacing_y": rp["spacing_y"],
                "seed_id": seed_id,
            },
            evidence=f"Rectangular grid: {rp['count_x']}x{rp['count_y']} array",
            note=f"Rectangular grid pattern of {seed_id} ({rp['count_x']}x{rp['count_y']})",
        )
        candidates.append(cand)
        pat_idx += 1

    # 7. Targeted Fillets and Chamfers
    for f in analysis.fillets:
        if f.confidence >= 0.70:
            cand = FeatureCandidate(
                id=f"Fillet_{f.id}",
                feature_type="fillet",
                category="dressup",
                operation="dress",
                parent_id=base_id,
                provenance="INFERRED",
                confidence=f.confidence,
                parameters={
                    "radius": f.radius,
                    "edge_type": f.edge_type,
                    "edge_count": f.edge_count,
                },
                evidence=f"Edge curvature analysis: {f.edge_count} fillet edges with R={f.radius:.1f}mm",
                note=f"Targeted edge blend R={f.radius:.1f}mm (never all edges)",
            )
            candidates.append(cand)

    for cn in analysis.cones:
        if cn.role == "chamfer" and cn.confidence >= 0.75:
            cand = FeatureCandidate(
                id=f"Chamfer_{cn.id}",
                feature_type="chamfer",
                category="dressup",
                operation="dress",
                parent_id=base_id,
                provenance="OBSERVED",
                confidence=cn.confidence,
                parameters={
                    "width": round(cn.height, 3),
                    "angle_deg": round(cn.taper_deg, 1),
                },
                evidence=f"Conical chamfer surface {cn.id} (angle={cn.taper_deg:.1f}deg)",
                note=f"Perimeter bevel chamfer {cn.height:.1f}mm x {cn.taper_deg:.0f}deg",
            )
            candidates.append(cand)

    # Strict Certainty Quality Gate: Filter out candidates below 0.70 confidence
    # "No evidence = no feature": Eradicates guessed coordinates and phantom features
    filtered = [c for c in candidates if c.confidence >= 0.70]
    return filtered


def extract_region_hypotheses(
    analysis: MeshAnalysisResult,
    mesh: trimesh.Trimesh,
    part_id: str = "part"
) -> List[RegionHypothesis]:
    """Generate multiple competing CAD interpretations per detected geometric region.
    
    This provides the LLM planner with structured options to reason over:
      Region 31:
        Candidate A: Through Hole (conf: 0.92, preferred)
        Candidate B: Blind Bore (conf: 0.15)
        Candidate C: Pocket Cutout (conf: 0.05)
    """
    hypotheses: List[RegionHypothesis] = []
    base_id = "Base_Extrude"
    if analysis.symmetry.get("rotational", {}).get("score", 0.0) >= 0.75 and len(analysis.cylinders) >= 1:
        base_id = "Base_Revolve"

    # 1. Cylinders & Holes: Competing Boss vs Hole vs Pocket interpretations
    for h in analysis.holes:
        reg_id = f"region_{h.id}"
        facts = {
            "primitive": "circular_cylinder",
            "diameter": round(h.diameter, 3),
            "depth": round(h.depth, 3),
            "through": h.through,
            "center": [round(v, 3) for v in h.center],
            "axis": [round(v, 3) for v in h.axis],
        }
        cand_a = FeatureCandidate(
            id=f"{h.id}_Hole",
            feature_type="hole",
            category="cutout",
            operation="cut",
            parent_id=base_id,
            primitive_shape="circle",
            provenance="OBSERVED",
            confidence=h.confidence,
            parameters={
                "diameter": round(h.diameter, 3),
                "radius": round(h.radius, 3),
                "depth": round(h.depth, 3),
                "through": h.through,
                "center": [round(v, 3) for v in h.center],
                "axis": [round(v, 3) for v in h.axis],
                "cbore_diameter": h.cbore_diameter,
                "cbore_depth": h.cbore_depth,
            },
            evidence=f"Ray-verified cylinder axis and verified depth {h.depth:.1f}mm",
            note=f"Drilled hole D={h.diameter:.1f}mm",
        )
        cand_b = FeatureCandidate(
            id=f"{h.id}_Pocket",
            feature_type="pocket",
            category="cutout",
            operation="cut",
            parent_id=base_id,
            primitive_shape="circle",
            provenance="INFERRED",
            confidence=max(0.05, h.confidence - 0.50),
            parameters={
                "depth": round(h.depth, 3),
                "diameter": round(h.diameter, 3),
            },
            evidence="Alternative hypothesis: shallow cylindrical cavity cut",
            note="Cylindrical pocket recess",
        )
        hypotheses.append(RegionHypothesis(
            region_id=reg_id,
            primitive_type="cylinder",
            geometry_facts=facts,
            candidates=[cand_a, cand_b]
        ))

    # 2. Convex Cylinders: Competing Boss vs Pad vs Boundary Arc
    min_dim = min(analysis.dimensions["overall_length"], analysis.dimensions["overall_width"])
    for cyl in analysis.cylinders:
        if cyl.orientation == "convex":
            reg_id = f"region_{cyl.id}"
            facts = {
                "primitive": "convex_cylinder",
                "diameter": round(cyl.diameter, 3),
                "radius": round(cyl.radius, 3),
                "height": round(cyl.height, 3),
                "center": [round(v, 3) for v in cyl.center],
            }
            is_boundary = (cyl.radius > min_dim * 0.40 and cyl.height < 3.0)
            boss_conf = 0.20 if is_boundary else cyl.confidence
            boundary_conf = 0.95 if is_boundary else 0.10

            cand_boss = FeatureCandidate(
                id=f"{cyl.id}_Boss",
                feature_type="boss",
                category="core",
                operation="join",
                parent_id=base_id,
                primitive_shape="circle",
                provenance="OBSERVED",
                confidence=boss_conf,
                parameters={
                    "diameter": round(cyl.diameter, 3),
                    "radius": round(cyl.radius, 3),
                    "height": round(cyl.height, 3),
                    "center": [round(v, 3) for v in cyl.center],
                },
                evidence=f"Convex cylinder R={cyl.radius:.1f}mm, H={cyl.height:.1f}mm",
                note="Upright cylindrical boss",
            )
            cand_boundary = FeatureCandidate(
                id=f"{cyl.id}_BoundaryContour",
                feature_type="base_extrude",
                category="base",
                operation="base",
                provenance="INFERRED",
                confidence=boundary_conf,
                parameters={"radius": round(cyl.radius, 3)},
                evidence="Convex curvature on outer perimeter contour",
                note="Plate outer boundary contour arc (not a standalone boss)",
            )
            hypotheses.append(RegionHypothesis(
                region_id=reg_id,
                primitive_type="cylinder",
                geometry_facts=facts,
                candidates=[cand_boss, cand_boundary]
            ))

    # 3. Recessed Pockets: Competing Pocket vs Step interpretations
    for pk in analysis.pockets:
        reg_id = f"region_{pk.id}"
        facts = {
            "primitive": "planar_floor_recess",
            "depth": round(pk.depth, 3),
            "area": round(pk.area, 2),
            "is_through": pk.is_through,
        }
        cand_pk = FeatureCandidate(
            id=f"{pk.id}_Pocket",
            feature_type="pocket",
            category="cutout",
            operation="cut",
            parent_id=base_id,
            primitive_shape="custom",
            provenance="OBSERVED",
            confidence=pk.confidence,
            parameters={
                "depth": round(pk.depth, 3),
                "area": round(pk.area, 2),
                "is_through": pk.is_through,
            },
            evidence=f"Recessed planar floor at depth {pk.depth:.2f}mm",
            note=f"Interior pocket cutout depth={pk.depth:.1f}mm",
        )
        hypotheses.append(RegionHypothesis(
            region_id=reg_id,
            primitive_type="pocket",
            geometry_facts=facts,
            candidates=[cand_pk]
        ))

    return hypotheses
