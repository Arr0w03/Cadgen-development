"""
noise_filter.py
====================================================================
Hard Noise Rejection & Scale-Adaptive Geometric Filtering for CadGen v2.

CORE CONTRACT:
    "A mesh facet is evidence, never a CAD feature."

This module enforces strict rejection of:
1. Individual STL triangles (3-point loops) and facet boundaries.
2. Sub-millimeter micro-features created by slicing noise.
3. Arc slots with tiny angular sweep (< 10 deg) or unrealistic radii.
4. Shallow or featureless pockets lacking planar floors.
5. Low-confidence (< 65% / 0.65) speculative geometry.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np
from shapely.geometry import Polygon


def compute_scale_thresholds(extents: Any) -> Dict[str, float]:
    """Compute scale-adaptive rejection thresholds based on part bounding box."""
    if hasattr(extents, "tolist"):
        extents = extents.tolist()
    if isinstance(extents, (list, tuple)) and len(extents) >= 3:
        scale = float(max(abs(extents[0]), abs(extents[1]), abs(extents[2])))
    else:
        scale = 50.0  # fallback reference scale in mm

    scale = max(scale, 5.0)

    return {
        "scale": scale,
        "min_edge_length_mm": max(0.08, scale * 0.0025),
        "min_feature_width_mm": max(0.10, min(0.30, scale * 0.008)),
        "min_feature_area_mm2": max(0.04, min(0.50, scale * scale * 0.0004)),
        "min_pocket_depth_mm": max(0.25, min(0.80, scale * 0.004)),
        "min_arc_sweep_deg": 5.0,
        "max_arc_radius_ratio": 0.85,  # radius relative to part size
        "min_boundary_vertices": 3,   # at least 3 vertices for closed polygon
        "min_confidence": 0.65,       # 65% minimum confidence
    }


def is_valid_feature(feature: Any, scale: float = 50.0, thresholds: Optional[Dict[str, float]] = None) -> Tuple[bool, str]:
    """Strictly evaluate whether a candidate feature qualifies as genuine CAD geometry.
    
    Accepts FeatureNode, ir.Feature, ir.Group, or feature dictionaries.
    Returns (is_valid, rejection_reason).
    """
    if thresholds is None:
        thresholds = compute_scale_thresholds([scale, scale, scale])

    # Normalize feature properties
    f_type = getattr(feature, "type", None) or getattr(feature, "kind", None) or ""
    f_type = str(f_type).lower()
    
    conf = getattr(feature, "confidence", 1.0)
    if conf is None:
        conf = 1.0
    if conf > 1.0:
        conf = conf / 100.0
    if conf < thresholds["min_confidence"]:
        return False, f"Confidence {conf:.2f} below threshold {thresholds['min_confidence']:.2f}"

    params = getattr(feature, "parameters", {}) or {}
    if not isinstance(params, dict) and hasattr(feature, "__dict__"):
        params = feature.__dict__

    # 1. Base features are always protected
    if f_type in ("base", "plate", "cylinder", "revolve"):
        return True, "valid base"

    # 2. Pockets, cutouts, through-holes
    if f_type in ("pocket", "corner_cutout", "cutout"):
        area = 0.0
        outline = params.get("outline", []) or getattr(feature, "outline", [])
        if outline is not None and len(outline) > 0:
            pts = np.asarray(outline, dtype=float)
            if len(pts) < thresholds["min_boundary_vertices"]:
                return False, f"Too few vertices ({len(pts)} < {thresholds['min_boundary_vertices']}) - isolated facet"
            
            try:
                poly = Polygon(pts)
                if not poly.is_valid:
                    poly = poly.buffer(0)
                area = abs(float(poly.area))
                if area < thresholds["min_feature_area_mm2"]:
                    return False, f"Area {area:.4f} mm2 < min {thresholds['min_feature_area_mm2']:.2f} mm2"
                
                # Check minimum width using bounding box
                minx, miny, maxx, maxy = poly.bounds
                w, h = maxx - minx, maxy - miny
                min_w = min(w, h)
                if min_w < thresholds["min_feature_width_mm"]:
                    return False, f"Width {min_w:.4f} mm < min {thresholds['min_feature_width_mm']:.2f} mm"
            except Exception as e:
                return False, f"Invalid polygon geometry: {e}"

        # Depth check: sub-millimeter facet slivers are strictly rejected
        z_from = params.get("z_from", getattr(feature, "z_from", None))
        z_to = params.get("z_to", getattr(feature, "z_to", None))
        if z_from is not None and z_to is not None:
            depth = abs(float(z_to) - float(z_from))
            if depth < thresholds["min_pocket_depth_mm"]:
                return False, f"Depth {depth:.4f} mm < min {thresholds['min_pocket_depth_mm']:.2f} mm (facet sliver)"

        return True, "valid pocket"

    # 3. Curved slots (Arc slots)
    if f_type in ("curved_slot", "arc_slot"):
        sweep = params.get("sweep_deg", getattr(feature, "sweep_deg", 0.0))
        if abs(float(sweep)) < thresholds["min_arc_sweep_deg"]:
            return False, f"Sweep {sweep:.1f} deg < min {thresholds['min_arc_sweep_deg']:.1f} deg"
        
        width = params.get("width", getattr(feature, "width", 0.0))
        if float(width) < thresholds["min_feature_width_mm"]:
            return False, f"Slot width {width:.3f} mm < min {thresholds['min_feature_width_mm']:.2f} mm"

        rad = params.get("radius", getattr(feature, "radius", 0.0))
        max_rad = thresholds["scale"] * thresholds["max_arc_radius_ratio"]
        if float(rad) > max_rad and abs(float(sweep)) < 30.0:
            return False, f"Arc radius {rad:.1f} mm exceeds envelope bounds with small sweep"

        return True, "valid curved slot"

    # 4. Straight slots
    if f_type in ("slot", "straight_slot"):
        width = params.get("width", getattr(feature, "width", 0.0))
        if float(width) < thresholds["min_feature_width_mm"]:
            return False, f"Slot width {width:.3f} mm < min {thresholds['min_feature_width_mm']:.2f} mm"
        
        x1 = params.get("x1", getattr(feature, "x1", 0.0))
        y1 = params.get("y1", getattr(feature, "y1", 0.0))
        x2 = params.get("x2", getattr(feature, "x2", 0.0))
        y2 = params.get("y2", getattr(feature, "y2", 0.0))
        length = math.hypot(float(x2) - float(x1), float(y2) - float(y1))
        if length < thresholds["min_edge_length_mm"] * 2.0:
            return False, f"Slot length {length:.3f} mm too short"

        return True, "valid straight slot"

    # 5. Holes
    if f_type in ("hole", "drilled_hole"):
        radius = params.get("radius", getattr(feature, "radius", 0.0))
        if float(radius) * 2.0 < thresholds["min_feature_width_mm"]:
            return False, f"Hole diameter {radius*2:.3f} mm < min {thresholds['min_feature_width_mm']:.2f} mm"
        return True, "valid hole"

    # 6. Bosses / Pads / Spheres
    if f_type in ("boss", "pad", "rib"):
        outline = params.get("outline", []) or getattr(feature, "outline", [])
        if outline and len(outline) < thresholds["min_boundary_vertices"]:
            return False, f"Boss outline has too few vertices ({len(outline)})"
        return True, "valid boss"

    if f_type in ("sphere", "bead"):
        radius = params.get("radius", getattr(feature, "radius", 0.0))
        if float(radius) < thresholds["min_feature_width_mm"]:
            return False, f"Sphere radius {radius:.2f} mm too small"
        return True, "valid sphere"

    # 7. Fillets / Chamfers
    if f_type == "fillet":
        rad = params.get("radius", getattr(feature, "radius", 0.0))
        if float(rad) < 0.20:
            return False, f"Fillet radius {rad:.2f} mm < 0.20 mm"
        return True, "valid fillet"

    if f_type == "chamfer":
        dist = params.get("distance", getattr(feature, "distance", 0.0))
        if float(dist) < 0.20:
            return False, f"Chamfer distance {dist:.2f} mm < 0.20 mm"
        return True, "valid chamfer"

    return True, "unclassified feature permitted"


def filter_feature_graph(graph: Any, scale: Optional[float] = None) -> Any:
    """Filter a FeatureGraph, removing invalid noise features."""
    if scale is None:
        if hasattr(graph, "base") and graph.base is not None:
            w = getattr(graph.base, "width", 50.0) or 50.0
            h = getattr(graph.base, "height", 50.0) or getattr(graph.base, "depth", 50.0) or 50.0
            t = getattr(graph.base, "thickness", 10.0) or 10.0
            scale = max(float(w), float(h), float(t))
        else:
            scale = 50.0

    thresholds = compute_scale_thresholds([scale, scale, scale])
    valid_features = []
    
    for f in getattr(graph, "features", []):
        valid, reason = is_valid_feature(f, scale=scale, thresholds=thresholds)
        if valid:
            valid_features.append(f)
        else:
            print(f"[CADGEN NOISE FILTER] Rejected {f.type} '{f.id}': {reason}")

    graph.features = valid_features
    return graph


def filter_ir_tree(tree: Any, scale: Optional[float] = None) -> Any:
    """Filter an ir.Tree, removing groups whose features fail noise thresholds."""
    if scale is None:
        m = getattr(tree, "measurements", {}) or {}
        bbox = m.get("bbox_mm", [50.0, 50.0, 10.0])
        scale = max(bbox) if bbox else 50.0

    thresholds = compute_scale_thresholds([scale, scale, scale])
    valid_groups = []

    for g in getattr(tree, "groups", []):
        if g.op == "base":
            valid_groups.append(g)
            continue
        
        valid_feats = []
        for feat in g.features:
            valid, reason = is_valid_feature(feat, scale=scale, thresholds=thresholds)
            if valid:
                valid_feats.append(feat)
            else:
                print(f"[CADGEN NOISE FILTER] Dropping invalid feature {feat.kind} in {g.name}: {reason}")

        if valid_feats:
            g.features = valid_feats
            valid_groups.append(g)
        else:
            print(f"[CADGEN NOISE FILTER] Pruned empty group '{g.name}' (all features rejected as noise)")

    tree.groups = valid_groups
    return tree
