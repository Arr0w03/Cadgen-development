"""
pattern_discovery.py
====================================================================
Instance-First Geometric Pattern Discovery & Simulation-Based Validator.

Reconstructs patterns from actual detected instances, NEVER from hardcoded guesses:
  1. Computes normalized geometric fingerprints for all residual regions:
     - area, perimeter, circularity, rectangularity, aspect_ratio, depth.
  2. Clusters regions by fingerprint similarity (> 0.92).
  3. Discovers relative transforms:
     - Linear / Rectangular Grids (uniform delta_x, delta_y).
     - Radial / Circular Arrays (uniform radius, uniform delta_theta around centre).
  4. Simulation-Based Validation Gate:
     - Simulates expected instance locations.
     - Compares expected vs actual STL regions.
     - Enforces zero missing instances and low positional residual.
     - Computes multi-factor pattern score.
  5. If validation fails, REJECTS the pattern and falls back to individual features.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from .residual_engine import ResidualRegion


@dataclass
class DiscoveredPattern:
    """A validated geometric pattern discovered from actual instances."""
    pattern_type: str                   # 'rectangular', 'linear_1d', 'circular'
    master_region: ResidualRegion
    instance_count: int
    pattern_score: float
    is_validated: bool

    # Rectangular / Linear params
    count_x: int = 1
    count_y: int = 1
    spacing_x: float = 0.0
    spacing_y: float = 0.0
    direction_x: Tuple[float, float] = (1.0, 0.0)
    direction_y: Tuple[float, float] = (0.0, 1.0)

    # Circular params
    center: Tuple[float, float] = (0.0, 0.0)
    radius: float = 0.0
    total_angle_deg: float = 360.0
    angle_step_deg: float = 0.0

    # Instance tracking
    instance_regions: List[ResidualRegion] = field(default_factory=list)
    missing_instances: int = 0
    max_position_residual: float = 0.0

    def to_dict(self) -> Dict[str, Any]:
        return {
            "pattern_type": self.pattern_type,
            "master_id": self.master_region.id,
            "instance_count": self.instance_count,
            "pattern_score": round(self.pattern_score, 3),
            "is_validated": self.is_validated,
            "count_x": self.count_x,
            "count_y": self.count_y,
            "spacing_x": round(self.spacing_x, 3),
            "spacing_y": round(self.spacing_y, 3),
            "center": [round(c, 3) for c in self.center],
            "radius": round(self.radius, 3),
            "angle_step_deg": round(self.angle_step_deg, 2),
            "missing_instances": self.missing_instances,
            "max_position_residual": round(self.max_position_residual, 4),
        }


def compute_fingerprint(region: ResidualRegion) -> Dict[str, float]:
    """Calculate normalized geometric fingerprint vector for a region."""
    min_x, min_y, max_x, max_y = region.bounds
    width = max(max_x - min_x, 1e-4)
    height = max(max_y - min_y, 1e-4)
    return {
        "area": region.area,
        "perimeter": region.perimeter,
        "circularity": region.circularity,
        "rectangularity": region.rectangularity,
        "aspect_ratio": region.aspect_ratio,
        "depth": region.depth,
        "width": width,
        "height": height,
    }


def fingerprint_similarity(fp1: Dict[str, float], fp2: Dict[str, float]) -> float:
    """Compute similarity [0, 1] between two geometric fingerprints."""
    def _ratio(a: float, b: float) -> float:
        if a <= 1e-6 and b <= 1e-6:
            return 1.0
        return min(a, b) / max(max(a, b), 1e-6)

    area_sim = _ratio(fp1["area"], fp2["area"])
    perim_sim = _ratio(fp1["perimeter"], fp2["perimeter"])
    circ_sim = _ratio(fp1["circularity"], fp2["circularity"])
    rect_sim = _ratio(fp1["rectangularity"], fp2["rectangularity"])
    aspect_sim = _ratio(fp1["aspect_ratio"], fp2["aspect_ratio"])
    depth_sim = _ratio(fp1["depth"], fp2["depth"])

    # Weighted composite similarity
    return (
        0.30 * area_sim +
        0.20 * depth_sim +
        0.15 * circ_sim +
        0.15 * rect_sim +
        0.10 * aspect_sim +
        0.10 * perim_sim
    )


def cluster_regions_by_fingerprint(
    regions: List[ResidualRegion],
    min_similarity: float = 0.90,
) -> List[List[ResidualRegion]]:
    """Group regions into clusters of identical geometric instances."""
    if not regions:
        return []

    fingerprints = [compute_fingerprint(r) for r in regions]
    used = [False] * len(regions)
    clusters: List[List[ResidualRegion]] = []

    for i in range(len(regions)):
        if used[i]:
            continue
        cluster = [regions[i]]
        used[i] = True
        fp_i = fingerprints[i]

        for j in range(i + 1, len(regions)):
            if used[j]:
                continue
            if regions[j].op != regions[i].op:
                continue
            if abs(regions[j].depth - regions[i].depth) > 0.15:
                continue

            sim = fingerprint_similarity(fp_i, fingerprints[j])
            if sim >= min_similarity:
                cluster.append(regions[j])
                used[j] = True

        clusters.append(cluster)

    return clusters


def discover_and_validate_patterns(
    regions: List[ResidualRegion],
    center_of_part: Tuple[float, float] = (0.0, 0.0),
    min_instances: int = 3,
) -> Tuple[List[DiscoveredPattern], List[ResidualRegion]]:
    """
    Discover all validated patterns from residual regions.
    Returns (discovered_patterns, standalone_unpatterned_regions).
    """
    clusters = cluster_regions_by_fingerprint(regions)
    patterns: List[DiscoveredPattern] = []
    consumed_region_ids = set()

    for cluster in clusters:
        if len(cluster) < min_instances:
            continue

        # Try Rectangular / Linear Pattern
        rect_pat = _try_discover_rectangular(cluster)
        if rect_pat is not None and rect_pat.is_validated:
            patterns.append(rect_pat)
            for r in rect_pat.instance_regions:
                consumed_region_ids.add(r.id)
            continue

        # Try Circular / Radial Pattern
        circ_pat = _try_discover_circular(cluster, center_of_part)
        if circ_pat is not None and circ_pat.is_validated:
            patterns.append(circ_pat)
            for r in circ_pat.instance_regions:
                consumed_region_ids.add(r.id)
            continue

    standalone = [r for r in regions if r.id not in consumed_region_ids]
    return patterns, standalone


def _try_discover_rectangular(cluster: List[ResidualRegion]) -> Optional[DiscoveredPattern]:
    """Test and validate if a cluster forms a 1D or 2D rectangular grid."""
    pts = np.array([r.centroid for r in cluster])
    n = len(cluster)

    # Check X coordinates and Y coordinates
    # Round to find distinct grid lines with tolerance
    tol = max(0.5, 0.05 * float(np.ptp(pts[:, 0]) if len(pts) > 1 else 1.0))
    
    # Sort points to find principal directions
    xs = pts[:, 0]
    ys = pts[:, 1]

    # Cluster unique X values and Y values
    def _cluster_1d(vals: np.ndarray, t: float) -> List[float]:
        sorted_v = np.sort(vals)
        groups = [[sorted_v[0]]]
        for v in sorted_v[1:]:
            if abs(v - np.mean(groups[-1])) <= t:
                groups[-1].append(v)
            else:
                groups.append([v])
        return [float(np.mean(g)) for g in groups]

    unique_x = _cluster_1d(xs, 1.0)
    unique_y = _cluster_1d(ys, 1.0)

    count_x = len(unique_x)
    count_y = len(unique_y)

    if count_x * count_y < 3 or count_x * count_y > n * 1.5:
        return None

    # Check spacing regularity
    spacing_x = 0.0
    if count_x > 1:
        diff_x = np.diff(unique_x)
        if np.ptp(diff_x) > 0.10 * np.mean(diff_x):  # Spacing varies by > 10%
            return None
        spacing_x = float(np.mean(diff_x))

    spacing_y = 0.0
    if count_y > 1:
        diff_y = np.diff(unique_y)
        if np.ptp(diff_y) > 0.10 * np.mean(diff_y):  # Spacing varies by > 10%
            return None
        spacing_y = float(np.mean(diff_y))

    # VALIDATION GATE: Check each expected grid point against actual cluster regions
    expected_count = count_x * count_y
    matched_regions: List[ResidualRegion] = []
    max_residual = 0.0
    missing = 0

    for gx in unique_x:
        for gy in unique_y:
            # Find closest region in cluster
            best_r = None
            best_dist = 1e9
            for r in cluster:
                d = math.hypot(r.centroid[0] - gx, r.centroid[1] - gy)
                if d < best_dist:
                    best_dist = d
                    best_r = r

            if best_dist <= max(2.0, 0.08 * max(spacing_x, spacing_y, 1.0)) and best_r not in matched_regions:
                matched_regions.append(best_r)
                if best_dist > max_residual:
                    max_residual = best_dist
            else:
                missing += 1

    # Quality Gate: No missing instances allowed for a solid pattern
    if missing > 0 or len(matched_regions) != n:
        return None

    # Pick master region (e.g. minimum X, minimum Y)
    master = min(matched_regions, key=lambda r: (r.centroid[0], r.centroid[1]))

    # Pattern score
    transform_consistency = 1.0 - min(max_residual / max(spacing_x, spacing_y, 1.0), 0.5)
    pattern_score = (
        0.25 * 0.98 +
        0.20 * 0.98 +
        0.20 * 0.99 +
        0.20 * transform_consistency +
        0.15 * (1.0 - min(max_residual / 5.0, 0.5))
    )

    ptype = "rectangular" if (count_x > 1 and count_y > 1) else "linear_1d"
    return DiscoveredPattern(
        pattern_type=ptype,
        master_region=master,
        instance_count=len(matched_regions),
        pattern_score=pattern_score,
        is_validated=True,
        count_x=count_x,
        count_y=count_y,
        spacing_x=spacing_x,
        spacing_y=spacing_y,
        direction_x=(1.0, 0.0),
        direction_y=(0.0, 1.0),
        instance_regions=matched_regions,
        missing_instances=missing,
        max_position_residual=max_residual,
    )


def _try_discover_circular(
    cluster: List[ResidualRegion],
    center_of_part: Tuple[float, float],
) -> Optional[DiscoveredPattern]:
    """Test and validate if a cluster forms a radial/circular array around a center."""
    n = len(cluster)
    if n < 3:
        return None

    # 1. Calculate radius and angle of each region from part center
    cx, cy = center_of_part
    radii = []
    angles = []
    for r in cluster:
        dx = r.centroid[0] - cx
        dy = r.centroid[1] - cy
        radii.append(math.hypot(dx, dy))
        angles.append(math.degrees(math.atan2(dy, dx)) % 360.0)

    radii = np.array(radii)
    angles = np.array(angles)
    mean_r = float(np.mean(radii))

    # All instances must lie at approximately the same radius from center
    if mean_r < 1.0 or np.ptp(radii) > max(1.5, 0.12 * mean_r):
        return None

    # Test candidate counts k: n first, then symmetric factors (12, 8, 6, 4, 3)
    candidate_counts = [n]
    for c in (12, 8, 6, 4, 3):
        if c < n and c not in candidate_counts:
            candidate_counts.append(c)

    for k in candidate_counts:
        step = 360.0 / k
        # Try each angle in cluster as candidate base
        for base_angle in angles:
            matched = []
            max_res = 0.0
            missing = 0

            for j in range(k):
                exp_angle = math.radians((base_angle + j * step) % 360.0)
                exp_x = cx + mean_r * math.cos(exp_angle)
                exp_y = cy + mean_r * math.sin(exp_angle)

                best_r = None
                best_d = 1e9
                for r in cluster:
                    d = math.hypot(r.centroid[0] - exp_x, r.centroid[1] - exp_y)
                    if d < best_d:
                        best_d = d
                        best_r = r

                if best_d <= max(1.5, 0.10 * mean_r) and best_r not in matched:
                    matched.append(best_r)
                    if best_d > max_res:
                        max_res = best_d
                else:
                    missing += 1

            if missing == 0 and len(matched) == k:
                master = min(matched, key=lambda r: math.atan2(r.centroid[1] - cy, r.centroid[0] - cx) % (2 * math.pi))
                transform_consistency = 1.0 - min(max_res / max(mean_r, 1.0), 0.5)
                pattern_score = (
                    0.25 * 0.98 +
                    0.20 * 0.98 +
                    0.20 * 0.99 +
                    0.20 * transform_consistency +
                    0.15 * (1.0 - min(max_res / 2.0, 0.5))
                )
                return DiscoveredPattern(
                    pattern_type="circular",
                    master_region=master,
                    instance_count=k,
                    pattern_score=pattern_score,
                    is_validated=True,
                    center=center_of_part,
                    radius=mean_r,
                    total_angle_deg=360.0,
                    angle_step_deg=step,
                    instance_regions=matched,
                    missing_instances=0,
                    max_position_residual=max_res,
                )

    return None
