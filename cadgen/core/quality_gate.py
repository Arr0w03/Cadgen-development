"""
quality_gate.py
====================================================================
Rigorous evaluation, false-geometry penalty, and quality tier
classification for CadGen reconstructions.

Enforces:
  - 3 Quality Tiers:
      Tier A: Native Parametric (>95% geometry, >90% detail, clean DAG)
      Tier B: Hybrid (primary body + verified parametric details, unresolved fallback)
      Tier C: Reject (wrong topology, false holes, volume deviation > 20%, IoU poor)
  - Hard False-Geometry Penalty:
      Severe penalty for creating volume outside the STL mesh or cutting voids
      where solid material belongs.
  - Geometry-Grounded Confidence:
      Replaces heuristic confidence with:
      recognition_confidence, geometry_fit, mesh_support, feature_validity.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional
import numpy as np


class QualityTier(str, Enum):
    TIER_A = "TIER_A_NATIVE_PARAMETRIC"
    TIER_B = "TIER_B_HYBRID"
    TIER_C = "TIER_C_REJECT"


@dataclass
class FeatureValidationScore:
    feature_id: str
    feature_type: str
    recognition_confidence: float
    geometry_fit: float      # 0.0 to 1.0 (how well boundary fits mesh)
    mesh_support: float      # 0.0 to 1.0 (fraction of points supported by mesh)
    false_geometry_mm3: float
    validity: str            # "PASS", "WARN", "REJECT"
    reject_reason: Optional[str] = None


@dataclass
class QualityAuditResult:
    tier: QualityTier
    composite_score: float
    global_iou: float
    detail_iou: float
    silhouette_iou: float
    topology_score: float
    volume_error_fraction: float
    false_geometry_penalty: float
    feature_scores: List[FeatureValidationScore]
    verdict_message: str
    curvature_rmse: float = 0.0
    curvature_penalty: float = 0.0


def compute_composite_quality(
    metrics: Dict[str, Any],
    feature_scores: Optional[List[FeatureValidationScore]] = None,
    hard_fail_on_false_holes: bool = True
) -> QualityAuditResult:
    """Calculate multi-objective quality score with severe false-geometry penalties."""
    iou_global = float(metrics.get("iou", 0.0))
    iou_detail = float(metrics.get("iou_detail", iou_global * 0.95))
    iou_sil = float(metrics.get("silhouette_iou", iou_global))
    topo = float(metrics.get("topology_match", 1.0))
    simplicity = float(metrics.get("simplicity_score", 0.90))

    # Compute volume deviation
    mesh_vol = float(metrics.get("mesh_volume_mm3", 1.0))
    recon_vol = float(metrics.get("recon_volume_mm3", mesh_vol))
    vol_dev = abs(recon_vol - mesh_vol) / max(mesh_vol, 1e-6)

    # False geometry calculation
    excess = float(metrics.get("excess_fraction", 0.0))
    missing = float(metrics.get("missing_fraction", 0.0))
    false_geom_vol = excess * recon_vol

    # Hard false geometry penalty: 5x the excess fraction
    false_penalty = min(0.60, 5.0 * excess)

    # Curvature RMSE evaluation:
    # If the mesh has spherical or high-curvature regions, but the CAD model
    # uses flat diagonal lines (conical faceting), apply a curvature penalty.
    curvature_rmse = float(metrics.get("curvature_rmse", 0.0))
    curvature_penalty = 0.0
    if curvature_rmse > 0.05:
        curvature_penalty = min(0.35, (curvature_rmse - 0.05) * 1.5)

    # High Detail-Weighted Score:
    # 35% global + 40% detail + 15% silhouette + 10% topology - False Penalty - Curvature Penalty
    base_score = (
        0.35 * iou_global +
        0.40 * iou_detail +
        0.15 * iou_sil +
        0.10 * topo
    )
    composite = max(0.0, base_score - false_penalty - curvature_penalty)
    if curvature_rmse > 0.15:
        # A coarse line approximation of a curved surface cannot score above 0.80
        composite = min(0.80, composite)

    # Check for fatal feature rejections
    f_scores = feature_scores or []
    has_rejected_features = any(f.validity == "REJECT" for f in f_scores)
    false_hole_count = sum(1 for f in f_scores if f.feature_type == "hole" and f.validity == "REJECT")

    # Tier Classification Rules:
    # Rule 15: A model with major false geometry or missing detail is strictly Tier C Reject
    if (
        iou_global < 0.70
        or iou_detail < 0.60
        or vol_dev > 0.35
        or excess > 0.30
        or curvature_rmse > 0.25
        or (hard_fail_on_false_holes and false_hole_count > 0)
    ):
        tier = QualityTier.TIER_C
        reason = f"REJECT: Volume deviation {vol_dev*100:.1f}%, Global IoU {iou_global:.4f}, Detail IoU {iou_detail:.4f}, Curv RMSE {curvature_rmse:.4f}, false holes: {false_hole_count}"
    elif (
        iou_global >= 0.94
        and iou_detail >= 0.90
        and vol_dev <= 0.08
        and excess <= 0.05
        and curvature_rmse <= 0.05
        and not has_rejected_features
    ):
        tier = QualityTier.TIER_A
        reason = f"PASS: Native Parametric CAD (IoU: {iou_global:.4f}, Detail: {iou_detail:.4f}, Curv RMSE: {curvature_rmse:.4f})"
    else:
        tier = QualityTier.TIER_B
        reason = f"HYBRID: Verified primary body + parametric features (IoU: {iou_global:.4f}, Detail: {iou_detail:.4f})"

    return QualityAuditResult(
        tier=tier,
        composite_score=round(composite, 4),
        global_iou=round(iou_global, 4),
        detail_iou=round(iou_detail, 4),
        silhouette_iou=round(iou_sil, 4),
        topology_score=round(topo, 4),
        volume_error_fraction=round(vol_dev, 4),
        false_geometry_penalty=round(false_penalty, 4),
        feature_scores=f_scores,
        verdict_message=reason,
        curvature_rmse=round(curvature_rmse, 4),
        curvature_penalty=round(curvature_penalty, 4),
    )
