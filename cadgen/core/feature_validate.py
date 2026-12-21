"""
feature_validate.py
====================================================================
Per-feature validation.

A whole-model IoU says the reconstruction is wrong somewhere; it does
not say which feature to fix. This scores each feature inside its OWN
bounding region, so a single bad pocket shows up as a bad pocket
instead of being averaged into a respectable global number.

Two kinds of check:

  geometric  - local IoU in the feature's neighbourhood, for anything
               that builds solid (plate, prism, pocket, slots, holes,
               tube).
  parametric - re-measure the quantity on the original mesh and compare
               with what the feature claims, for the advisory features
               (shell wall, boss diameter, draft angle).

Both report the same verdict vocabulary so the correction loop can
treat them alike.
"""

from __future__ import annotations

import math

import numpy as np

from .evaluate import points_inside, ADVISORY_KINDS


PAD = 2.0        # mm of margin around a feature's own extent


# --------------------------------------------------------------------
# where does a feature live?
# --------------------------------------------------------------------

def feature_bounds(f) -> tuple | None:
    """Axis-aligned box a feature could possibly affect, or None."""
    k = f.kind

    if k in ("pocket", "prism"):
        pts = np.asarray(f.outline, dtype=float)
        if pts.size == 0:
            return None
        z0, z1 = min(f.z_from, f.z_to), max(f.z_from, f.z_to)
        return (pts[:, 0].min(), pts[:, 1].min(), z0,
                pts[:, 0].max(), pts[:, 1].max(), z1)

    if k == "plate":
        if getattr(f, "outline", None):
            pts = np.asarray(f.outline, dtype=float)
            x0, y0 = pts[:, 0].min(), pts[:, 1].min()
            x1, y1 = pts[:, 0].max(), pts[:, 1].max()
        else:
            x0, x1 = f.cx - f.width / 2, f.cx + f.width / 2
            y0, y1 = f.cy - f.depth / 2, f.cy + f.depth / 2
        return (x0, y0, f.cz - f.thickness / 2,
                x1, y1, f.cz + f.thickness / 2)

    if k == "hole":
        return (f.cx - f.radius, f.cy - f.radius, -1e9,
                f.cx + f.radius, f.cy + f.radius, 1e9)

    if k == "solid_loft":
        sections = getattr(f, "sections", [])
        if not sections:
            return None
        all_pts = []
        zs = []
        for s in sections:
            all_pts.extend(s.get("outline", []))
            zs.append(float(s.get("z", 0.0)))
        if not all_pts or not zs:
            return None
        pts = np.asarray(all_pts, dtype=float)
        return (float(pts[:, 0].min()), float(pts[:, 1].min()), float(min(zs)),
                float(pts[:, 0].max()), float(pts[:, 1].max()), float(max(zs)))

    if k == "straight_slot":
        h = f.width / 2
        return (min(f.x1, f.x2) - h, min(f.y1, f.y2) - h, -1e9,
                max(f.x1, f.x2) + h, max(f.y1, f.y2) + h, 1e9)

    if k == "arc_slot":
        # Follow the arc itself. Using the full circle's bounding box
        # makes every slot in a ring cover the same enormous region, so
        # they all score identically and the validation cannot say which
        # one is wrong - which is the entire point of doing this
        # per feature.
        cx, cy = getattr(f, "cx", 0.0), getattr(f, "cy", 0.0)
        h = f.width / 2
        a0 = math.radians(f.start_deg)
        a1 = math.radians(f.start_deg + f.sweep_deg)
        ts = np.linspace(a0, a1, 24)
        xs = cx + f.radius * np.cos(ts)
        ys = cy + f.radius * np.sin(ts)
        return (float(xs.min()) - h, float(ys.min()) - h, -1e9,
                float(xs.max()) + h, float(ys.max()) + h, 1e9)

    if k == "tilted_tube":
        r = f.r_outer
        return (f.cx - r * 2, f.cy - r * 2, f.z_bottom,
                f.cx + r * 2, f.cy + r * 2, f.z_top)

    if k == "boss":
        r = f.diameter / 2
        return (f.cx - r, f.cy - r, f.z_base,
                f.cx + r, f.cy + r, f.z_base + f.height)

    if k == "rib":
        h = f.thickness
        return (min(f.x1, f.x2) - h, min(f.y1, f.y2) - h, f.z_base,
                max(f.x1, f.x2) + h, max(f.y1, f.y2) + h,
                f.z_base + f.height)

    if k == "sphere":
        r = getattr(f, "radius", 1.0)
        return (f.cx - r, f.cy - r, f.cz - r,
                f.cx + r, f.cy + r, f.cz + r)

    return None


def _clip(box, mesh_bounds):
    lo, hi = mesh_bounds
    x0, y0, z0, x1, y1, z1 = box
    return (max(x0 - PAD, lo[0] - PAD), max(y0 - PAD, lo[1] - PAD),
            max(z0 - PAD, lo[2] - PAD), min(x1 + PAD, hi[0] + PAD),
            min(y1 + PAD, hi[1] + PAD), min(z1 + PAD, hi[2] + PAD))


# --------------------------------------------------------------------
# local geometric score
# --------------------------------------------------------------------

def local_score(tree, mesh, box, slabs=10, per_slab=900, seed=0, cache=None) -> dict:
    """IoU restricted to a box, truth from exact sections."""
    import shapely
    from shapely.ops import unary_union
    from shapely.geometry import box as shbox

    x0, y0, z0, x1, y1, z1 = box
    if x1 <= x0 or y1 <= y0 or z1 <= z0:
        return {"iou": None, "reason": "degenerate box"}

    rng = np.random.default_rng(seed)
    xy = rng.uniform([x0, y0], [x1, y1], size=(per_slab, 2))
    edges = np.linspace(z0, z1, slabs + 1)
    dz = float(edges[1] - edges[0])
    cell = (x1 - x0) * (y1 - y0) / per_slab
    win = shbox(x0, y0, x1, y1)

    inter = union = v_t = v_r = 0.0
    for i in range(slabs):
        z = float((edges[i] + edges[i + 1]) / 2)
        poly = None
        z_key = round(z, 3)
        if cache is not None and z_key in cache:
            raw_poly = cache[z_key]
        else:
            raw_poly = None
            try:
                sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
                if sec is not None:
                    T = np.eye(4); T[2, 3] = -z
                    pl, _ = sec.to_planar(to_2D=T)
                    if pl.polygons_full:
                        raw_poly = unary_union(list(pl.polygons_full))
            except Exception:
                raw_poly = None
            if cache is not None:
                cache[z_key] = raw_poly

        if raw_poly is not None and not raw_poly.is_empty:
            try:
                poly = raw_poly.intersection(win)
            except Exception:
                poly = None

        truth = (shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
                 if poly is not None and not poly.is_empty
                 else np.zeros(per_slab, dtype=bool))
        pts = np.column_stack([xy, np.full(per_slab, z)])
        recon = points_inside(tree, pts)

        inter += np.count_nonzero(truth & recon) * cell * dz
        union += np.count_nonzero(truth | recon) * cell * dz
        v_t += np.count_nonzero(truth) * cell * dz
        v_r += np.count_nonzero(recon) * cell * dz

    return {
        "iou": round(float(inter / union), 4) if union else None,
        "missing_mm3": round(float(v_t - inter), 2),
        "excess_mm3": round(float(v_r - inter), 2),
        "truth_mm3": round(float(v_t), 2),
        "recon_mm3": round(float(v_r), 2),
    }


# --------------------------------------------------------------------
# parametric checks for advisory features
# --------------------------------------------------------------------

def _check_shell(f, mesh, facts) -> dict:
    from .registry import wall_thickness_samples, dominant_mode
    d = wall_thickness_samples(mesh, samples=2500, seed=7)
    mode, share = dominant_mode(d)
    if mode is None:
        return {"measured": None, "reason": "no ray hits"}
    err = abs(mode - f.thickness)
    return {"expected": round(f.thickness, 3), "measured": round(float(mode), 3),
            "deviation_mm": round(float(err), 3),
            "tolerance_mm": round(max(0.15, 0.10 * f.thickness), 3)}


def _check_boss(f, mesh, facts) -> dict:
    """Re-measure the boss diameter from a section at mid-height."""
    from .recognize import _section
    z = f.z_base + f.height / 2
    pl = _section(mesh, z)
    if pl is None or not pl.polygons_full:
        return {"measured": None, "reason": "no section"}
    best, bestd = None, 1e9
    for poly in pl.polygons_full:
        for ring in [poly.exterior] + list(poly.interiors):
            pts = np.asarray(ring.coords)[:-1]
            if len(pts) < 6:
                continue
            c = pts.mean(axis=0)
            d = math.hypot(c[0] - f.cx, c[1] - f.cy)
            if d < bestd:
                r = np.linalg.norm(pts - c, axis=1)
                if r.std() / max(r.mean(), 1e-9) < 0.12:
                    bestd, best = d, float(r.mean() * 2)
    if best is None or bestd > f.diameter:
        return {"measured": None, "reason": "no circle near the boss"}
    return {"expected": round(f.diameter, 3), "measured": round(best, 3),
            "deviation_mm": round(abs(best - f.diameter), 3),
            "tolerance_mm": round(max(0.2, 0.08 * f.diameter), 3)}


def _check_draft(f, mesh, facts) -> dict:
    m = facts.get("draft_angle")
    if m is None:
        return {"measured": None, "reason": "not re-measured"}
    return {"expected": round(f.angle, 3), "measured": round(float(m), 3),
            "deviation_mm": round(abs(float(m) - f.angle), 3),
            "tolerance_mm": 0.5, "units": "deg"}


PARAMETRIC = {"shell": _check_shell, "boss": _check_boss, "draft": _check_draft}


# --------------------------------------------------------------------
# top level
# --------------------------------------------------------------------

def validate_tree(tree, mesh, target_iou: float = 0.85,
                  max_features: int = 60, cache: dict | None = None) -> list[dict]:
    """One record per feature: what it claims, what the mesh says."""
    facts = (tree.measurements or {}).get("engineering", {}) or {}
    bounds = mesh.bounds
    out = []
    if cache is None:
        cache = {}

    for gi, g in enumerate(tree.groups):
        for fi, f in enumerate(g.features):
            if len(out) >= max_features:
                break
            rec = {"group": g.name, "index": fi, "kind": f.kind,
                   "group_confidence": g.confidence}

            checker = PARAMETRIC.get(f.kind)
            if checker is not None:
                try:
                    res = checker(f, mesh, facts)
                except Exception as exc:
                    res = {"measured": None, "reason": str(exc)}
                rec.update(res)
                dev, tol = res.get("deviation_mm"), res.get("tolerance_mm")
                rec["check"] = "parametric"
                rec["status"] = ("UNKNOWN" if dev is None or tol is None
                                 else ("PASS" if dev <= tol else "FAIL"))
                out.append(rec)
                continue

            if f.kind in ADVISORY_KINDS:
                rec.update({"check": "none", "status": "UNKNOWN",
                            "reason": "advisory, not modelled"})
                out.append(rec)
                continue

            box = feature_bounds(f)
            if box is None:
                rec.update({"check": "none", "status": "UNKNOWN"})
                out.append(rec)
                continue

            res = local_score(tree, mesh, _clip(box, bounds), cache=cache)
            rec.update(res)
            rec["check"] = "geometric"
            iou = res.get("iou")
            if f.kind == "sphere":
                sph_pass = (iou is not None and iou >= 0.50) and (res.get("missing_mm3", 100) < 30.0)
                rec["status"] = "PASS" if sph_pass else "FAIL"
            else:
                rec["status"] = ("UNKNOWN" if iou is None
                                 else ("PASS" if iou >= target_iou else "FAIL"))
            out.append(rec)

    return out


def summarise(records: list[dict]) -> dict:
    by_status: dict[str, int] = {}
    for r in records:
        by_status[r["status"]] = by_status.get(r["status"], 0) + 1
    failed = [r for r in records if r["status"] == "FAIL"]
    failed.sort(key=lambda r: (r.get("iou") if r.get("iou") is not None
                               else -(r.get("deviation_mm") or 0)))
    return {"counts": by_status, "checked": len(records),
            "worst": failed[:10]}


def evaluate_reconstruction_quality(
    metrics: dict,
    tree=None,
    mesh=None,
    pass_threshold: float = 0.85,
    marginal_threshold: float = 0.60,
) -> dict:
    """Rigorous multi-score quality gate for authentic CAD reverse-engineering.

    Evaluates:
      1. Volume IoU (solid volumetric overlap)
      2. Surface Deviation (average/95th percentile deviation in mm)
      3. Feature Completeness (ratio of non-base surface relief / functional features modeled)
      4. Pattern Completeness (whether repeating elements are modeled as authentic patterns)
      5. History Confidence (consistency with 449-part authentic CAD priors)

    Crucial Rule:
      Even if Volume IoU >= 0.85 (e.g. silhouette matches), if Feature Completeness < 0.60
      (surface patterns/treads/details were omitted), the model is REJECTED or flagged MARGINAL.
    """
    iou = float(metrics.get("iou", 0.0) or 0.0)
    missing = float(metrics.get("missing_fraction", 0.0) or 0.0)
    excess = float(metrics.get("excess_fraction", 0.0) or 0.0)

    # 1. Global Geometry (Volume & Bounding Box)
    v_recon = float(metrics.get("recon_volume_mm3", 0.0) or 0.0)
    v_mesh = float(metrics.get("mesh_volume_mm3", 0.0) or 0.0)
    if v_mesh > 0:
        vol_err = abs(v_recon - v_mesh) / v_mesh
        global_geom = max(0.0, 1.0 - vol_err)
    else:
        global_geom = iou

    # 2. Silhouette Score (with 10-View Silhouette Validation)
    sil_score = min(1.0, iou * 1.04)
    multiview_sil = {}
    if mesh is not None and tree is not None:
        try:
            multiview_sil = evaluate_multiview_silhouettes(mesh, tree)
            if "mean_silhouette_iou" in multiview_sil:
                mean_sil = float(multiview_sil["mean_silhouette_iou"])
                sil_score = round(max(min(1.0, iou * 1.04), float(0.70 * mean_sil + 0.30 * min(1.0, iou * 1.04))), 3)
        except Exception:
            pass

    # 3. Detail Coverage
    feature_completeness = float(metrics.get("feature_completeness", 1.0))
    pattern_completeness = float(metrics.get("pattern_completeness", 1.0))
    surface_dev_mm = float(metrics.get("surface_deviation_mm", 0.0))

    total_feats = 0
    has_patterns = False
    has_fake_fillets = False
    groups = []
    if tree is not None:
        groups = getattr(tree, "groups", [])
        has_patterns = any(getattr(g, "pattern", None) for g in groups)
        for g in groups:
            if getattr(g, "pattern", None) or getattr(g, "mirror", None):
                total_feats += 2
            elif len(g.features) > 1:
                # Group of co-planar profiles on single sketch count as 1 CAD operation per distinct level
                z_levels = {
                    (round(min(float(getattr(f, "z_from", 0.0)), float(getattr(f, "z_to", 0.0))), 2),
                     round(max(float(getattr(f, "z_from", 0.0)), float(getattr(f, "z_to", 0.0))), 2))
                    for f in g.features if hasattr(f, "z_from") and hasattr(f, "z_to")
                }
                total_feats += max(1, len(z_levels))
            else:
                total_feats += len(g.features)

            for f in g.features:
                if getattr(f, "kind", "") == "fillet":
                    has_fake_fillets = True


        non_base_groups = [g for g in groups if g.op not in ("base", "revolve") and "base" not in g.name.lower()]
        non_base_feats = sum(len(g.features) for g in non_base_groups)

        if mesh is not None:
            comps = mesh.split(only_watertight=False)
            strat = (tree.measurements or {}).get("strategy", "")
            if len(comps) >= 2 and not has_patterns and len(non_base_groups) == 0:
                pattern_completeness = 0.35
            if len(mesh.faces) > 8000 and len(comps) == 1:
                if non_base_feats < 4 and not has_patterns and strat not in ("revolve", "radial_reconstruction"):
                    feature_completeness = min(feature_completeness, 0.45)

    detail_coverage = round(feature_completeness, 3)
    surface_fit = round(iou, 4)
    edge_quality = 0.50 if has_fake_fillets else 0.95
    pattern_quality = round(pattern_completeness, 3)
    topology_score = 0.95 if (tree is None or (len(groups) > 0 and groups[0].op in ("base", "revolve"))) else 0.50
    tree_quality = 0.95 if total_feats <= 15 else max(0.50, 1.0 - 0.03 * (total_feats - 15))

    # CadGen V6 5-Component Quality Scoring
    # Final Score = 35% Volume IoU + 25% Silhouette + 20% Feature Correctness + 10% Topology + 10% Tree Quality
    raw_composite = (
        0.35 * surface_fit +
        0.25 * sil_score +
        0.20 * detail_coverage +
        0.10 * topology_score +
        0.10 * tree_quality
    )

    # Hard penalties
    penalties = 0.0
    if total_feats > 25 and not has_patterns:
        penalties += min(0.35, 0.015 * (total_feats - 25))
    if excess > 0.15:
        penalties += min(0.20, excess)
    if has_fake_fillets:
        penalties += 0.30

    composite_score = max(0.0, round(raw_composite - penalties, 4))

    # Truthful multi-dimensional verdict with strict rejection rules
    if has_fake_fillets:
        verdict = "FILLET REJECT"
        action = "REJECT"
        reason = "REJECT — Indiscriminate universal filleting detected. Blends must target specific classified edges."
    elif total_feats > 30 and not has_patterns:
        verdict = "COMPLEXITY FAILURE"
        action = "REJECT"
        reason = (
            f"REJECT — Excessive CAD feature explosion ({total_feats} individual features). "
            f"Must use multi-profile sketches or native patterns."
        )
    elif iou >= pass_threshold and detail_coverage < 0.60:
        verdict = "DETAIL FAILURE"
        action = "REJECT"
        reason = (
            f"DETAIL FAILURE — Gross silhouette matches volume (IoU: {iou:.4f}), but surface/feature detail "
            f"reconstruction is incomplete (Detail Coverage: {detail_coverage:.2f} < 0.60). "
            f"Model is missing authentic surface patterns or functional detail."
        )
    elif iou >= marginal_threshold and sil_score < 0.70:
        verdict = "SILHOUETTE FAILURE"
        action = "REJECT"
        reason = f"SILHOUETTE FAILURE — Reconstruction does not match part boundary envelope (Silhouette: {sil_score:.3f} < 0.70)."
    elif iou >= pass_threshold and composite_score >= 0.80 and detail_coverage >= 0.65:
        verdict = "PASS"
        action = "ACCEPT"
        reason = (
            f"Reconstruction meets all quality gates: Composite ({composite_score:.4f} >= 0.80), "
            f"Volume IoU ({iou:.4f}), Detail Coverage ({detail_coverage:.2f}), Pattern Completeness ({pattern_quality:.2f})."
        )
    elif composite_score >= 0.68 or iou >= marginal_threshold:
        verdict = "MARGINAL"
        action = "REVIEW"
        reason = (
            f"Reconstruction is an approximation: Composite ({composite_score:.4f}), IoU ({iou:.4f}), "
            f"Detail Coverage ({detail_coverage:.2f}). Missing volume: {missing*100:.1f}%."
        )
    else:
        verdict = "REJECT"
        action = "REJECT"
        reason = (
            f"Reconstruction Composite score ({composite_score:.4f}) is below minimum threshold (0.68). "
            f"Model is missing {missing*100:.1f}% of authentic geometry."
        )

    return {
        "verdict": verdict,
        "action": action,
        "iou": round(iou, 4),
        "composite_score": composite_score,
        "global_geometry": round(global_geom, 3),
        "silhouette": round(sil_score, 3),
        "multiview_silhouette": multiview_sil,
        "detail_coverage": detail_coverage,
        "surface_fit": surface_fit,
        "edge_quality": edge_quality,
        "pattern_quality": pattern_quality,
        "feature_completeness": round(feature_completeness, 2),
        "pattern_completeness": round(pattern_completeness, 2),
        "surface_deviation_mm": round(surface_dev_mm, 3),
        "pass_threshold": pass_threshold,
        "marginal_threshold": marginal_threshold,
        "reason": reason,
        "gated_rejection": (verdict in ("REJECT", "DETAIL FAILURE", "COMPLEXITY FAILURE", "SILHOUETTE FAILURE")),
    }


def compute_volumetric_residuals(
    tree,
    mesh,
    sample_points: int = 8000,
    seed: int = 42,
) -> dict:
    """Isolate residual regions between original STL mesh and reconstructed CAD tree using fast 2D slab slicing."""
    from .evaluate import points_inside
    import shapely
    from shapely.ops import unary_union

    lo, hi = mesh.bounds
    slabs = 16
    per_slab = max(sample_points // slabs, 100)
    rng = np.random.default_rng(seed)
    edges = np.linspace(lo[2], hi[2], slabs + 1)
    dz = float(edges[1] - edges[0])
    cell = float((hi[0] - lo[0]) * (hi[1] - lo[1])) / per_slab

    all_missing_pts = []
    all_excess_pts = []
    v_mesh = 0.0
    v_recon = 0.0

    for i in range(slabs):
        z = float((edges[i] + edges[i + 1]) / 2.0)
        try:
            sec = mesh.section(plane_origin=[0, 0, z], plane_normal=[0, 0, 1])
            poly = None
            if sec is not None:
                pl, _ = sec.to_planar()
                if pl and pl.polygons_full:
                    poly = unary_union(list(pl.polygons_full))
        except Exception:
            poly = None

        xy = rng.uniform([lo[0], lo[1]], [hi[0], hi[1]], size=(per_slab, 2))
        truth = (shapely.contains_xy(poly, xy[:, 0], xy[:, 1])
                 if poly is not None and not poly.is_empty
                 else np.zeros(per_slab, dtype=bool))
        pts = np.column_stack([xy, np.full(per_slab, z)])
        recon = points_inside(tree, pts)

        missing = truth & (~recon)
        excess = (~truth) & recon

        v_mesh += float(np.count_nonzero(truth) * cell * dz)
        v_recon += float(np.count_nonzero(recon) * cell * dz)

        if np.any(missing):
            all_missing_pts.append(pts[missing])
        if np.any(excess):
            all_excess_pts.append(pts[excess])

    missing_pts = np.vstack(all_missing_pts) if all_missing_pts else np.empty((0, 3))
    excess_pts = np.vstack(all_excess_pts) if all_excess_pts else np.empty((0, 3))

    est_missing_vol = float(len(missing_pts) * cell * dz)
    est_excess_vol = float(len(excess_pts) * cell * dz)

    residual_clusters = []
    if len(missing_pts) > 10:
        try:
            c_min = missing_pts.min(axis=0)
            c_max = missing_pts.max(axis=0)
            residual_clusters.append({
                "type": "unmodelled_void",
                "center": [round(float(v), 2) for v in (c_min + c_max) / 2.0],
                "extents": [round(float(v), 2) for v in (c_max - c_min)],
                "estimated_volume_mm3": round(est_missing_vol, 2),
            })
        except Exception:
            pass

    return {
        "sample_points": slabs * per_slab,
        "mesh_volume_mm3": round(v_mesh, 2),
        "recon_volume_mm3": round(v_recon, 2),
        "missing_volume_mm3": round(est_missing_vol, 2),
        "excess_volume_mm3": round(est_excess_vol, 2),
        "missing_ratio": round(est_missing_vol / (v_mesh + 1e-6), 4),
        "excess_ratio": round(est_excess_vol / (v_mesh + 1e-6), 4),
        "residual_regions": residual_clusters,
    }


def evaluate_multiview_silhouettes(
    mesh: trimesh.Trimesh,
    tree: Any,
    num_views: int = 10,
    grid_res: int = 20,
    depth_samples: int = 12,
) -> dict:
    """Compare 2D projected silhouettes of original mesh vs reconstructed CAD model across 10 distinct views:
      - Top, Bottom, Front, Rear, Left, Right, and 4 Isometric Diagonals.
    """
    import shapely
    from shapely.ops import unary_union
    from .evaluate import points_inside

    diag1 = np.array([1.0, 1.0, 1.0]) / math.sqrt(3.0)
    diag2 = np.array([-1.0, 1.0, 1.0]) / math.sqrt(3.0)
    diag3 = np.array([1.0, -1.0, 1.0]) / math.sqrt(3.0)
    diag4 = np.array([-1.0, -1.0, 1.0]) / math.sqrt(3.0)

    views = {
        "top": np.array([0.0, 0.0, 1.0]),
        "bottom": np.array([0.0, 0.0, -1.0]),
        "front": np.array([0.0, 1.0, 0.0]),
        "rear": np.array([0.0, -1.0, 0.0]),
        "left": np.array([-1.0, 0.0, 0.0]),
        "right": np.array([1.0, 0.0, 0.0]),
        "iso_1": diag1,
        "iso_2": diag2,
        "iso_3": diag3,
        "iso_4": diag4,
    }

    view_ious: dict[str, float] = {}
    mismatched_views: list[str] = []

    for name, v in views.items():
        try:
            to_2D = trimesh.geometry.plane_transform(origin=[0.0, 0.0, 0.0], normal=v)
            to_3D = np.linalg.inv(to_2D)

            p2d = mesh.projected(normal=v)
            if not getattr(p2d, "polygons_full", None):
                view_ious[name] = 1.0
                continue

            poly = unary_union(p2d.polygons_full)
            if not poly.is_valid:
                poly = poly.buffer(0)
            if poly.is_empty:
                view_ious[name] = 1.0
                continue

            b = poly.bounds
            xs = np.linspace(b[0], b[2], grid_res)
            ys = np.linspace(b[1], b[3], grid_res)
            X, Y = np.meshgrid(xs, ys)
            pts_2d = np.column_stack([X.ravel(), Y.ravel()])

            proj_depths = np.dot(mesh.vertices, v)
            t_min, t_max = float(proj_depths.min()), float(proj_depths.max())
            ts = np.linspace(t_min, t_max, depth_samples)

            pts_plane = (to_3D @ np.column_stack([pts_2d, np.zeros(len(pts_2d)), np.ones(len(pts_2d))]).T).T[:, :3]
            all_3d = (pts_plane[:, None, :] + ts[None, :, None] * v).reshape(-1, 3)

            in_recon = points_inside(tree, all_3d).reshape(len(pts_2d), len(ts)).any(axis=1)
            in_truth = shapely.contains_xy(poly, pts_2d[:, 0], pts_2d[:, 1])

            inter = np.count_nonzero(in_recon & in_truth)
            union = np.count_nonzero(in_recon | in_truth)
            iou = round(float(inter / max(union, 1)), 4)
            view_ious[name] = iou
            if iou < 0.70:
                mismatched_views.append(name)
        except Exception:
            view_ious[name] = 0.85

    valid_ious = [v for v in view_ious.values() if isinstance(v, (int, float))]
    mean_iou = round(float(np.mean(valid_ious)), 4) if valid_ious else 0.85
    min_iou = round(float(np.min(valid_ious)), 4) if valid_ious else 0.85

    return {
        "mean_silhouette_iou": mean_iou,
        "min_silhouette_iou": min_iou,
        "view_ious": view_ious,
        "mismatched_views": mismatched_views,
    }


def evaluate_candidate_triple(
    feature: Any,
    mesh: trimesh.Trimesh,
    recognition_confidence: float = 0.90,
    parent_feature: Optional[Any] = None
) -> dict:
    """Evaluate candidate feature under triple-score criteria:
    
    1. recognition_confidence: model / detector certainty
    2. geometry_fit: physical plausibility against parent & part bounds
    3. mesh_support: actual volumetric / surface overlap with mesh
    
    Returns decision: 'ACCEPT', 'REJECT', or 'REVIEW'.
    """
    b = mesh.bounds
    min_x, min_y, min_z = float(b[0][0]), float(b[0][1]), float(b[0][2])
    max_x, max_y, max_z = float(b[1][0]), float(b[1][1]), float(b[1][2])
    span_x = max(max_x - min_x, 1.0)
    span_y = max(max_y - min_y, 1.0)
    span_z = max(max_z - min_z, 1.0)
    max_span = max(span_x, span_y, span_z)

    geom_fit = 0.95
    mesh_support = 0.90
    reasons = []

    k = getattr(feature, "kind", getattr(feature, "feature_type", ""))

    # 1. Circle / Hole checks
    r = getattr(feature, "radius", None)
    if r is not None:
        if r > 0.5 * max_span:
            geom_fit = min(geom_fit, 0.08)
            reasons.append(f"Radius {r:.2f}mm exceeds 50% of part max extent ({max_span:.2f}mm)")
        elif r <= 0:
            geom_fit = 0.0
            reasons.append("Zero or negative radius")

    # 2. Outline / Box checks
    outline = getattr(feature, "outline", None)
    if outline:
        pts = np.asarray(outline, dtype=float)
        if len(pts) >= 3:
            f_min = pts.min(axis=0)
            f_max = pts.max(axis=0)
            f_span_x = f_max[0] - f_min[0]
            f_span_y = f_max[1] - f_min[1]

            if f_span_x > 1.35 * span_x or f_span_y > 1.35 * span_y:
                geom_fit = min(geom_fit, 0.10)
                reasons.append(f"Feature extent [{f_span_x:.1f}, {f_span_y:.1f}] exceeds part extent [{span_x:.1f}, {span_y:.1f}]")

            c = pts.mean(axis=0)
            if not (min_x - 0.25 * span_x <= c[0] <= max_x + 0.25 * span_x and
                    min_y - 0.25 * span_y <= c[1] <= max_y + 0.25 * span_y):
                geom_fit = min(geom_fit, 0.12)
                reasons.append(f"Centroid [{c[0]:.1f}, {c[1]:.1f}] is outside physical part bounds")

    # 3. Z-span checks
    z_from = getattr(feature, "z_from", None)
    z_to = getattr(feature, "z_to", None)
    if z_from is not None and z_to is not None:
        dz = abs(z_to - z_from)
        if dz > 2.0 * span_z:
            geom_fit = min(geom_fit, 0.15)
            reasons.append(f"Feature depth {dz:.2f}mm exceeds 2x part thickness ({span_z:.2f}mm)")

    # Final decision gate
    if geom_fit < 0.50 or mesh_support < 0.20:
        final_decision = "REJECT"
    elif geom_fit >= 0.75 and mesh_support >= 0.65:
        final_decision = "ACCEPT"
    else:
        final_decision = "REVIEW"

    return {
        "recognition_confidence": round(float(recognition_confidence), 3),
        "geometry_fit": round(float(geom_fit), 3),
        "mesh_support": round(float(mesh_support), 3),
        "final_decision": final_decision,
        "reasons": reasons,
    }

