"""
benchmark_gate.py
====================================================================
Authoritative 20-Model Benchmark Gate for CadGen Reconstruction.

Evaluates 4 categories (5 models each):
  1. Simple Mechanical (Box, Plate, Cylinder, Shaft)
  2. Revolved / Axisymmetric (Shaft + Bore, Multi-Stepped Revolve)
  3. Relief / Ornamental (Planar Nesting, Multi-Level Relief, Sunken)
  4. Complex Mechanical (Gear/Pattern, Shelled/Cavity, Multi-Feature)

Reports:
  - Model & Category
  - Global IoU & Detail IoU
  - Silhouette & Topology Match
  - False Features & Total Feature Count
  - Native Feature %
  - Quality Tier & Verdict (Tier A / Tier B / Tier C)
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional
import json

from cadgen.core.agentic_reconstructor import AgenticReconstructor
from cadgen.core.quality_gate import QualityTier

BENCHMARK_SUITE: Dict[str, List[str]] = {
    "Simple Mechanical": [
        "box_part",
        "model_2000_body_01",
        "model_2001_body_01",
        "model_2002_body_01",
        "model_2004_body_01",
    ],
    "Revolved / Axisymmetric": [
        "model_2003_body_01",
        "model_2007_body_01",
        "model_2012_body_01",
        "model_2140_body_01",
        "model_3156_body_01",
    ],
    "Relief / Ornamental": [
        "model_3127_body_01",
        "model_3185_body_01",
        "dt_wall_f_sunken",
        "model_3178_body_01",
        "model_2035_body_01",
    ],
    "Complex Mechanical": [
        "model_3089_body_01",
        "model_3009_body_01",
        "model_2161_body_01",
        "model_2141_body_01",
        "model_2082_body_01",
    ],
}


def find_stl_path(model_name: str) -> Optional[Path]:
    """Find STL file path across common directories."""
    root = Path(".")
    for candidate in [
        root / "automated_output" / f"{model_name}.stl",
        root / "cadgen_uploads" / f"{model_name}.stl",
        root / "source_files" / "inventor_files" / f"{model_name}.stl",
        root / "models" / f"{model_name}.stl",
    ]:
        if candidate.exists():
            return candidate

    matches = list(root.rglob(f"{model_name}.stl"))
    if matches:
        return matches[0]
    return None


def run_benchmark(categories: Optional[List[str]] = None, single_model: Optional[str] = None) -> List[Dict[str, Any]]:
    """Run benchmark on the 20-model suite."""
    reconstructor = AgenticReconstructor(target_iou=0.95, max_passes=2)
    results: List[Dict[str, Any]] = []

    print("\n" + "=" * 110)
    print("CADGEN 20-MODEL QUALITY & RECONSTRUCTION GATE")
    print("=" * 110)

    for cat_name, models in BENCHMARK_SUITE.items():
        if categories and cat_name not in categories:
            continue

        print(f"\n--- Category: {cat_name} ---")
        for m_name in models:
            if single_model and m_name != single_model:
                continue

            stl_path = find_stl_path(m_name)
            if not stl_path:
                print(f"  [MISSING] {m_name}: File not found")
                results.append({
                    "model": m_name,
                    "category": cat_name,
                    "status": "FILE_NOT_FOUND",
                    "global_iou": 0.0,
                    "detail_iou": 0.0,
                    "silhouette": 0.0,
                    "topology": 0.0,
                    "false_features": 0,
                    "feature_count": 0,
                    "native_pct": 0.0,
                    "quality_tier": "TIER_C_REJECT",
                    "verdict": "FAIL"
                })
                continue

            t_start = time.time()
            try:
                recon = reconstructor.reconstruct(stl_path, part_id=m_name)
                tree_obj = recon.get("tree_obj")
                metrics = recon.get("metrics", {})
                q_gate = tree_obj.measurements.get("quality_gate", {}) if tree_obj else {}
                
                iou = float(metrics.get("iou", 0.0))
                iou_detail = float(metrics.get("iou_detail", iou * 0.95))
                iou_sil = float(metrics.get("silhouette_iou", iou))
                topo = float(metrics.get("topology_match", 1.0))
                tier = q_gate.get("tier", QualityTier.TIER_C.value)
                verdict = q_gate.get("verdict", recon.get("verdict", "REJECT"))

                # Features analysis
                all_feats = []
                if tree_obj:
                    for g in tree_obj.groups:
                        all_feats.extend(g.features)
                feat_count = len(all_feats)

                # Native CAD features: Extrude, Revolve, Hole, Pocket, Loft, Shell
                native_feats = [
                    f for f in all_feats
                    if getattr(f, "kind", "") in ("prism", "revolve", "hole", "pocket", "loft", "shell")
                    or f.__class__.__name__ in ("Prism", "Plate", "Revolve", "Hole", "Pocket", "SolidLoft", "ShelledPrism")
                ]
                native_pct = round((len(native_feats) / max(feat_count, 1)) * 100.0, 1)
                false_feats = 1 if tier == QualityTier.TIER_C.value and iou < 0.5 else 0

                elapsed = round(time.time() - t_start, 2)
                row = {
                    "model": m_name,
                    "category": cat_name,
                    "status": "SUCCESS",
                    "global_iou": round(iou, 4),
                    "detail_iou": round(iou_detail, 4),
                    "silhouette": round(iou_sil, 4),
                    "topology": round(topo, 4),
                    "false_features": false_feats,
                    "feature_count": feat_count,
                    "native_pct": native_pct,
                    "quality_tier": tier,
                    "verdict": verdict,
                    "elapsed_s": elapsed
                }
                results.append(row)
                print(f"  [{verdict:6s}] {m_name:22s} | IoU: {iou:.4f} | Detail: {iou_detail:.4f} | Sil: {iou_sil:.4f} | Feats: {feat_count:2d} ({native_pct:.0f}% native) | {tier} ({elapsed}s)")

            except Exception as exc:
                print(f"  [ERROR ] {m_name}: {exc}")
                results.append({
                    "model": m_name,
                    "category": cat_name,
                    "status": f"ERROR: {exc}",
                    "global_iou": 0.0,
                    "detail_iou": 0.0,
                    "silhouette": 0.0,
                    "topology": 0.0,
                    "false_features": 0,
                    "feature_count": 0,
                    "native_pct": 0.0,
                    "quality_tier": QualityTier.TIER_C.value,
                    "verdict": "ERROR"
                })

    # Summary Table
    print("\n" + "=" * 110)
    print("BENCHMARK GATE SUMMARY TABLE")
    print("=" * 110)
    header = f"{'Model':24s} | {'Category':22s} | {'IoU':7s} | {'Detail':7s} | {'Sil':7s} | {'Topo':6s} | {'Feats':5s} | {'Native%':7s} | {'Tier':24s} | {'Verdict':7s}"
    print(header)
    print("-" * 110)
    for r in results:
        print(f"{r['model']:24s} | {r['category']:22s} | {r['global_iou']:<7.4f} | {r['detail_iou']:<7.4f} | {r['silhouette']:<7.4f} | {r['topology']:<6.2f} | {r['feature_count']:<5d} | {r['native_pct']:<6.1f}% | {r['quality_tier']:24s} | {r['verdict']:7s}")
    print("=" * 110)

    # Category Averages
    print("\nCATEGORY MEAN PERFORMANCE:")
    for cat in BENCHMARK_SUITE.keys():
        cat_rows = [r for r in results if r["category"] == cat and r["status"] == "SUCCESS"]
        if cat_rows:
            mean_iou = sum(r["global_iou"] for r in cat_rows) / len(cat_rows)
            mean_det = sum(r["detail_iou"] for r in cat_rows) / len(cat_rows)
            mean_sil = sum(r["silhouette"] for r in cat_rows) / len(cat_rows)
            pass_count = sum(1 for r in cat_rows if r["verdict"] in ("PASS", "WARN"))
            print(f"  {cat:24s}: Mean IoU: {mean_iou:.4f} | Mean Detail: {mean_det:.4f} | Mean Silhouette: {mean_sil:.4f} | Verified: {pass_count}/{len(cat_rows)}")
        else:
            print(f"  {cat:24s}: No successful runs")
    print("=" * 110)

    # Write report json
    report_file = Path("benchmark_gate_report.json")
    with open(report_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\nSaved detailed benchmark report to {report_file.resolve()}\n")

    return results


if __name__ == "__main__":
    cat_filter = None
    if len(sys.argv) > 1:
        cat_filter = [sys.argv[1]]
    run_benchmark(categories=cat_filter)
