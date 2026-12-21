"""
run_corpus_rl_inventor.py
====================================================================
Hermes RL Agent Live Autodesk Inventor Corpus Verification & Refinement.

Runs the Reinforcement Learning CAD agent connected directly to live Autodesk
Inventor across the corpus STLs:
  - Verifies every candidate feature action in live Autodesk Inventor.
  - Computes multi-objective reward incorporating real CAD kernel solid volume,
    built features, and rejects failed features.
  - Improves models iteratively toward authentic human .ipt ground truth.
  - Persists learned trajectory priors to cadgen/corpus_priors.json.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
except Exception:
    pass

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import trimesh

from cadgen.core import emit_vba, evaluate, inventor_desktop
from cadgen.core.cad_knowledge_base import get_knowledge_base
from cadgen.core.ir import Tree
from cadgen.core.rl_agent import CADEnvironment, RLCadAgent, load_ipt_ground_truth


def discover_corpus_models(
    corpus_dir: Path,
    stls_dir: Path,
    filter_pattern: Optional[str] = None,
    specific_models: Optional[List[str]] = None,
) -> List[Dict[str, Any]]:
    """Find STL models and their matching initial CAD trees."""
    found = []
    
    if specific_models:
        model_names = specific_models
    else:
        # Check automated_output for all STLs
        stl_files = sorted(stls_dir.glob("*.stl"))
        model_names = [f.stem for f in stl_files]

    # Pre-index all available IPT files and trees for O(1) lookups
    ipt_stems = {f.stem for f in corpus_dir.glob("*.ipt")}
    tree_map = {f.name: f for f in corpus_dir.glob("*.tree.json")}
    cand_tree_map = {f.name: f for f in stls_dir.glob("*.tree.json")}

    for m in model_names:
        clean_m = m.replace(".stl", "").replace(".tree.json", "")
        if filter_pattern and filter_pattern not in clean_m:
            continue

        stl_path = stls_dir / f"{clean_m}.stl"
        if not stl_path.is_file():
            # Check cad_dataset
            cand = PROJECT_ROOT / "cad_dataset" / "parts" / clean_m / f"{clean_m}.stl"
            if cand.is_file():
                stl_path = cand
            else:
                continue

        tree_path = (
            tree_map.get(f"{clean_m}.tree.json")
            or tree_map.get(f"{clean_m}_refined.tree.json")
            or cand_tree_map.get(f"{clean_m}.tree.json")
        )
        if tree_path and tree_path.is_file():
            try:
                raw_tree = json.loads(tree_path.read_text(encoding="utf-8"))
                grps = raw_tree.get("groups", [])
                # Reject legacy profile stack trees to force fresh human CAD reconstruction
                if any("profile_stack" in g.get("name", "").lower() or "stack" in g.get("name", "").lower() for g in grps):
                    tree_path = None
                elif sum(len(g.get("features", [])) for g in grps) > 10 and len(grps) <= 2:
                    tree_path = None
            except Exception:
                pass

        has_ipt = clean_m in ipt_stems or any(stem in clean_m for stem in ipt_stems)
        found.append({
            "model_id": clean_m,
            "stl_path": stl_path,
            "tree_path": tree_path,
            "has_ipt": has_ipt,
        })

    # Prioritize models with authentic IPT ground truth, then models with trees, then name
    found.sort(key=lambda x: (0 if x["has_ipt"] else (1 if x["tree_path"] else 2), x["model_id"]))
    return found


def _clean_stale_inventor_docs():
    def _close_impl():
        import pythoncom
        try:
            pythoncom.CoInitialize()
        except Exception:
            pass
        try:
            from cadgen.core import inventor_live
            app = inventor_live.connect()
            while app.Documents.Count > 0:
                doc = app.Documents.Item(1)
                doc.Close(True)
        except Exception:
            pass
    try:
        from cadgen.core import inventor_desktop
        inventor_desktop._run_in_desktop_thread(_close_impl, timeout=10.0)
    except Exception:
        pass


def run_rl_on_model(
    model_info: Dict[str, Any],
    backend: str = "hermes",
    max_episodes: int = 8,
    target_reward: float = 88.0,
    out_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Execute Hermes RL optimization on a single STL with live Inventor verification."""
    _clean_stale_inventor_docs()
    model_id = model_info["model_id"]
    stl_path = model_info["stl_path"]
    tree_path = model_info["tree_path"]
    out_dir = out_dir or (PROJECT_ROOT / "cadgen_corpus")

    print("\n" + "#" * 70)
    print(f"# Processing: {model_id}")
    print(f"# STL:        {stl_path}")
    print(f"# Tree:       {tree_path}")
    print("#" * 70)

    # Load mesh
    mesh = trimesh.load(str(stl_path), force="mesh")

    # Load or reconstruct baseline tree
    if tree_path and tree_path.is_file():
        tree_dict = json.loads(tree_path.read_text(encoding="utf-8"))
        tree = Tree.from_dict(tree_dict)
    else:
        print(f"[RL-CORPUS] Generating initial baseline tree for {model_id}...")
        from cadgen.core import agentic_reconstructor
        recon = agentic_reconstructor.reconstruct(stl_path=stl_path, part_id=model_id, use_rl=False)
        tree = recon.tree

    # Load authentic IPT ground truth or recipe priors
    ipt_data = load_ipt_ground_truth(model_id, mesh=mesh)

    # Initialize CAD environment with Live Inventor active
    env = CADEnvironment(
        tree=tree,
        mesh=mesh,
        ipt_data=ipt_data or {},
        stl_path=stl_path,
        live_inventor=True,
    )

    # Baseline metrics
    init_metrics = env.get_current_metrics()
    init_reward = env.compute_reward(init_metrics)

    # Run RL Agent
    agent = RLCadAgent(
        backend=backend,
        target_reward=target_reward,
        max_episodes=max_episodes,
        live_inventor=True,
        checkpoint_dir=out_dir,
    )

    res = agent.optimize(env)
    best_tree = res.get("best_tree", tree)
    best_metrics = res.get("best_metrics", init_metrics)
    best_reward = res.get("best_reward", init_reward)

    # Save output artifacts
    out_tree = out_dir / f"{model_id}_refined.tree.json"
    out_vba = out_dir / f"{model_id}_refined.vba"
    out_report = out_dir / f"{model_id}_report.json"

    out_tree.write_text(json.dumps(best_tree.to_dict(), indent=2), encoding="utf-8")
    out_vba.write_text(emit_vba.emit(best_tree), encoding="utf-8")

    report_payload = {
        "model_id": model_id,
        "initial": {
            "iou": init_metrics.get("iou", 0.0),
            "vol_error_pct": init_metrics.get("vol_error_pct", 100.0),
            "reward": init_reward,
            "live_built": init_metrics.get("live_built_count", 0),
            "live_failed": init_metrics.get("live_failed_count", 0),
        },
        "optimized": {
            "iou": best_metrics.get("iou", 0.0),
            "vol_error_pct": best_metrics.get("vol_error_pct", 100.0),
            "reward": best_reward,
            "live_built": best_metrics.get("live_built_count", 0),
            "live_failed": best_metrics.get("live_failed_count", 0),
            "live_volume_mm3": best_metrics.get("live_volume_mm3", 0.0),
        },
        "episodes": len(res.get("episodes", [])),
        "duration_s": res.get("duration_s", 0.0),
    }
    out_report.write_text(json.dumps(report_payload, indent=2), encoding="utf-8")

    return report_payload


def main():
    parser = argparse.ArgumentParser(description="Hermes RL CAD Agent Live Inventor Corpus Runner")
    parser.add_argument("--models", type=str, default=None, help="Comma-separated list of model IDs")
    parser.add_argument("--filter", type=str, default=None, help="Substring filter on model ID")
    parser.add_argument("--limit", type=int, default=0, help="Max models to process (0 for unlimited until time budget expires)")
    parser.add_argument("--duration-hours", type=float, default=1.0, help="Execution time budget in hours (default: 1.0 hour)")
    parser.add_argument("--duration-minutes", type=float, default=None, help="Execution time budget in minutes")
    parser.add_argument("--backend", type=str, default="hermes", choices=["hermes", "gemini", "auto", "policy"], help="RL policy proposal backend")
    parser.add_argument("--max-episodes", type=int, default=8, help="Max RL episodes per model")
    parser.add_argument("--target-reward", type=float, default=88.0, help="Target RL scalar reward")
    parser.add_argument("--out-dir", type=str, default="cadgen_corpus", help="Output directory")
    args = parser.parse_args()

    # Calculate time budget in seconds
    if args.duration_minutes is not None:
        time_budget_s = float(args.duration_minutes) * 60.0
    else:
        time_budget_s = float(args.duration_hours) * 3600.0

    # 1. Check live Autodesk Inventor connection
    print("=" * 70)
    print("CHECKING LIVE AUTODESK INVENTOR CONNECTION ON INTERACTIVE DESKTOP...")
    status = inventor_desktop.get_inventor_status()
    print(f"Inventor Status: {status}")
    if not status.get("available"):
        print("[WARNING] Autodesk Inventor not detected on interactive desktop.")
        print("Please start Autodesk Inventor Professional 2027.")
    else:
        print(f"[SUCCESS] Connected to {status.get('version')} (Active Document: {status.get('document')})")
    print(f"[RL-CORPUS] Total Time Budget: {time_budget_s:.0f}s ({time_budget_s/3600:.2f} hours)")
    print("=" * 70)

    corpus_dir = PROJECT_ROOT / args.out_dir
    stls_dir = PROJECT_ROOT / "automated_output"
    corpus_dir.mkdir(parents=True, exist_ok=True)

    specific = [m.strip() for m in args.models.split(",")] if args.models else None

    models = discover_corpus_models(
        corpus_dir=corpus_dir,
        stls_dir=stls_dir,
        filter_pattern=args.filter,
        specific_models=specific,
    )

    if not models:
        print("No models matched the search criteria.")
        sys.exit(1)

    if args.limit > 0:
        models_to_run = models[: args.limit]
    else:
        models_to_run = models

    print(f"Total available models: {len(models_to_run)}")

    results = []
    t_start = time.time()
    summary_path = corpus_dir / "rl_live_run_summary.json"

    idx = 0
    cycle = 1
    while True:
        elapsed = time.time() - t_start
        if elapsed >= time_budget_s:
            print(f"\n[RL-CORPUS] Time budget reached ({elapsed:.1f}s >= {time_budget_s:.0f}s). Completing run.")
            break
        if idx >= len(models_to_run):
            if args.limit > 0:
                print(f"\n[RL-CORPUS] Limit of {args.limit} models reached. Completing run.")
                break
            idx = 0
            cycle += 1
            print(f"\n[RL-CORPUS] Completed pass {cycle-1}. Starting pass {cycle} across models...")

        m = models_to_run[idx]
        idx += 1
        rem_time = max(0.0, time_budget_s - (time.time() - t_start))
        print(f"\n>>> [Pass {cycle} | Model {idx}/{len(models_to_run)}] Optimizing {m['model_id']} | Elapsed: {elapsed/60:.1f}m / Rem: {rem_time/60:.1f}m...")

        try:
            r = run_rl_on_model(
                m,
                backend=args.backend,
                max_episodes=args.max_episodes,
                target_reward=args.target_reward,
                out_dir=corpus_dir,
            )
            results.append(r)

            # Persist intermediate summary
            summary_payload = {
                "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                "elapsed_seconds": round(time.time() - t_start, 1),
                "budget_seconds": time_budget_s,
                "models_processed": len(results),
                "results": results,
            }
            summary_path.write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

        except Exception as exc:
            print(f"[ERROR] Failed processing {m['model_id']}: {exc}")
            import traceback
            traceback.print_exc()

    t_total = time.time() - t_start

    # Summary Table
    print("\n" + "=" * 95)
    print(f"HERMES RL LIVE INVENTOR OPTIMIZATION SUMMARY ({len(results)} Models in {t_total:.1f}s / {t_total/60:.1f} min)")
    print("=" * 95)
    print(f"{'Model ID':<24} | {'Initial IoU':<11} | {'Final IoU':<10} | {'Vol Err %':<10} | {'Live Features':<14} | {'Reward':<12}")
    print("-" * 95)

    for r in results:
        init = r["initial"]
        opt = r["optimized"]
        m_id = r["model_id"]
        iou_str = f"{init['iou']:.4f} -> {opt['iou']:.4f}"
        vol_str = f"{opt['vol_error_pct']:.2f}%"
        feat_str = f"{opt['live_built']} built, {opt['live_failed']} fail"
        rew_str = f"{init['reward']:.1f} -> {opt['reward']:.1f}"
        print(f"{m_id:<24} | {init['iou']:<11.4f} | {opt['iou']:<10.4f} | {vol_str:<10} | {feat_str:<14} | {rew_str:<12}")

    print("=" * 95)
    print("Refined models, summary JSON, and VBA scripts saved to:", corpus_dir)


if __name__ == "__main__":
    main()
