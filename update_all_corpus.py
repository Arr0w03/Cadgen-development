import json
from pathlib import Path
from cadgen.core.agentic_reconstructor import AgenticReconstructor

CORPUS = Path("cadgen_corpus")
CORPUS.mkdir(parents=True, exist_ok=True)
recon = AgenticReconstructor()

parts = [
    ("model_2082_body_01", Path("cadgen_uploads/model_2082_body_01.stl")),
    ("model_3202_body_01", Path("cadgen_uploads/model_3202_body_01.stl")),
    ("model_3099_body_22", Path("cadgen_uploads/model_3099_body_22.stl")),
    ("model_3335_body_13", Path("automated_output/model_3335_body_13.stl")),
]

for part_id, stl in parts:
    if not stl.is_file():
        continue
    print(f"Reconstructing {part_id} from {stl}...")
    res = recon.reconstruct(stl, part_id=part_id)
    tree = res["tree_obj"]
    (CORPUS / f"{part_id}.tree.json").write_text(tree.to_json(), encoding="utf-8")
    (CORPUS / f"{part_id}.vba").write_text(res["vba"], encoding="utf-8")
    (CORPUS / f"{part_id}.validation.json").write_text(
        json.dumps({
            "part_id": part_id,
            "strategy": res["strategy"],
            "verdict": res["verdict"],
            "confidence": tree.confidence,
            "metrics": res["metrics"],
            "checks": res["checks"],
            "groups": [g.name for g in tree.groups],
        }, indent=2), encoding="utf-8"
    )
    fg = res.get("feature_graph") or tree.measurements.get("feature_graph")
    if fg:
        (CORPUS / f"{part_id}.feature_graph.json").write_text(
            json.dumps(fg, indent=2), encoding="utf-8"
        )
    print(f"Done {part_id}: strategy={res['strategy']}, iou={res['metrics'].get('iou')}, groups={len(tree.groups)}")
