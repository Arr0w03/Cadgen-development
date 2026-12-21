"""
ipt_extractor.py
====================================================================
IPTExtractor: Extract structured CAD history, sketches, parameters,
and geometric signatures from 450+ Autodesk Inventor .ipt files.

Converts raw binary/OLE .ipt files into structured JSON training units:
  - feature_tree.json
  - sketches.json
  - parameters.json
  - dependencies.json
  - geometry_signatures.json
  - part.json
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from cadgen.extractors.ipt_batch_extractor import (
    extract_headless,
    extract_ipt,
    BatchExtractor,
    DEFAULT_OUTPUT_DIR,
)


class IPTExtractor:
    """Unified extractor for Autodesk Inventor .ipt files."""

    def __init__(self, mode: str = "auto", output_dir: Path | str | None = None):
        """
        mode: 'headless' (fast OLE parsing), 'native' (Inventor COM/API), or 'auto'.
        """
        self.mode = mode
        self.output_dir = Path(output_dir) if output_dir else DEFAULT_OUTPUT_DIR

    def extract_file(self, ipt_path: Path | str, out_dir: Path | str | None = None) -> Dict[str, Any]:
        """Extract all feature, sketch, parameter, and dependency metadata for one part."""
        ipt_p = Path(ipt_path)
        target_dir = Path(out_dir) if out_dir else (self.output_dir / ipt_p.stem)
        target_dir.mkdir(parents=True, exist_ok=True)

        # 1. Run extraction
        if self.mode == "headless":
            res = extract_headless(ipt_p, target_dir)
        elif self.mode == "native":
            res = extract_ipt(ipt_p, target_dir, mode="native")
        else:
            # Auto: try native if Inventor COM is active, otherwise headless
            res = extract_ipt(ipt_p, target_dir, mode="auto")

        # 2. Guarantee dependencies.json is generated
        dep_file = target_dir / "dependencies.json"
        if not dep_file.is_file():
            tree_file = target_dir / "feature_tree.json"
            deps: List[Dict[str, Any]] = []
            if tree_file.is_file():
                try:
                    tree_data = json.loads(tree_file.read_text(encoding="utf-8"))
                    feats = tree_data if isinstance(tree_data, list) else tree_data.get("features", [])
                    prev_id = None
                    for f in feats:
                        fid = f.get("name") or f"feat_{f.get('order', len(deps)+1)}"
                        d_entry = {
                            "feature_id": fid,
                            "type": f.get("type", "Extrusion"),
                            "depends_on": [prev_id] if prev_id else [],
                        }
                        deps.append(d_entry)
                        prev_id = fid
                except Exception:
                    pass
            dep_file.write_text(json.dumps(deps, indent=2), encoding="utf-8")

        return res

    def extract_directory(self, ipt_dir: Path | str, recursive: bool = True) -> Dict[str, Any]:
        """Batch extract all .ipt files in a directory."""
        batch = BatchExtractor(output_root=self.output_dir, mode=self.mode)
        return batch.process_directory(Path(ipt_dir))


def extract(ipt_path: Path | str, out_dir: Path | str | None = None) -> Dict[str, Any]:
    """Convenience helper to extract a single IPT file."""
    extractor = IPTExtractor()
    return extractor.extract_file(ipt_path, out_dir)
