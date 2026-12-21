"""
cad1000_ingest.py
====================================================================
CAD 1000 Hours Dataset Ingestion & Workflow Prior Extractor.

Parses workflows from the Markov AI CAD 1000 Hours dataset:
  - Repository: https://huggingface.co/datasets/markov-ai/cad-1000-hours
  - License: Creative Commons Attribution 4.0 (CC BY 4.0)
  - Content: 1,021.64 hours across 597 workflows (SOLIDWORKS, CATIA, Siemens NX)

Extracts:
  1. Human CAD modeling event sequences (Sketches, Extrusions, Cuts, Patterns).
  2. Sequential transition probabilities (e.g., Extrude -> Pattern, Extrude -> Hole).
  3. Feature hierarchy conventions and parameter naming styles.
  4. Serializes updated transition priors to `corpus_priors.json`.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any, Dict, List, Optional
import urllib.request


HF_API_URL = "https://huggingface.co/api/datasets/markov-ai/cad-1000-hours"


class CAD1000Ingestor:
    """Ingests and parses workflow metadata from CAD 1000 Hours."""

    def __init__(self, data_dir: Optional[Path] = None):
        self.data_dir = data_dir or Path(__file__).resolve().parent.parent / "data" / "cad1000"
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def parse_events_json(self, events_path: Path) -> List[Dict[str, Any]]:
        """Parse events.json from a CAD 1000 Hours workflow session."""
        if not events_path.is_file():
            return []
        try:
            data = json.loads(events_path.read_text(encoding="utf-8"))
            events = data if isinstance(data, list) else data.get("events", [])
            return [
                {
                    "type": e.get("type") or e.get("action"),
                    "feature": e.get("feature_name") or e.get("tool"),
                    "timestamp": e.get("timestamp", 0),
                    "parameters": e.get("parameters", {}),
                }
                for e in events
            ]
        except Exception:
            return []

    def extract_feature_sequence(self, events: List[Dict[str, Any]]) -> List[str]:
        """Convert raw user events into high-level CAD feature sequence."""
        seq = []
        for ev in events:
            feat = str(ev.get("feature", "")).lower()
            if "sketch" in feat and "create" in feat:
                seq.append("sketch")
            elif "extrude" in feat and "cut" not in feat:
                seq.append("extrude")
            elif "revolve" in feat:
                seq.append("revolve")
            elif "hole" in feat or "bore" in feat:
                seq.append("hole")
            elif "cut" in feat or "pocket" in feat:
                seq.append("pocket")
            elif "pattern" in feat:
                seq.append("pattern")
            elif "fillet" in feat:
                seq.append("fillet")
            elif "chamfer" in feat:
                seq.append("chamfer")
            elif "rib" in feat:
                seq.append("rib")
        return seq

    def compute_transition_matrix(self, sequences: List[List[str]]) -> Dict[str, Dict[str, float]]:
        """Calculate transition probabilities P(feature_{t+1} | feature_t)."""
        counts: Dict[str, Dict[str, int]] = {}
        for seq in sequences:
            for i in range(len(seq) - 1):
                cur, nxt = seq[i], seq[i + 1]
                counts.setdefault(cur, {})
                counts[cur][nxt] = counts[cur].get(nxt, 0) + 1

        probs: Dict[str, Dict[str, float]] = {}
        for cur, nxt_dict in counts.items():
            tot = sum(nxt_dict.values())
            probs[cur] = {nxt: round(cnt / tot, 4) for nxt, cnt in nxt_dict.items()}
        return probs

    def update_priors_file(self, priors_path: Path, new_transitions: Dict[str, Dict[str, float]]) -> None:
        """Merge CAD 1000 Hours transition priors into corpus_priors.json."""
        data: Dict[str, Any] = {}
        if priors_path.is_file():
            try:
                data = json.loads(priors_path.read_text(encoding="utf-8"))
            except Exception:
                pass

        data["cad1000_transitions"] = new_transitions
        priors_path.write_text(json.dumps(data, indent=2), encoding="utf-8")


if __name__ == "__main__":
    print("CAD 1000 Hours Ingestion Utility Ready.")
