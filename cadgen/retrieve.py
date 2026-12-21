"""
retrieve.py
====================================================================
Find the solved parts most like a new one.

The corpus is the asset here: ~1500 STLs whose feature trees were
recognised deterministically and SCORED. Retrieval turns that into
leverage on a new part - nearest neighbours supply worked examples of
what a similar shape decomposes into.

The signature is deliberately scale-aware but not scale-blind: two
housings of the same proportions but different size are similar, yet
absolute size still matters for choosing wall thickness and feature
counts, so both ratios and a log-size term are included.

Only parts that actually PASSED are used as exemplars. Retrieving a
failed reconstruction would teach the wrong lesson.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------
# signature
# --------------------------------------------------------------------

FEATURE_KINDS = ["plate", "prism", "pocket", "straight_slot", "arc_slot",
                 "hole", "tilted_tube", "shell", "boss", "rib", "fillet",
                 "draft"]


def signature(tree_dict: dict) -> np.ndarray:
    """A fixed-length vector describing a part's shape and content."""
    m = tree_dict.get("measurements", {}) or {}
    bbox = m.get("bbox_mm") or [1.0, 1.0, 1.0]
    bbox = [max(float(v), 1e-6) for v in bbox]
    a, b, c = sorted(bbox, reverse=True)

    eng = m.get("engineering", {}) or {}
    counts: dict[str, int] = {}
    for g in tree_dict.get("groups", []):
        for f in g.get("features", []):
            counts[f.get("kind", "?")] = counts.get(f.get("kind", "?"), 0) + 1
    total = sum(counts.values()) or 1

    vec = [
        b / a, c / a,                       # proportions
        math.log10(a),                      # scale
        float(m.get("area_mm2", 0.0)) / (a * b) if a * b else 0.0,
        float(eng.get("solidity", 0.0) or 0.0),
        float(eng.get("wall_ratio", 0.0) or 0.0),
        float(eng.get("draft_angle", 0.0) or 0.0) / 10.0,
        math.log10(total + 1),
        1.0 if m.get("strategy") == "plate" else 0.0,
        {"X": 0.0, "Y": 0.5, "Z": 1.0}.get(m.get("base_axis", "Z"), 1.0),
    ]
    vec += [counts.get(k, 0) / total for k in FEATURE_KINDS]
    return np.asarray(vec, dtype=float)


#: weights - proportions and content matter more than raw scale
_W = np.array([2.0, 2.0, 0.6, 1.0, 1.5, 1.5, 0.8, 1.0, 1.2, 0.8]
              + [1.4] * len(FEATURE_KINDS))


# --------------------------------------------------------------------
# index
# --------------------------------------------------------------------

class Index:
    def __init__(self):
        self.ids: list[str] = []
        self.vecs: list[np.ndarray] = []
        self.meta: list[dict] = []

    def __len__(self):
        return len(self.ids)

    def add(self, part_id, vec, meta):
        self.ids.append(part_id)
        self.vecs.append(vec)
        self.meta.append(meta)

    def finalise(self):
        if not self.vecs:
            self.M = np.zeros((0, len(_W)))
            return self
        self.M = np.vstack(self.vecs)
        # standardise so no single term dominates by unit choice
        self.mu = self.M.mean(axis=0)
        self.sd = self.M.std(axis=0)
        self.sd[self.sd < 1e-9] = 1.0
        self.Z = (self.M - self.mu) / self.sd
        return self

    def query(self, vec, k=5, min_iou=0.0):
        if not len(self.ids):
            return []
        z = (vec - self.mu) / self.sd
        d = np.sqrt((((self.Z - z) * _W) ** 2).sum(axis=1))
        order = np.argsort(d)
        out = []
        for i in order:
            meta = self.meta[i]
            if meta.get("iou", 0) < min_iou:
                continue
            out.append({"part_id": self.ids[i], "distance": round(float(d[i]), 4),
                        **meta})
            if len(out) >= k:
                break
        return out


#: project root, resolved from this file rather than the process cwd -
#: the server is launched from the parent directory, so a relative
#: "cadgen_corpus" silently found nothing and the index came back empty
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_CORPUS = PROJECT_ROOT / "cadgen_corpus"


def resolve_corpus(corpus_dir=None) -> Path:
    if corpus_dir is None:
        return DEFAULT_CORPUS
    p = Path(corpus_dir)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


def build(corpus_dir=None, min_iou=0.95, verbose=False) -> Index:
    """Index every PASSING reconstruction in a corpus folder."""
    root = resolve_corpus(corpus_dir)
    idx = Index()
    skipped = 0
    for tf in sorted(root.glob("*.tree.json")):
        part = tf.name[:-len(".tree.json")]
        vf = root / f"{part}.validation.json"
        try:
            tree = json.loads(tf.read_text(encoding="utf-8"))
            val = json.loads(vf.read_text(encoding="utf-8")) if vf.is_file() else {}
        except Exception:
            skipped += 1
            continue
        metrics = val.get("metrics", {}) or {}
        iou = metrics.get("iou")
        if iou is None or iou < min_iou:
            skipped += 1
            continue
        m = tree.get("measurements", {}) or {}
        idx.add(part, signature(tree), {
            "iou": round(float(iou), 4),
            "verdict": val.get("verdict"),
            "strategy": m.get("strategy"),
            "base_axis": m.get("base_axis"),
            "groups": [(g["name"], g["op"], len(g["features"]))
                       for g in tree.get("groups", [])],
            "bbox_mm": m.get("bbox_mm"),
            "engineering": m.get("engineering", {}),
        })
    if verbose:
        print(f"  indexed {len(idx)} exemplars (skipped {skipped})")
    return idx.finalise()


# --------------------------------------------------------------------
# recipes
# --------------------------------------------------------------------

def recipe(neighbours: list[dict]) -> dict:
    """What the neighbours agree the answer should look like.

    Consensus over exemplars, not a single nearest match: one nearest
    neighbour can be an outlier, and a decomposition that several
    similar parts share is far likelier to be the right shape of
    answer.
    """
    if not neighbours:
        return {}
    strat: dict[str, float] = {}
    axes: dict[str, float] = {}
    group_names: dict[str, int] = {}
    walls, drafts = [], []

    for n in neighbours:
        w = 1.0 / (1.0 + n["distance"])
        strat[n.get("strategy") or "?"] = strat.get(n.get("strategy") or "?", 0) + w
        axes[n.get("base_axis") or "Z"] = axes.get(n.get("base_axis") or "Z", 0) + w
        for gname, _op, _k in n.get("groups", []):
            group_names[gname] = group_names.get(gname, 0) + 1
        eng = n.get("engineering", {}) or {}
        if eng.get("wall_thickness"):
            walls.append(float(eng["wall_thickness"]))
        if eng.get("draft_angle"):
            drafts.append(float(eng["draft_angle"]))

    return {
        "strategy": max(strat, key=strat.get) if strat else None,
        "base_axis": max(axes, key=axes.get) if axes else None,
        "common_groups": sorted(group_names, key=group_names.get, reverse=True)[:8],
        "wall_thickness_hint": round(float(np.median(walls)), 3) if walls else None,
        "draft_angle_hint": round(float(np.median(drafts)), 3) if drafts else None,
        "support": len(neighbours),
    }
