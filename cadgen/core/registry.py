"""
registry.py
====================================================================
Pluggable feature recognisers.

Every recogniser is an independent unit that looks at a prepared mesh
plus whatever earlier recognisers found, and returns zero or more
feature groups. Adding a new one is a new file and a decorator - no
edits to the pipeline, per the extensibility requirement.

    @register(name="boss", order=40, requires=("shell",))
    class BossRecognizer(Recognizer):
        def recognise(self, ctx): ...

`order` fixes the run sequence, which matters because later
recognisers read earlier results out of the context (a boss is only
meaningful once the wall is known). `requires` is advisory: a missing
prerequisite downgrades confidence rather than failing, because a
partial tree is still useful to an engineer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


# --------------------------------------------------------------------
# context
# --------------------------------------------------------------------

@dataclass
class Context:
    """Everything a recogniser may look at, and where it leaves results."""
    mesh: Any
    part_id: str = ""
    axis: int = 2
    groups: list = field(default_factory=list)      # ir.Group, in order
    facts: dict = field(default_factory=dict)       # shared measurements
    notes: list = field(default_factory=list)       # human-readable trail

    # ---- convenience ----

    def fact(self, key, default=None):
        return self.facts.get(key, default)

    def has(self, key) -> bool:
        return self.facts.get(key) is not None

    def add(self, group):
        if group is not None and group.features:
            self.groups.append(group)
        return group

    def note(self, text: str):
        self.notes.append(text)


class Recognizer:
    """Base class. Subclasses implement recognise()."""

    name = "unnamed"
    order = 100
    requires: tuple = ()

    def recognise(self, ctx: Context) -> None:      # pragma: no cover
        raise NotImplementedError

    # shared helpers -------------------------------------------------

    @staticmethod
    def confidence_from_residual(resid, good=0.5, poor=2.5) -> float:
        """Map a fit residual in mm onto a confidence.

        Deliberately blunt: a residual under `good` is trustworthy, over
        `poor` is a guess, linear in between. Precision here would be
        false - the mesh is a tessellation, not the truth.
        """
        if resid <= good:
            return 0.92
        if resid >= poor:
            return 0.40
        span = poor - good
        return 0.92 - 0.52 * (resid - good) / span


# --------------------------------------------------------------------
# registry
# --------------------------------------------------------------------

_REGISTRY: dict[str, type] = {}


def register(name: str, order: int = 100, requires: tuple = ()) -> Callable:
    def deco(cls):
        cls.name = name
        cls.order = order
        cls.requires = requires
        _REGISTRY[name] = cls
        return cls
    return deco


def all_recognizers() -> list:
    return sorted((c() for c in _REGISTRY.values()), key=lambda r: r.order)


def enabled_recognizers(only=None, skip=()) -> list:
    out = []
    for r in all_recognizers():
        if only and r.name not in only:
            continue
        if r.name in skip:
            continue
        out.append(r)
    return out


def run(ctx: Context, only=None, skip=()) -> Context:
    """Run recognisers in order, isolating failures.

    One recogniser blowing up must not lose the features the others
    already found - a partial tree is still worth showing.
    """
    for rec in enabled_recognizers(only=only, skip=skip):
        missing = [k for k in rec.requires if not ctx.has(k)]
        try:
            rec.recognise(ctx)
            if missing:
                ctx.note(f"{rec.name}: ran without {', '.join(missing)}")
        except Exception as exc:
            ctx.note(f"{rec.name}: FAILED {type(exc).__name__}: {exc}")
    return ctx


# --------------------------------------------------------------------
# shared geometry helpers used by several recognisers
# --------------------------------------------------------------------

def wall_thickness_samples(mesh, samples=4000, seed=0):
    """Local wall thickness by ray casting inward from the surface.

    Fire a ray from just under each sample point, along the inward
    normal, and take the first hit. For a moulded part the histogram of
    those distances has a sharp mode at the nominal wall.
    """
    rng = np.random.default_rng(seed)
    try:
        pts, face_idx = mesh.sample(samples, return_index=True)
    except Exception:
        return np.array([])

    normals = mesh.face_normals[face_idx]
    eps = max(float(mesh.scale) * 1e-4, 1e-4)
    origins = pts - normals * eps
    dirs = -normals

    try:
        locs, ray_idx, _tri = mesh.ray.intersects_location(
            origins, dirs, multiple_hits=False)
    except Exception:
        return np.array([])

    if len(ray_idx) == 0:
        return np.array([])
    d = np.linalg.norm(locs - origins[ray_idx], axis=1)
    return d[np.isfinite(d) & (d > 1e-6)]


def dominant_mode(values, bins=80, lo_pct=1, hi_pct=97):
    """Sharpest peak of a distribution, plus how sharp it is.

    Returns (mode, share) where share is the fraction of samples inside
    +-10% of the mode - a moulded wall reads high, a solid block low.
    """
    v = np.asarray(values, dtype=float)
    v = v[np.isfinite(v)]
    if v.size < 20:
        return None, 0.0
    lo, hi = np.percentile(v, [lo_pct, hi_pct])
    v = v[(v >= lo) & (v <= hi)]
    if v.size < 20:
        return None, 0.0
    counts, edges = np.histogram(v, bins=bins)
    k = int(counts.argmax())
    mode = float((edges[k] + edges[k + 1]) / 2)
    share = float(np.count_nonzero(np.abs(v - mode) <= 0.10 * mode) / v.size)
    return mode, share
