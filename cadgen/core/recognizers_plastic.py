"""
recognizers_plastic.py
====================================================================
Recognisers for injection-moulded plastic features.

Registered through core.registry, so adding another one means adding a
class here (or in any imported module) - the pipeline does not change.
"""

from __future__ import annotations

import math

import numpy as np

from .ir import Shell, Boss, Rib, Group
from .registry import (Recognizer, Context, register,
                       wall_thickness_samples, dominant_mode)


# --------------------------------------------------------------------
# wall thickness / shell
# --------------------------------------------------------------------

@register(name="wall", order=10)
class WallThicknessRecognizer(Recognizer):
    """Measure the nominal wall, and decide whether the part is shelled.

    A sharp thickness mode is NOT on its own evidence of a shell: a
    solid 10 mm slab reports a 9.99 mm 'wall' with a very high mode
    share, because every inward ray simply crosses to the far face.
    What separates a moulded shell is that the wall is small compared
    with the part AND the part encloses far less material than its
    bounding box.
    """

    def recognise(self, ctx: Context) -> None:
        mesh = ctx.mesh
        d = wall_thickness_samples(mesh, samples=4000)
        if d.size == 0:
            ctx.note("wall: no inward ray hits")
            return

        mode, share = dominant_mode(d)
        if mode is None:
            return

        ext = np.asarray(mesh.extents, dtype=float)
        min_dim = float(ext.min()) or 1.0
        try:
            solidity = float(mesh.volume) / float(np.prod(ext))
        except Exception:
            solidity = 1.0

        ratio = mode / min_dim
        ctx.facts.update({
            "wall_thickness": round(float(mode), 3),
            "wall_share": round(float(share), 3),
            "wall_ratio": round(float(ratio), 4),
            "solidity": round(float(solidity), 4),
        })
        ctx.note(f"wall {mode:.2f} mm (share {share:.2f}, "
                 f"ratio {ratio:.2f}, solidity {solidity:.2f})")

        is_shell = ratio < 0.35 and share >= 0.25 and solidity < 0.60
        if not is_shell:
            return

        # confidence rides on how sharp the mode is and how hollow it is
        conf = min(0.92, 0.35 + 0.6 * share) * (1.0 if solidity < 0.4 else 0.8)
        ctx.facts["shell"] = round(float(mode), 3)
        ctx.add(Group(
            name="Shell", op="shell",
            features=[Shell(thickness=float(mode), open_face=self._open_face(mesh))],
            confidence=round(float(conf), 3),
            note=f"wall {mode:.2f} mm, {int(share * 100)}% of surface"))

    @staticmethod
    def _open_face(mesh) -> str:
        """Guess which face was opened, by where the mesh is least closed.

        Compares downward- against upward-facing area: an open-topped
        box has far more upward-facing inner floor visible than a
        closed one. This is a hint for the engineer, not a measurement,
        and the Shell group's confidence reflects that.
        """
        n = mesh.face_normals
        a = mesh.area_faces
        up = float(a[n[:, 2] > 0.85].sum())
        down = float(a[n[:, 2] < -0.85].sum())
        return "bottom" if down > up * 1.25 else "top"


# --------------------------------------------------------------------
# bosses
# --------------------------------------------------------------------

@register(name="boss", order=40, requires=("wall_thickness",))
class BossRecognizer(Recognizer):
    """Circular stand-offs rising from a face.

    Found by slicing above the base and keeping small circular ISLANDS
    - closed regions of material that are not part of the main body.
    A boss traced this way gives its diameter directly, and tracking
    the same island across heights gives its height.
    """

    MAX_DIA_FRACTION = 0.22      # of the smaller plan dimension
    MIN_DIA = 2.0                # mm

    def recognise(self, ctx: Context) -> None:
        from .recognize import _section

        mesh = ctx.mesh
        lo, hi = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
        ext = mesh.extents
        max_dia = self.MAX_DIA_FRACTION * float(min(ext[0], ext[1]))
        if max_dia <= self.MIN_DIA:
            return

        levels = np.linspace(lo, hi, 26)[1:-1]
        found: list[dict] = []

        for z in levels:
            pl = _section(mesh, float(z))
            if pl is None or not pl.polygons_full:
                continue
            polys = sorted(pl.polygons_full, key=lambda p: -p.area)
            # the biggest region is the body; bosses are the small ones
            for poly in polys[1:]:
                circ = self._circularity(poly)
                if circ < 0.80:
                    continue
                cx, cy = poly.centroid.x, poly.centroid.y
                dia = 2.0 * math.sqrt(poly.area / math.pi)
                if not (self.MIN_DIA <= dia <= max_dia):
                    continue
                self._merge(found, float(cx), float(cy), float(dia), float(z),
                            circ)

        feats = []
        for b in found:
            span = b["z_hi"] - b["z_lo"]
            if span < 0.8:                      # a single slice is noise
                continue
            feats.append(Boss(cx=round(b["cx"], 3), cy=round(b["cy"], 3),
                              diameter=round(b["dia"], 3),
                              height=round(span, 3),
                              z_base=round(b["z_lo"], 3),
                              inner_diameter=round(b["inner"], 3)))

        if not feats:
            return

        mean_circ = float(np.mean([b["circ"] for b in found]))
        ctx.facts["boss_count"] = len(feats)
        ctx.add(Group(
            name="Bosses", op="join", features=feats,
            confidence=round(min(0.9, 0.45 + 0.5 * mean_circ), 3),
            note=f"{len(feats)} bosses, "
                 f"dia {min(f.diameter for f in feats):.1f}"
                 f"-{max(f.diameter for f in feats):.1f} mm"))

    @staticmethod
    def _circularity(poly) -> float:
        """4*pi*A / P^2 -> 1.0 for a perfect circle."""
        p = poly.length
        if p <= 0:
            return 0.0
        return float(4 * math.pi * poly.area / (p * p))

    def _merge(self, found, cx, cy, dia, z, circ, tol=1.5):
        for b in found:
            if math.hypot(b["cx"] - cx, b["cy"] - cy) <= tol:
                b["z_hi"] = max(b["z_hi"], z)
                b["z_lo"] = min(b["z_lo"], z)
                b["dia"] = max(b["dia"], dia)
                b["circ"] = max(b["circ"], circ)
                return
        found.append({"cx": cx, "cy": cy, "dia": dia, "inner": 0.0,
                      "z_lo": z, "z_hi": z, "circ": circ})


# --------------------------------------------------------------------
# ribs
# --------------------------------------------------------------------

@register(name="rib", order=45, requires=("wall_thickness",))
class RibRecognizer(Recognizer):
    """Thin straight stiffening walls.

    Same island trick as bosses, but keeping the SLENDER ones instead of
    the round ones. Rib thickness is checked against the nominal wall:
    a moulded rib is a fraction of the wall it stands on, and anything
    much thicker is structure, not a rib.
    """

    def recognise(self, ctx: Context) -> None:
        from .recognize import _section

        mesh = ctx.mesh
        wall = ctx.fact("wall_thickness") or 0.0
        if wall <= 0:
            return

        lo, hi = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])
        levels = np.linspace(lo, hi, 22)[1:-1]
        found: list[dict] = []

        for z in levels:
            pl = _section(mesh, float(z))
            if pl is None or not pl.polygons_full:
                continue
            polys = sorted(pl.polygons_full, key=lambda p: -p.area)
            for poly in polys[1:]:
                x0, y0, x1, y1 = poly.bounds
                w, h = x1 - x0, y1 - y0
                thin, long_ = min(w, h), max(w, h)
                if thin <= 1e-6 or long_ / thin < 3.0:
                    continue
                if thin > 2.2 * wall or thin < 0.25 * wall:
                    continue
                fill = poly.area / max(w * h, 1e-9)
                if fill < 0.55:                 # not a straight bar
                    continue
                self._merge(found, poly, float(z), thin, long_)

        feats = []
        for r in found:
            span = r["z_hi"] - r["z_lo"]
            if span < max(1.0, 0.5 * wall):
                continue
            feats.append(Rib(x1=round(r["x1"], 3), y1=round(r["y1"], 3),
                             x2=round(r["x2"], 3), y2=round(r["y2"], 3),
                             thickness=round(r["thick"], 3),
                             height=round(span, 3),
                             z_base=round(r["z_lo"], 3)))
        if not feats:
            return

        ctx.facts["rib_count"] = len(feats)
        ctx.add(Group(
            name="Ribs", op="join", features=feats,
            confidence=0.7,
            note=f"{len(feats)} ribs, {feats[0].thickness:.2f} mm "
                 f"vs {wall:.2f} mm wall"))

    def _merge(self, found, poly, z, thick, long_, tol=1.5):
        x0, y0, x1, y1 = poly.bounds
        w, h = x1 - x0, y1 - y0
        if w >= h:
            a = (x0, (y0 + y1) / 2); b = (x1, (y0 + y1) / 2)
        else:
            a = ((x0 + x1) / 2, y0); b = ((x0 + x1) / 2, y1)
        cx, cy = poly.centroid.x, poly.centroid.y
        for r in found:
            if math.hypot(r["cx"] - cx, r["cy"] - cy) <= tol:
                r["z_hi"] = max(r["z_hi"], z)
                r["z_lo"] = min(r["z_lo"], z)
                return
        found.append({"cx": float(cx), "cy": float(cy),
                      "x1": float(a[0]), "y1": float(a[1]),
                      "x2": float(b[0]), "y2": float(b[1]),
                      "thick": float(thick), "z_lo": z, "z_hi": z})
