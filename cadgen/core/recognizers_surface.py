"""
recognizers_surface.py
====================================================================
Recognisers that read fitted surface patches rather than sections.

Sections find things that cut cleanly through a slice. Surfaces find
things that are attached to a wall - which is most of what makes a
moulded part: bosses fused to a side wall, fillets blending two faces,
draft on every vertical surface. An earlier section-island boss
detector found nothing on real housings for exactly that reason: a
boss on a shelled part is a bulge on the main region, never an island.

The segmentation runs once and is shared, so these three cost almost
nothing beyond the first.
"""

from __future__ import annotations

import math

import numpy as np

from .ir import Boss, Fillet, Draft, Group
from .registry import Recognizer, Context, register
from . import segment as seg


def _patches(ctx: Context):
    """Segment once per part and cache it on the context."""
    pats = ctx.fact("patches")
    if pats is None:
        pats = seg.analyse(ctx.mesh)
        ctx.facts["patches"] = pats
        ctx.facts["patch_count"] = len(pats)
    return pats


@register(name="surfaces", order=20)
class SurfaceSegmentation(Recognizer):
    """Run segmentation up front so later recognisers share one pass."""

    def recognise(self, ctx: Context) -> None:
        pats = _patches(ctx)
        cyl = seg.cylinders(pats)
        pln = seg.planes(pats)
        ctx.facts["cylinder_count"] = len(cyl)
        ctx.facts["plane_count"] = len(pln)
        ctx.note(f"surfaces: {len(pats)} patches, "
                 f"{len(pln)} planar, {len(cyl)} cylindrical")


# --------------------------------------------------------------------
# bosses
# --------------------------------------------------------------------

@register(name="boss_surface", order=42)
class SurfaceBossRecognizer(Recognizer):
    """Convex cylinders standing along the pull direction.

    A boss is an outward-facing cylinder whose axis lines up with the
    mould pull, short relative to the part and small in radius. Bores
    are excluded by requiring convexity: the material is outside the
    surface, not inside it.
    """

    MAX_R_FRACTION = 0.18        # of the smaller plan dimension
    MIN_R = 0.8                  # mm

    def recognise(self, ctx: Context) -> None:
        mesh = ctx.mesh
        pats = _patches(ctx)
        cyl = seg.cylinders(pats, max_residual=0.30)
        if not cyl:
            return

        ext = mesh.extents
        max_r = self.MAX_R_FRACTION * float(min(ext[0], ext[1]))
        zlo, zhi = float(mesh.bounds[0][2]), float(mesh.bounds[1][2])

        feats, confs = [], []
        for c in cyl:
            if not c.get("convex"):
                continue
            if abs(float(c["axis"][2])) < 0.94:      # must follow the pull
                continue
            r = float(c["radius"])
            if not (self.MIN_R <= r <= max_r):
                continue
            length = float(c["length"])
            if length < 0.6 or length > 0.9 * (zhi - zlo):
                continue

            # A boss stands proud. Without an aspect check the rounded
            # ends of slots qualify - model_2082 produced five "bosses"
            # 16-32 mm across and 0.5 mm tall, which are edge blends
            # seen end-on, not stand-offs.
            if length < max(1.0, 0.5 * r):
                continue

            centre = c["centre"]
            faces = c.get("face_index")
            if faces is None or len(faces) == 0:
                continue
            pts = mesh.triangles_center[faces]
            z0, z1 = float(pts[:, 2].min()), float(pts[:, 2].max())

            feats.append(Boss(cx=round(float(centre[0]), 3),
                              cy=round(float(centre[1]), 3),
                              diameter=round(2 * r, 3),
                              height=round(z1 - z0, 3),
                              z_base=round(z0, 3)))
            confs.append(self.confidence_from_residual(c["residual"],
                                                       good=0.08, poor=0.35))

        if not feats:
            return
        self._pair_bores(feats, cyl)
        ctx.facts["boss_count"] = len(feats)
        ctx.add(Group(
            name="Bosses", op="join", features=feats,
            confidence=round(float(np.mean(confs)), 3),
            note=f"{len(feats)} bosses, dia "
                 f"{min(f.diameter for f in feats):.1f}-"
                 f"{max(f.diameter for f in feats):.1f} mm"))

    @staticmethod
    def _pair_bores(feats, cyl, tol=0.8):
        """Attach a concentric concave cylinder as the pilot hole."""
        bores = [c for c in cyl if not c.get("convex")]
        for f in feats:
            best = None
            for b in bores:
                if abs(float(b["axis"][2])) < 0.94:
                    continue
                if math.hypot(float(b["centre"][0]) - f.cx,
                              float(b["centre"][1]) - f.cy) > tol:
                    continue
                r = float(b["radius"])
                if r >= f.diameter / 2:
                    continue
                if best is None or r > best:
                    best = r
            if best:
                f.inner_diameter = round(2 * best, 3)


# --------------------------------------------------------------------
# fillets
# --------------------------------------------------------------------

@register(name="fillet", order=60)
class FilletRecognizer(Recognizer):
    """Narrow cylindrical strips blending two surfaces.

    A fillet is a cylinder whose radius is small and whose patch is a
    thin band - the swept width is a fraction of its length. Concave
    ones are internal blends, convex ones are rounded outer edges.
    """

    def recognise(self, ctx: Context) -> None:
        mesh = ctx.mesh
        pats = _patches(ctx)
        cyl = seg.cylinders(pats, max_residual=0.30)

        scale = float(min(mesh.extents))
        max_r = max(0.25 * scale, 1.0)

        feats, confs = [], []
        for c in cyl:
            r = float(c["radius"])
            length = float(c["length"])
            if r <= 0.05 or r > max_r:
                continue
            if length < 1.5 * r:                 # too stubby to be a blend
                continue
            # a blend band is narrow: its area is much less than a full
            # cylinder of the same radius and length would be
            full = 2 * math.pi * r * max(length, 1e-6)
            if full <= 0 or c["area"] / full > 0.55:
                continue
            feats.append(Fillet(radius=round(r, 3),
                                length=round(length, 3),
                                convex=bool(c.get("convex", True))))
            confs.append(self.confidence_from_residual(c["residual"],
                                                       good=0.08, poor=0.35))

        # Corner and edge-round blends are TORI, not cylinders - their
        # minor radius is the fillet radius. Add those in as fillets too,
        # otherwise every plate rounded on its corners emits without any
        # fillet feature (the corner patches get rejected as bad cyls).
        tori = [p for p in pats
                if p.get("type") == "torus"
                and p.get("residual", 9e9) <= 0.35
                and p.get("area", 0) >= 0.5]
        for t in tori:
            r = float(t["minor_r"])
            if r <= 0.05 or r > max_r:
                continue
            feats.append(Fillet(radius=round(r, 3),
                                length=round(t.get("length", 0), 3),
                                convex=True))
            confs.append(self.confidence_from_residual(t["residual"],
                                                       good=0.10, poor=0.35))

        if not feats:
            return
        feats.sort(key=lambda f: -f.length)
        radii = sorted({round(f.radius, 2) for f in feats})
        ctx.facts["fillet_count"] = len(feats)
        ctx.facts["fillet_radii"] = radii[:12]
        ctx.add(Group(
            name="Fillets", op="dress", features=feats[:40],
            confidence=round(float(np.mean(confs)), 3),
            note=f"{len(feats)} blends, R {radii[0]:.2f}-{radii[-1]:.2f} mm"))


# --------------------------------------------------------------------
# draft
# --------------------------------------------------------------------

@register(name="draft", order=65)
class DraftRecognizer(Recognizer):
    """Mould draft on near-vertical planar faces.

    For a pull along +Z a perfectly vertical wall has a normal with no
    Z component; draft tips it by the draft angle, so the angle is
    asin(|n.z|). Only faces in the plausible 0.25-12 degree band count -
    outside that a face is either untooled or simply a slope, and
    calling that draft would be an invention.
    """

    LO_DEG, HI_DEG = 0.25, 12.0

    def recognise(self, ctx: Context) -> None:
        mesh = ctx.mesh
        pats = _patches(ctx)
        pln = seg.planes(pats, max_residual=0.20)
        if not pln:
            return

        vertical_area = drafted_area = 0.0
        angles, weights = [], []
        for p in pln:
            n = p["normal"]
            nz = abs(float(n[2]))
            if nz > 0.35:                      # a floor or a roof, not a wall
                continue
            a = p["area"]
            vertical_area += a
            deg = math.degrees(math.asin(min(nz, 1.0)))
            if self.LO_DEG <= deg <= self.HI_DEG:
                drafted_area += a
                angles.append(deg)
                weights.append(a)

        if not angles or vertical_area <= 0:
            return

        angles = np.asarray(angles)
        weights = np.asarray(weights)
        nominal = float(np.average(angles, weights=weights))
        share = drafted_area / vertical_area
        spread = float(np.sqrt(np.average((angles - nominal) ** 2,
                                          weights=weights)))

        ctx.facts["draft_angle"] = round(nominal, 3)
        ctx.facts["draft_share"] = round(float(share), 3)
        ctx.note(f"draft {nominal:.2f} deg on {int(share*100)}% "
                 f"of vertical area (spread {spread:.2f})")

        # A draft is a deliberate taper put on most of the walls so the
        # part can leave a mould. A fraction of a degree spread over
        # almost none of them is tessellation noise, and reporting it put
        # a Draft in the browser that no live builder can make and that
        # the reader has to dismiss - model_2335 was carrying
        # "0.26 deg on 0% of walls". Measure it either way (the facts are
        # recorded above), but only CLAIM a draft when there is one.
        if share < 0.10 or nominal < 0.5:
            return

        # a single consistent angle over most walls is a real draft;
        # scattered angles are just sloped faces
        conf = min(0.9, 0.3 + 0.6 * share) * (1.0 if spread < 1.5 else 0.6)
        ctx.add(Group(
            name="Draft", op="dress",
            features=[Draft(angle=round(nominal, 3),
                            face_area=round(float(drafted_area), 2))],
            confidence=round(float(conf), 3),
            note=f"{nominal:.2f} deg on {int(share*100)}% of walls"))
