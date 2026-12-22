"""
ir.py
====================================================================
The neutral feature tree.

Everything in this package speaks IR. Recognisers produce it,
the evaluator scores it, the emitters turn it into CAD macros.
Keeping VBA out of the middle of the pipeline is deliberate: every
emitter bug we hit is then fixed once, for every model, instead of
being re-learned by whatever writes the code.

Units are ALWAYS millimetres here. Converting to Inventor's
centimetres is the emitter's job and happens in exactly one place.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, asdict
from typing import Any


# --------------------------------------------------------------------
# features
# --------------------------------------------------------------------

@dataclass
class Plate:
    """The base slab.

    `outline` is the real outer boundary when one was measured, as
    [[x, y], ...] in mm. Falling back to the bounding rectangle loses
    corner notches and any non-rectangular profile, so prefer the
    outline whenever it is available.
    """
    width: float                 # X, bounding
    depth: float                 # Y, bounding
    thickness: float             # Z
    cx: float = 0.0
    cy: float = 0.0
    cz: float = 0.0              # mid-plane height
    outline: list = field(default_factory=list)
    holes: list = field(default_factory=list)
    kind: str = "plate"


@dataclass
class Prism:
    """Material between two heights, over an arbitrary outline.

    The building block for parts that are not slabs. A stack of these,
    with near-identical neighbours merged, describes a varying
    cross-section in a handful of features instead of dozens of
    meaningless bands.
    """
    outline: list                # [[x, y], ...] mm
    z_from: float
    z_to: float
    holes: list = field(default_factory=list)
    axis_index: int = 2
    kind: str = "prism"


@dataclass
class Pocket:
    """Material removed between two heights, over an arbitrary outline.

    This is what makes a ribbed or recessed plate come out right. A
    plate modelled as a uniform slab overshoots badly - on model_2082
    the solid slab was 37,567 mm3 against a true 19,785, because the
    real part's faces are recessed down to a thin web between ribs.
    """
    outline: list                # [[x, y], ...] mm
    z_from: float
    z_to: float
    holes: list = field(default_factory=list)   # [[[x, y], ...], ...]
    axis_index: int = 2
    kind: str = "pocket"


@dataclass
class StraightSlot:
    """A rounded slot. Endpoints are the END-ARC CENTRES, not the
    envelope corners - that is what the CAD APIs expect."""
    x1: float
    y1: float
    x2: float
    y2: float
    width: float
    kind: str = "straight_slot"


@dataclass
class ArcSlot:
    """An arc slot swept about the part centre.

    sweep_deg is the CENTRELINE sweep. Measured envelopes include the
    two rounded ends, so a recogniser must subtract width/radius
    (in radians) before storing it here. Getting this wrong makes
    every arc slot run several degrees long.
    """
    radius: float                # centreline radius
    start_deg: float
    sweep_deg: float             # centreline sweep
    width: float
    cx: float = 0.0              # ring centre - NOT assumed to be the origin
    cy: float = 0.0
    kind: str = "arc_slot"


@dataclass
class Hole:
    cx: float
    cy: float
    radius: float
    z_from: float | None = None
    z_to: float | None = None
    axis_index: int = 2
    kind: str = "hole"


@dataclass
class CBoreHole:
    """A stepped hole: a through-drill of `radius`, with a concentric
    counter-recess of `cbore_radius` and `cbore_depth` on the top face.

    Two diameters at one centre = counterbore in intent (the recess is
    for a screw head). Emitting it as ONE cbore feature keeps the two
    diameters editable together, rather than as unrelated cuts.
    """
    cx: float
    cy: float
    radius: float               # through-hole radius
    cbore_radius: float         # larger recess radius
    cbore_depth: float          # depth of the recess from the top face
    kind: str = "cbore_hole"


@dataclass
class Shell:
    """Uniform wall left after hollowing a solid.

    `open_face` names the face the material was removed through, in the
    canonical frame ("top" = +Z). Recovering WHICH face was opened from
    a mesh is unreliable, so it carries its own confidence separate
    from the thickness, which measures well.
    """
    thickness: float
    open_face: str = "top"
    kind: str = "shell"


@dataclass
class SurfaceExtrude:
    """An OPEN curve swept into a surface - Inventor's ExtrusionSrf.

    A thin part is not a stack of solids; the designer drew the sheet's
    mid-curve, made a surface from it and thickened it. `outline` is an
    open polyline (first and last point differ), which is what makes
    Inventor build a surface rather than a solid.
    """
    outline: list
    z_from: float
    z_to: float
    kind: str = "surface_extrude"


@dataclass
class Thicken:
    """Give a surface a wall, turning it into a solid - Inventor's
    Thicken. Pairs with SurfaceExtrude (or a lofted surface)."""
    thickness: float
    kind: str = "thicken"


@dataclass
class SheetLoft:
    """One strand of a thin part's mid-surface, thickened into a solid.

    `curves` holds one OPEN polyline per station in `stations`, ordered
    along `axis_index`. Inventor builds this as a loft through those
    sketches with a surface output, followed by a Thicken - the same
    pair, ExtrusionSrf/LoftSrf + Thicken, that the ground-truth .ipt
    files use for parts like this. When there is only one distinct
    curve the loft degenerates to a single ExtrusionSrf.
    """
    stations: list
    curves: list
    thickness: float
    z_from: float = 0.0
    z_to: float = 0.0
    axis_index: int = 2
    kind: str = "sheet_loft"


@dataclass
class TaperedPrism:
    """A profile extruded with DRAFT - Inventor's tapered extrusion.

    `taper_deg` is positive when the section shrinks along +axis. The
    profile at height z is the outline offset inward by
    (z - z_from) * tan(taper), which is a polygon OFFSET rather than a
    scale: a draft moves every face by the same distance, and scaling
    would move distant faces further than near ones.

    Needed because a drafted wall is one feature to the designer and a
    staircase to a constant-section recogniser. model_2335's wall runs
    1408 -> 1100 mm2 over 40 mm - its ground truth's `FaceDraft1` - and
    no stack of prisms expresses that without inventing steps.
    """
    outline: list
    z_from: float
    z_to: float
    taper_deg: float
    holes: list = field(default_factory=list)
    axis_index: int = 2
    kind: str = "tapered_prism"


@dataclass
class ShelledPrism:
    """A profile extruded the full height, then hollowed to a wall.

    The reason this is ONE feature rather than a Prism plus a separate
    Shell group: `evaluate` treats a shell as advisory and never hollows
    anything, so a shell expressed separately cannot affect the score and
    the recogniser is forced to carve the cavity out with pockets
    instead. Measured on model_2335, whose ground truth is exactly this
    shape - solid extrusions of 1 405 805 mm3 shelled down to 93 128, a
    93.4% removal - carving it with pockets recovered about half.

    `open_face` names the end left open ("top" = +axis, "bottom", or
    None for a closed box).
    """
    outline: list
    z_from: float
    z_to: float
    wall: float
    open_face: str | None = None
    holes: list = field(default_factory=list)
    axis_index: int = 2
    kind: str = "shelled_prism"


@dataclass
class Boss:
    """Cylindrical stand-off, typically for a screw.

    inner_diameter of 0 means solid; anything else is a screw boss with
    a pilot hole.
    """
    cx: float
    cy: float
    diameter: float
    height: float
    z_base: float
    inner_diameter: float = 0.0
    taper_deg: float = 0.0
    axis_index: int = 2
    kind: str = "boss"


@dataclass
class Rib:
    """Thin stiffening wall standing off a face."""
    x1: float
    y1: float
    x2: float
    y2: float
    thickness: float
    height: float
    z_base: float
    kind: str = "rib"


@dataclass
class Fillet:
    """An edge blend. Radius measures well; WHICH edges it applies to
    does not survive tessellation, so the emitter cannot place it
    automatically and it is reported for the engineer to apply."""
    radius: float
    length: float = 0.0
    convex: bool = True
    kind: str = "fillet"


@dataclass
class Chamfer:
    """An edge bevel/chamfer."""
    distance: float
    convex: bool = True
    kind: str = "chamfer"


@dataclass
class Draft:
    """Mould draft, as a single nominal angle over the walls."""
    angle: float
    face_area: float = 0.0
    pull: str = "+Z"
    kind: str = "draft"


@dataclass
class TiltedTube:
    """A tube whose axis is tilted out of Z.

    azimuth_deg is the compass direction the axis leans TOWARD as Z
    rises. This sign is the single easiest thing to get backwards, so
    recognisers must set it from a direct measurement (the centroid of
    the wall material per Z slab) rather than from an eigenvector,
    which only recovers the axis as an unsigned line.
    """
    tilt_deg: float
    azimuth_deg: float
    r_inner: float
    r_outer: float
    z_bottom: float
    z_top: float
    cx: float = 0.0
    cy: float = 0.0
    kind: str = "tilted_tube"


@dataclass
class SolidLoft:
    """A smooth solid formed by lofting between two or more closed sketch profiles.

    Replaces stepped Profile_Stack staircases with authentic CAD LoftFeatures.
    Each section is a dict with 'z' (mm), 'outline' ([[x, y], ...]), and optional 'holes'.
    """
    sections: list = field(default_factory=list)
    axis_index: int = 2
    op: str = "join"
    taper_hint_deg: float = 0.0
    kind: str = "solid_loft"


@dataclass
class Revolve:
    """A profile revolved a full turn about an axis."""
    outline: list = field(default_factory=list)
    z_from: float = 0.0
    z_to: float = 0.0
    axis_index: int = 2
    axis_center: tuple = (0.0, 0.0)
    angle_deg: float = 360.0
    holes: list = field(default_factory=list)
    profile_entities: list = None
    kind: str = "revolve"


RevolveFeature = Revolve


@dataclass
class Sphere:
    """A 3D spherical solid or bead primitive."""
    cx: float = 0.0
    cy: float = 0.0
    cz: float = 0.0
    radius: float = 5.0
    kind: str = "sphere"


@dataclass
class DetailProfile:
    """A generic validated geometric profile extruded between two heights.

    Represents preserved geometric events (concentric rings, annular steps,
    rims, collars, relief profiles, and freeform recesses) that must not
    be discarded or forced into standard primitives.
    """
    outline: list = field(default_factory=list)
    z_from: float = 0.0
    z_to: float = 0.0
    geom_type: str = "freeform"     # "circle", "annulus", "slot", "freeform"
    cx: float = 0.0
    cy: float = 0.0
    radius: float = 0.0
    r_inner: float = 0.0
    r_outer: float = 0.0
    holes: list = field(default_factory=list)
    op: str = "cut"                 # "join" or "cut"
    kind: str = "detail_profile"


FEATURE_TYPES = {
    "plate": Plate,
    "prism": Prism,
    "shelled_prism": ShelledPrism,
    "tapered_prism": TaperedPrism,
    "solid_loft": SolidLoft,
    "loft": SolidLoft,
    "smooth_loft": SolidLoft,
    "Solid_Loft": SolidLoft,
    "Solid_Loft_X": SolidLoft,
    "Solid_Loft_Y": SolidLoft,
    "Solid_Loft_Z": SolidLoft,
    "pocket": Pocket,
    "straight_slot": StraightSlot,
    "arc_slot": ArcSlot,
    "hole": Hole,
    "cbore_hole": CBoreHole,
    "shell": Shell,
    "surface_extrude": SurfaceExtrude,
    "sheet_loft": SheetLoft,
    "thicken": Thicken,
    "boss": Boss,
    "rib": Rib,
    "fillet": Fillet,
    "chamfer": Chamfer,
    "draft": Draft,
    "tilted_tube": TiltedTube,
    "revolve": Revolve,
    "sphere": Sphere,
    "detail_profile": DetailProfile,
}


def normalize_feature_kind(kind: str) -> str:
    """Normalize any feature kind/name variant to its canonical internal IR string."""
    k = (kind or "").strip().lower()
    if "revolve" in k:
        return "revolve"
    if "sphere" in k:
        return "sphere"
    if "loft" in k and "sheet" not in k:
        return "solid_loft"
    if k in ("taper", "draft", "tapered_prism"):
        return "tapered_prism"
    return k


# --------------------------------------------------------------------
# grouping
# --------------------------------------------------------------------

@dataclass
class Group:
    """A named set of features that become ONE sketch + ONE operation.

    This is what turns a flat list of cuts into a readable browser
    tree: four arc slots at 90 degree spacing become a single
    "Arc_Slots_Inner" feature instead of four anonymous ones.
    """
    name: str
    op: str                      # "base" | "join" | "cut"
    features: list = field(default_factory=list)
    confidence: float = 1.0
    note: str = ""
    # When set, the group's features repeat on a grid/ring and should be
    # emitted as ONE seed feature + a pattern - the difference between
    # "Hole x10" and "Hole + Rectangular Pattern" in the browser.
    #   {"type": "rectangular", "nx", "ny", "dx", "dy"} or
    #   {"type": "circular", "count", "cx", "cy"}
    pattern: dict = None
    # When set, the group's features are a mirror pair about a plane -
    # emit ONE feature + MirrorFeature. Distinct from pattern (grids).
    #   {"plane": "YZ" | "XZ" | "XY"}
    mirror: dict = None


@dataclass
class Tree:
    part_id: str
    units: str = "mm"
    groups: list = field(default_factory=list)
    source: str = ""
    measurements: dict = field(default_factory=dict)

    # ---- serialisation ----

    def to_dict(self) -> dict:
        return {
            "part_id": self.part_id,
            "units": self.units,
            "source": self.source,
            "measurements": self.measurements,
            "groups": [
                {
                    "name": g.name,
                    "op": g.op,
                    "confidence": round(g.confidence, 4),
                    "note": g.note,
                    "pattern": g.pattern,
                    "mirror": g.mirror,
                    "features": [asdict(f) for f in g.features],
                }
                for g in self.groups
            ],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)

    @staticmethod
    def from_dict(d: dict) -> "Tree":
        t = Tree(part_id=d["part_id"], units=d.get("units", "mm"),
                 source=d.get("source", ""),
                 measurements=d.get("measurements", {}))
        for g in d.get("groups", []):
            feats = []
            for f in g.get("features", []):
                f = dict(f)
                kind = f.pop("kind", None)
                if not kind:
                    if "thickness" in f or "plate" in g.get("name", "").lower() or g.get("op") == "base":
                        kind = "plate"
                    elif "radius" in f and "cx" in f and "cy" in f and "outline" not in f:
                        kind = "hole"
                    else:
                        kind = "prism"
                cls = FEATURE_TYPES.get(kind, Prism)
                valid_fields = getattr(cls, "__dataclass_fields__", None)
                if valid_fields:
                    cls_args = {k: v for k, v in f.items() if k in valid_fields}
                    feat = cls(**cls_args)
                else:
                    feat = cls(**f)
                for k, v in f.items():
                    if not hasattr(feat, k):
                        try:
                            setattr(feat, k, v)
                        except Exception:
                            pass
                feats.append(feat)
            t.groups.append(Group(name=g["name"], op=g["op"],
                                  features=feats,
                                  confidence=g.get("confidence", 1.0),
                                  note=g.get("note", ""),
                                  pattern=g.get("pattern"),
                                  mirror=g.get("mirror")))
        return t

    # ---- convenience ----

    @property
    def features(self) -> list:
        return [f for g in self.groups for f in g.features]

    #: groups that describe intent but are not part of the scored solid
    ADVISORY_OPS = {"shell", "dress"}
    ADVISORY_KINDS = {"shell", "rib", "fillet", "draft"}

    def _is_advisory(self, g) -> bool:
        return (g.op in self.ADVISORY_OPS or
                (bool(g.features) and
                 all(f.kind in self.ADVISORY_KINDS for f in g.features)))

    @property
    def confidence(self) -> float:
        """Weakest link among the groups that actually build the solid.

        Advisory groups are excluded on purpose. A tentative shell
        reading is useful information, but letting it drag the tree
        confidence down turned a 0.951-IoU reconstruction from PASS
        into WARN - punishing the tree for knowing MORE about the part.
        Their confidence is reported separately instead.
        """
        if hasattr(self, "_confidence_override") and self._confidence_override is not None:
            return float(self._confidence_override)
        scored = [g for g in self.groups if not self._is_advisory(g)]
        if not scored:
            return min((g.confidence for g in self.groups), default=0.0)
        return min(g.confidence for g in scored)

    @confidence.setter
    def confidence(self, value: float) -> None:
        self._confidence_override = float(value)

    @property
    def advisory_confidence(self) -> float | None:
        adv = [g for g in self.groups if self._is_advisory(g)]
        return min(g.confidence for g in adv) if adv else None

    def feature_counts(self) -> dict[str, int]:
        counts: dict[str, int] = {}
        for f in self.features:
            counts[f.kind] = counts.get(f.kind, 0) + 1
        return counts

    def summary(self) -> str:
        parts = [f"{k}x{v}" for k, v in sorted(self.feature_counts().items())]
        return f"{self.part_id}: {len(self.groups)} groups, " \
               f"{', '.join(parts) or 'empty'}, conf {self.confidence:.2f}"


def axis_vector(tilt_deg: float, azimuth_deg: float) -> tuple[float, float, float]:
    """Unit axis for a tilted feature. Shared so the recogniser, the
    evaluator and the emitter cannot disagree about the convention."""
    import math
    t = math.radians(tilt_deg)
    a = math.radians(azimuth_deg)
    return (math.sin(t) * math.cos(a), math.sin(t) * math.sin(a), math.cos(t))

def groups_for_build(tree):
    """The groups an EMITTER should build, in order.

    A shell and the "recessed region" pockets usually describe the SAME
    hollow. The scorer cannot model a shell (it is advisory there), so
    the recogniser explains the cavity with pockets and that is what the
    IoU is measured on - but the emitted tree carries the shell too, and
    applying both removes the material twice.

    Measured on model_2128 against a 4721.1 mm3 part:

        base + shell + pockets   1716.5 mm3   (-64%)
        base + pockets           5655.2 mm3   (+20%)
        base + shell             4981.2 mm3   ( -5.5%)   <-- and the
                                                          ground-truth
                                                          .ipt has a Shell

    So when a confident shell is present, drop the pocket-only cut groups
    it subsumes. Holes and slots are kept: those are real machining, not
    the cavity. This makes the BUILT tree differ from the SCORED one -
    deliberately, and only in the direction the ground truth agrees with.
    """
def _group_priority(g):
    """Enforce CAD design history priority order:
    1. Main base body (BasePlate, Base_Extrude, Revolve, Loft)
    2. Major additive extrusions (Bosses, Sub_Base)
    3. Major cuts (Through_Cuts, Face_Pockets, Radial_Slots)
    4. Holes (Hole, CBoreHole) & their patterns
    5. Fillets & Chamfers (dress)
    6. Shell
    7. Strictly confirmed Threads (last)
    """
    op = getattr(g, "op", "").lower()
    name = getattr(g, "name", "").lower()
    if op in ("base", "revolve") or "base" in name or "loft" in name:
        return 1
    if op == "join":
        return 2
    if op == "cut":
        feats = getattr(g, "features", [])
        if feats and all(getattr(f, "kind", "") in ("hole", "cbore_hole") for f in feats):
            return 4
        return 3
    if op == "dress" or "fillet" in name or "chamfer" in name:
        return 5
    if op == "shell":
        return 6
    if "thread" in name:
        return 7
    return 3


def groups_for_build(tree):
    """The groups an EMITTER should build, in canonical CAD design order.

    A shell and the 'recessed region' pockets usually describe the SAME
    hollow. The scorer cannot model a shell (it is advisory there), so
    the recogniser explains the cavity with pockets and that is what the
    IoU is measured on - but the emitted tree carries the shell too, and
    applying both removes the material twice.
    """
    groups = list(getattr(tree, "groups", []))
    shell = [g for g in groups
             if getattr(g, "op", "") == "shell" and g.features
             and float(getattr(g, "confidence", 0.0)) >= 0.6]
    if not shell:
        return sorted(groups, key=_group_priority)

    strategy = (getattr(tree, "measurements", None) or {}).get("strategy")
    if strategy != "plate":
        filtered = [g for g in groups if getattr(g, "op", "") != "shell"]
        return sorted(filtered, key=_group_priority)

    out = []
    for g in groups:
        if (getattr(g, "op", "") == "cut" and g.features
                and str(getattr(g, "name", "")).startswith("Face_Pockets")
                and all(getattr(f, "kind", "") == "pocket"
                        for f in g.features)):
            continue
        out.append(g)
    return sorted(out, key=_group_priority)

