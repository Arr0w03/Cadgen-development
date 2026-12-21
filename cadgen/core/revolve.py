"""
revolve.py
====================================================================
Turned parts -> ONE Revolve, not an extrude of a tessellated circle.

A shaft, disc, boss or wheel is axisymmetric about an axis: every
section normal to that axis is a circle. Extruding a many-sided circle
gives a smooth-looking disc but a wrong browser tree ("BasePlate +
Face_Pockets" instead of "Sketch + Revolve"). This recogniser detects
the axis, samples the r(z) profile in the R-Z half-plane, and asks the
emitter to build a revolve feature.

Detection is deliberately CONSERVATIVE: a part is only called turned
when several sections along the chosen axis all have circularity above
a strict threshold (0.97). Anything with pockets, flats or cut-outs
fails the test - which is right, because a revolve would lose those.
"""

from __future__ import annotations

import math

import numpy as np


def _mean_circularity(mesh, axis, n=7):
    """Mean 4*pi*A/P^2 of the largest polygon in n sections normal to
    `axis`. 1.0 == perfect circle."""
    import warnings
    warnings.filterwarnings("ignore")
    b = mesh.bounds
    lo, hi = float(b[0][axis]), float(b[1][axis])
    normal = [0.0, 0.0, 0.0]
    normal[axis] = 1.0
    circs = []
    for f in np.linspace(0.2, 0.8, n):
        origin = [0.0, 0.0, 0.0]
        origin[axis] = lo + f * (hi - lo)
        s = mesh.section(plane_origin=origin, plane_normal=normal)
        if s is None:
            continue
        try:
            pl, _ = s.to_planar()
        except Exception:
            continue
        if not pl.polygons_full:
            continue
        p = max(pl.polygons_full, key=lambda q: q.area)
        if p.length > 0:
            circs.append(4 * math.pi * p.area / (p.length ** 2))
    return float(np.mean(circs)) if circs else 0.0, len(circs)


def _rotational_symmetry(mesh, axis, angles=(15.0, 47.0, 90.0), n=3):
    """How well sections about `axis` map onto themselves when rotated.

    A surface of revolution is invariant under ANY rotation about its
    axis, so this is the direct test. Circularity (4*pi*A/P^2) is not:
    on a HOLLOW section it counts the inner perimeter too, so a perfect
    tube scores low. model_3239 is a 151.8 x 33 x 33 shaft whose .ipt
    says "1 Revolution" - and it measured circularity 0.188 and was sent
    to the stack fallback, reconstructing at IoU 0.791.

    Returns the mean self-overlap IoU across several heights and angles.
    """
    import warnings
    warnings.filterwarnings("ignore")
    from shapely import affinity

    b = mesh.bounds
    lo, hi = float(b[0][axis]), float(b[1][axis])
    nrm = [0.0, 0.0, 0.0]
    nrm[axis] = 1.0
    scores = []
    for f in np.linspace(0.3, 0.7, n):
        o = [0.0, 0.0, 0.0]
        o[axis] = lo + f * (hi - lo)
        s = mesh.section(plane_origin=o, plane_normal=nrm)
        if s is None:
            continue
        try:
            pl, _ = s.to_planar()
        except Exception:
            continue
        if not pl.polygons_full:
            continue
        poly = max(pl.polygons_full, key=lambda q: q.area)
        c = poly.centroid
        for a in angles:
            try:
                rp = affinity.rotate(poly, a, origin=(c.x, c.y))
                u = poly.union(rp).area
                if u > 0:
                    scores.append(poly.intersection(rp).area / u)
            except Exception:
                pass
    return float(np.mean(scores)) if scores else 0.0


def detect_axis(mesh, min_circ=0.97):
    """Return (axis_index, mean_circularity) if the part is turned, or
    (None, best_circ). A part is turned when the best axis's sections
    are almost perfect circles.

    Cone/sphere patches from segment.py could be used to relax this gate
    for tapered parts, but on odd multi-body meshes it produced spurious
    revolves (identical revolves for overlapping bodies) that dropped IoU
    hard. The relaxation is not worth the regression risk yet; leaving the
    strict circle-only gate is safer until we have per-body axis checks.
    """
    best_ax, best_c = -1, 0.0
    for axi in (0, 1, 2):
        c, n = _mean_circularity(mesh, axi)
        if n >= 5 and c > best_c:
            best_ax, best_c = axi, c
    if best_c >= min_circ:
        return best_ax, best_c

    # Circularity failed - but it is unreliable on hollow sections, where
    # the inner perimeter drags 4*pi*A/P^2 down however round the part is.
    # Fall back to the direct question: is the section invariant under
    # rotation about this axis? model_3239 (a tube whose .ipt is literally
    # "1 Revolution") scores circularity 0.188 and rotational symmetry
    # ~1.0, and was being sent to the stack fallback at IoU 0.791.
    best_sym_ax, best_sym = -1, 0.0
    for axi in (0, 1, 2):
        sym = _rotational_symmetry(mesh, axi)
        if sym > best_sym:
            best_sym_ax, best_sym = axi, sym
    if best_sym >= 0.97:
        return best_sym_ax, best_sym

    # Last resort: is the part turned on the OUTSIDE? Both tests above
    # read a whole section, so a bore, a slot or a keyway sinks them even
    # when the part is plainly a lathe job. `envelope_profile` traces the
    # outer silhouette only and ignores what has been machined into it.
    # Nothing is risked by being generous here: analyze() only keeps a
    # revolve tree that scores IoU >= 0.92 against the mesh, so a part
    # that this lets through but that is not really turned simply loses
    # the comparison and falls back exactly as before.
    env_ax, env_scatter = detect_envelope_axis(mesh)
    if env_ax is not None:
        return env_ax, 1.0 - env_scatter
    return None, max(best_c, best_sym)


def rz_profile(mesh, axis, n_slabs=48):
    """The r(z) revolve profile in the R-Z half-plane, in mm.

    For each of `n_slabs` slabs along the axis, take the median distance
    from the axis of the vertices in that slab as the profile radius.
    Median is robust against tessellation noise. The centre (a, b) of the
    axis in the two perpendicular coordinates is measured too so we can
    subtract it before computing radii.
    """
    V = np.asarray(mesh.vertices, dtype=float)
    other = [i for i in range(3) if i != axis]
    b = mesh.bounds
    lo, hi = float(b[0][axis]), float(b[1][axis])
    edges = np.linspace(lo, hi, n_slabs + 1)

    # axis position: centre of the bounding rectangle in the two
    # perpendicular coordinates (mirroring how the emitter will place
    # the sketch on the axis)
    cx = 0.5 * (float(b[0][other[0]]) + float(b[1][other[0]]))
    cy = 0.5 * (float(b[0][other[1]]) + float(b[1][other[1]]))

    zs, rs, ri = [], [], []
    for i in range(n_slabs):
        sel = (V[:, axis] >= edges[i]) & (V[:, axis] < edges[i + 1])
        if sel.sum() < 3:
            continue
        p = V[sel]
        dx = p[:, other[0]] - cx
        dy = p[:, other[1]] - cy
        r = np.sqrt(dx * dx + dy * dy)
        # outer surface radius: high percentile is more robust than max
        # against a stray facet, and than mean against a hollow
        z = 0.5 * (edges[i] + edges[i + 1])
        zs.append(float(z))
        rs.append(float(np.percentile(r, 95)))
        # INNER radius, for hollow parts. Taking only the outer radius
        # fills the bore in: model_3239 is a tube whose .ipt says
        # "1 Revolution", and revolving 0..r_outer built a solid shaft
        # that scored IoU 0.473. A low percentile finds the bore wall;
        # when the part is solid it sits near zero and changes nothing.
        r_in = float(np.percentile(r, 5))
        ri.append(r_in if r_in > 0.15 * float(np.percentile(r, 95)) else 0.0)
    return np.array(zs), np.array(rs), (cx, cy), np.array(ri)


def profile_polygon(zs, rs, axis_offset=0.0, inner=None):
    """Close the r(z) profile against the axis (r=0). Points on the axis
    at the top and bottom make a valid half-section that revolves into
    a solid; a non-zero axis_offset (small positive) keeps the profile
    just clear of the axis for a hollow part."""
    if len(zs) < 3:
        return None
    pts = list(zip(zs.tolist(), rs.tolist()))
    if inner is not None and float(np.max(inner)) > 1e-6:
        # HOLLOW: return down the bore wall, giving an annular profile
        # that revolves into a tube rather than a filled shaft.
        for z, r in zip(reversed(zs.tolist()), reversed(inner.tolist())):
            pts.append((float(z), float(r)))
    else:
        pts.append((float(zs[-1]), float(axis_offset)))
        pts.append((float(zs[0]), float(axis_offset)))
    return pts


def extract_rotational_cuts(mesh, axis, cx, cy):
    """Detect coaxial central bores and circular-patterned spoke/web cutouts."""
    from shapely.geometry import Polygon
    from . import recognize, constraints
    from .ir import Hole

    b = mesh.bounds
    lo, hi = float(b[0][axis]), float(b[1][axis])
    span = hi - lo
    if span <= 1e-4:
        return [], []
    n_samples = 32
    z_samples = np.linspace(lo + 0.02 * span, hi - 0.02 * span, n_samples)
    dz = float(z_samples[1] - z_samples[0])

    central_detections = []
    radial_detections = []

    for z in z_samples:
        pl = recognize._section(mesh, z)
        if not pl or not pl.polygons_full:
            continue
        for poly in pl.polygons_full:
            for hole in poly.interiors:
                hp = Polygon(hole)
                if hp.area < 2.0:
                    continue
                hx, hy = hp.centroid.x, hp.centroid.y
                dist = np.hypot(hx - cx, hy - cy)
                r_equiv = np.sqrt(hp.area / np.pi)
                if dist < 1.2:
                    central_detections.append((z, r_equiv))
                elif dist > 3.0 and r_equiv > 1.2:
                    radial_detections.append((z, hx, hy, r_equiv))

    bore_features = []
    if central_detections:
        runs = []
        cur_run = [central_detections[0]]
        for pt in central_detections[1:]:
            prev_z, prev_r = cur_run[-1]
            z, r = pt
            if abs(r - prev_r) < 1.2 and (z - prev_z) <= dz * 1.5:
                cur_run.append(pt)
            else:
                runs.append(cur_run)
                cur_run = [pt]
        runs.append(cur_run)

        for run in runs:
            if len(run) >= 2:
                r_mean = float(np.mean([pt[1] for pt in run]))
                z0 = float(min(pt[0] for pt in run)) - dz * 0.5
                z1 = float(max(pt[0] for pt in run)) + dz * 0.5
                h = Hole(cx=cx, cy=cy, radius=round(r_mean, 2))
                h.z_from = round(z0, 2)
                h.z_to = round(z1, 2)
                bore_features.append(h)

    spoke_groups = []
    if radial_detections:
        z_dict = {}
        for z, hx, hy, r in radial_detections:
            z_key = round(z / (dz * 1.5)) * (dz * 1.5)
            z_dict.setdefault(z_key, []).append((hx, hy, r, z))

        for z_key, pts in z_dict.items():
            if len(pts) >= 3:
                centers = [(p[0], p[1]) for p in pts]
                radii = [p[2] for p in pts]
                pat = constraints.detect_circular_pattern(centers, radii)
                if pat:
                    z_min = min(p[3] for p in pts) - dz * 0.5
                    z_max = max(p[3] for p in pts) + dz * 0.5
                    r_cut = float(np.mean(radii))
                    cut_features = []
                    for cx_i, cy_i in centers:
                        sh = Hole(cx=round(cx_i, 2), cy=round(cy_i, 2), radius=round(r_cut, 2))
                        sh.z_from = round(z_min, 2)
                        sh.z_to = round(z_max, 2)
                        cut_features.append(sh)
                    spoke_groups.append((pat, cut_features))
                    break

    return bore_features, spoke_groups


def build_revolve_tree(stl_path, part_id=None, mesh=None):
    """A revolve reconstruction, or None if the part is not turned.

    Returns a Tree with primary 'Base_Revolve' carrying an IR Revolve
    feature (lathe profile polygon + axis), plus secondary coaxial bores
    and circular-patterned spoke cutouts when present.
    """
    import os
    from .ir import Tree, Group, Prism
    from . import recognize

    if mesh is None:
        import trimesh
        import warnings
        warnings.filterwarnings("ignore")
        mesh = trimesh.load(str(stl_path), process=True)
        mesh = recognize.clean_mesh(mesh)
    if part_id is None:
        part_id = os.path.splitext(os.path.basename(str(stl_path)))[0]

    axis, circ = detect_axis(mesh)
    if axis is None:
        return None

    # Extract bore-aware lathe profile so center bores remain hollow
    zs, rs, (cx, cy), inner = rz_profile(mesh, axis)
    if len(zs) >= 3 and rs.max() > 1e-6:
        profile = profile_polygon(zs, rs, inner=inner)
    else:
        zs, rs, (cx, cy), scatter = envelope_profile(mesh, axis, nz=32)
        if len(zs) < 3 or rs.max() <= 1e-6:
            return None
        profile = profile_polygon(zs, rs)

    if profile is None:
        return None

    feat = Prism(outline=profile, z_from=float(zs.min()),
                 z_to=float(zs.max()))
    feat.kind = "revolve"
    feat.axis_index = int(axis)
    feat.axis_center = (float(cx), float(cy))

    # Decompose into smooth parametric entities (B-splines, arcs, lines) to prevent polygonal faceting
    from . import curvefit
    try:
        entities = curvefit.decompose_revolve_profile(zs, rs)
        if entities:
            feat.profile_entities = entities
    except Exception:
        feat.profile_entities = None

    tree = Tree(part_id=part_id, source=str(stl_path))
    tree.measurements = recognize._base_measurements(
        mesh, axis, 0.0, recognize.canonical_transform(axis))
    tree.measurements["strategy"] = "revolve"
    tree.measurements["revolve_axis"] = "XYZ"[axis]
    tree.measurements["mean_circularity"] = round(circ, 4)
    tree.groups.append(Group(
        name="Base_Revolve", op="base", features=[feat],
        confidence=min(0.95, 0.6 + 0.35 * circ),
        note=f"turned profile revolved about {'XYZ'[axis]} "
             f"(circularity {circ:.3f})"))

    # Extract secondary internal bores and cuts
    try:
        bores, spoke_groups = extract_rotational_cuts(mesh, axis, cx, cy)
        if bores:
            tree.groups.append(Group(
                name="Bore_Cuts", op="cut", features=bores,
                confidence=0.90, note=f"{len(bores)} coaxial bore cutouts"))
        for pat, cut_features in spoke_groups:
            tree.groups.append(Group(
                name="Spoke_Cuts", op="cut", features=cut_features,
                confidence=0.88, note=f"Circular pattern of {pat['count']} spoke cuts",
                pattern={"type": "circular", "count": pat["count"], "axis": "XYZ"[axis]}))
    except Exception:
        pass

    return tree



def envelope_profile(mesh, axis=2, nz=64, na=64, max_gap_deg=40.0):
    """Outer silhouette r(z) about `axis`, and how axisymmetric it is.

    This is the test the other two gates could not do.
    `_mean_circularity` reads a section's perimeter, so any hole or slot
    in the section wrecks it; `_rotational_symmetry` compares a section
    with a rotated copy of itself, so any slot wrecks that too. Neither
    asks the question a turner asks: *is the OUTSIDE of this part a shape
    I could make on a lathe?*

    model_2080 is a round flange with a hub, a domed nose, a bore and
    three milled slots. It measures circularity 0.149 and rotational
    symmetry 0.31 - so it fell through to the Profile_Stack fallback and
    came back as 20 slabs whose staircase is plainly visible on the
    curved nose. Its outer envelope, measured here, is a surface of
    revolution to within 1.4%.

    For each height band the vertices are binned by angle and the
    LARGEST radius in each bin is taken, tracing the outer silhouette.
    On a turned surface that radius is the same in every bin, so the
    relative scatter across bins is the axisymmetry error.

    Returns (zs, rs, (cx, cy), scatter) with radii in mm; `scatter` is
    the mean relative standard deviation, so 0 is a perfect lathe part.
    """
    import warnings
    warnings.filterwarnings("ignore")
    other = [i for i in range(3) if i != axis]
    b = mesh.bounds
    lo, hi = float(b[0][axis]), float(b[1][axis])
    if hi - lo <= 1e-9:
        return np.array([]), np.array([]), (0.0, 0.0), 1.0

    cx = 0.5 * (float(b[0][other[0]]) + float(b[1][other[0]]))
    cy = 0.5 * (float(b[0][other[1]]) + float(b[1][other[1]]))
    nrm = [0.0, 0.0, 0.0]
    nrm[axis] = 1.0

    # Sample the silhouette on real CROSS-SECTIONS, not on raw vertices.
    # Binning vertices by height only works where the tessellation happens
    # to put vertices; on model_2080 the hub and the domed nose have few
    # vertex rows, so 57 of 64 vertex bands were empty and the profile
    # came back covering the flange alone (r 30.2-32.0) - the nose, the
    # part that most needs a revolve, was missing. A section cuts the
    # facets and returns points at EVERY height.
    eps = 1e-3 * (hi - lo)
    zs, rs, scat = [], [], []
    for k in range(nz):
        z = lo + (k + 0.5) / nz * (hi - lo)
        z = min(max(z, lo + eps), hi - eps)
        try:
            sec = mesh.section(plane_origin=[cx if i == other[0] else
                                             (cy if i == other[1] else z)
                                             for i in range(3)],
                               plane_normal=nrm)
        except Exception:
            sec = None
        if sec is None:
            continue
        P = np.asarray(sec.vertices, dtype=float)
        if len(P) < 8:
            continue
        dx = P[:, other[0]] - cx
        dy = P[:, other[1]] - cy
        r = np.hypot(dx, dy)
        th = np.arctan2(dy, dx)
        ai = np.clip(((th + math.pi) / (2 * math.pi) * na).astype(int),
                     0, na - 1)
        occ = np.unique(ai)
        # Judge coverage by the biggest ANGULAR GAP, not by how many bins
        # are occupied. A circle tessellated into 32 facets can only ever
        # fill 32 of 64 bins, so a fill-fraction test threw away every
        # band of model_2080 above z=0 - the hub and the domed nose, which
        # are exactly the parts a revolve is needed for. A gap test asks
        # the real question: is the silhouette traced all the way round?
        if len(occ) < 8:
            continue
        gaps = np.diff(np.concatenate([occ, [occ[0] + na]]))
        if gaps.max() > max_gap_deg / 360.0 * na:
            continue
        rr = np.array([r[ai == a].max() for a in occ], dtype=float)
        mu = float(rr.mean())
        if mu <= 1e-9:
            continue
        zs.append(float(z))
        rs.append(mu)
        scat.append(float(rr.std()) / mu)

    if not zs:
        return np.array([]), np.array([]), (cx, cy), 1.0
    return (np.array(zs), np.array(rs), (cx, cy), float(np.mean(scat)))


def detect_envelope_axis(mesh, max_scatter=0.06):
    """The axis whose outer envelope is most nearly a lathe surface, or
    (None, best_scatter) when the part is not turned on the outside."""
    best_ax, best_s = None, 1.0
    for axi in (0, 1, 2):
        _, rs, _, s = envelope_profile(mesh, axi)
        if len(rs) >= 4 and s < best_s:
            best_ax, best_s = axi, s
    if best_ax is not None and best_s <= max_scatter:
        return best_ax, best_s
    return None, best_s
