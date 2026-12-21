"""
segment.py
====================================================================
Split a mesh into smooth surface patches and fit a primitive to each.

This is the layer that turns triangles into engineering surfaces. Every
downstream recogniser that needs to know "is this face part of a
cylinder, and how big" reads from here rather than re-deriving it, so
they cannot disagree about the same geometry.

Region growing over the face-adjacency graph, cutting at sharp
dihedral angles: a smooth patch is a connected run of faces with no
crease between them. That deliberately keeps a fillet joined to itself
and separate from the flats it blends, which is exactly the split a
CAD feature tree cares about.
"""

from __future__ import annotations

import math

import numpy as np


# --------------------------------------------------------------------
# segmentation
# --------------------------------------------------------------------

def segment(mesh, crease_deg: float = 22.0, min_faces: int = 6):
    """Connected runs of faces with no crease between them.

    Returns a list of face-index arrays, largest first.
    """
    import scipy.sparse as sp
    from scipy.sparse.csgraph import connected_components

    n = len(mesh.faces)
    if n == 0:
        return []

    adj = mesh.face_adjacency
    if len(adj) == 0:
        return [np.arange(n)]

    # trimesh 4.x spells this `face_adjacency_angles`; older/other builds
    # differ, so fall back to computing it from the normals rather than
    # silently returning "no patches" on an attribute error.
    ang = getattr(mesh, "face_adjacency_angles", None)
    if ang is None:
        ang = getattr(mesh, "face_adjacency_angle", None)
    if ang is None:
        fn = mesh.face_normals
        dot = np.einsum("ij,ij->i", fn[adj[:, 0]], fn[adj[:, 1]])
        ang = np.arccos(np.clip(dot, -1.0, 1.0))
    ang = np.asarray(ang, dtype=float)

    keep = ang < math.radians(crease_deg)
    e = adj[keep]
    if len(e) == 0:
        return [np.array([i]) for i in range(n)][:0]

    g = sp.coo_matrix(
        (np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    count, labels = connected_components(g, directed=False)

    patches = []
    order = np.argsort(labels, kind="stable")
    labs = labels[order]
    edges = np.flatnonzero(np.diff(labs)) + 1
    for grp in np.split(order, edges):
        if len(grp) >= min_faces:
            patches.append(grp)
    patches.sort(key=len, reverse=True)
    return patches


# --------------------------------------------------------------------
# primitive fitting
# --------------------------------------------------------------------

def _fit_plane(pts, normals, areas):
    n = np.average(normals, axis=0, weights=areas)
    ln = np.linalg.norm(n)
    if ln < 1e-9:
        return None
    n = n / ln
    d = float(np.average(pts @ n, weights=areas))
    resid = float(np.sqrt(np.average((pts @ n - d) ** 2, weights=areas)))
    return {"type": "plane", "normal": n, "offset": d, "residual": resid}


def _axis_from_normals(normals, areas):
    """Axis of a surface of revolution: the direction most orthogonal to
    every surface normal. For a cylinder n.axis == 0 everywhere; for a
    cone it is a non-zero constant, so the same eigen-solve works."""
    M = (normals * areas[:, None]).T @ normals
    ev, evec = np.linalg.eigh(M)
    a = evec[:, 0]
    return a / (np.linalg.norm(a) or 1.0)


def _fit_cylinder(pts, normals, areas):
    a = _axis_from_normals(normals, areas)
    # centre: least squares on  |p - c|^2 perpendicular to a  == r^2
    P = pts - pts.mean(axis=0)
    perp = P - np.outer(P @ a, a)
    # solve for centre offset in the plane using the normal directions
    nperp = normals - np.outer(normals @ a, a)
    ln = np.linalg.norm(nperp, axis=1)
    ok = ln > 1e-6
    if ok.sum() < 6:
        return None
    nh = nperp[ok] / ln[ok, None]
    # each face says: centre ~= point - r * normal  (r unknown, shared)
    # stack [I, n] [c; r] = p   in the plane perpendicular to a
    A = np.zeros((ok.sum() * 2, 3))
    b = np.zeros(ok.sum() * 2)
    u = np.array([1.0, 0, 0])
    if abs(a @ u) > 0.9:
        u = np.array([0, 1.0, 0])
    e1 = np.cross(a, u); e1 /= np.linalg.norm(e1)
    e2 = np.cross(a, e1)
    p2 = np.column_stack([perp[ok] @ e1, perp[ok] @ e2])
    n2 = np.column_stack([nh @ e1, nh @ e2])
    ln2 = np.linalg.norm(n2, axis=1)
    good = ln2 > 1e-6
    if good.sum() < 6:
        return None
    n2 = n2[good] / ln2[good, None]
    p2 = p2[good]
    A = np.column_stack([np.tile(np.eye(2), (len(p2), 1)).reshape(-1, 2),
                         n2.reshape(-1, 1)])
    A = np.zeros((len(p2) * 2, 3))
    A[0::2, 0] = 1.0
    A[1::2, 1] = 1.0
    A[0::2, 2] = n2[:, 0]
    A[1::2, 2] = n2[:, 1]
    b = p2.reshape(-1)
    try:
        sol, *_ = np.linalg.lstsq(A, b, rcond=None)
    except Exception:
        return None
    c2 = sol[:2]
    r = abs(float(sol[2]))
    if r <= 1e-6:
        return None
    d = np.linalg.norm(p2 - c2, axis=1)
    resid = float(np.sqrt(np.mean((d - r) ** 2)))
    centre = pts.mean(axis=0) + c2[0] * e1 + c2[1] * e2
    t = (pts - centre) @ a
    return {"type": "cylinder", "axis": a, "centre": centre, "radius": r,
            "residual": resid, "length": float(t.max() - t.min())}


def _fit_torus(pts, normals, areas):
    """Torus fit for corner/edge blends. Returns {major_R, minor_r, axis,
    centre, residual}, or None.

    A torus satisfies (rho - R)^2 + z^2 = r^2 in axis-aligned frame, where
    rho is perpendicular distance from the torus axis. So for each
    candidate axis (world X, Y, Z - corner fillets on a plate almost
    always align with an origin axis), compute rho and axis-z per point,
    fit a circle to (rho, z) whose radius is the minor radius r, and the
    circle centre's rho coordinate is the major radius R. The best fit
    (smallest RMS distance to the torus surface) wins.
    """
    if len(pts) < 8:
        return None
    centre_all = pts.mean(axis=0)

    best = None
    for ax_i in (0, 1, 2):
        axis = np.zeros(3)
        axis[ax_i] = 1.0
        d_along = pts[:, ax_i] - centre_all[ax_i]
        # perpendicular distance from the axis (candidate axis passes
        # through the patch centroid, parallel to a world axis)
        other = [i for i in range(3) if i != ax_i]
        dx = pts[:, other[0]] - centre_all[other[0]]
        dy = pts[:, other[1]] - centre_all[other[1]]
        rho = np.sqrt(dx * dx + dy * dy)
        # fit a circle in the (rho, z) plane: (rho - R)^2 + (z - z0)^2 = r^2
        # linear form: 2*R*rho + 2*z0*z + (r^2 - R^2 - z0^2) = rho^2 + z^2
        A = np.column_stack([2 * rho, 2 * d_along, np.ones(len(pts))])
        b = rho * rho + d_along * d_along
        try:
            sol, *_ = np.linalg.lstsq(A, b, rcond=None)
        except Exception:
            continue
        R, z0, c3 = float(sol[0]), float(sol[1]), float(sol[2])
        r2 = c3 + R * R + z0 * z0
        if r2 <= 1e-6:
            continue
        r = math.sqrt(r2)
        # a real torus needs the tube offset from the axis; if R ~ 0 it's
        # a sphere, and if R < r the surface self-intersects
        if R <= r * 0.4 or R > 200 * r:
            continue
        # residual: RMS distance to the torus surface
        d = np.sqrt((rho - R) ** 2 + (d_along - z0) ** 2) - r
        resid = float(np.sqrt(np.mean(d * d)))
        centre = centre_all.copy()
        centre[ax_i] += z0
        entry = {"type": "torus", "axis": axis, "centre": centre,
                 "major_R": R, "minor_r": r, "residual": resid,
                 "length": float(d_along.max() - d_along.min())}
        if best is None or resid < best["residual"]:
            best = entry
    return best


def _fit_cone(pts, normals, areas):
    """Cone fit: apex + axis + half-angle. Returns dict or None.

    A cone's surface normals all lie on planes containing the apex. For
    each point p with normal n, the apex satisfies (p - apex) . n = 0.
    Stacking those equations over the patch gives a linear system whose
    solution is the apex, and the axis is the direction along which the
    (p - apex) vectors project farthest. The half-angle is the mean
    angle between the axis and the (p - apex) rays.
    """
    if len(pts) < 8:
        return None
    # apex A: solve n . A = n . p for every point (normals as rows)
    try:
        A_mat = normals
        b = np.einsum("ij,ij->i", normals, pts)
        apex, *_ = np.linalg.lstsq(A_mat, b, rcond=None)
    except Exception:
        return None
    # axis: PCA of the (p - apex) rays
    rays = pts - apex
    ln = np.linalg.norm(rays, axis=1)
    ok = ln > 1e-6
    if ok.sum() < 6:
        return None
    dirs = rays[ok] / ln[ok, None]
    M = (dirs * areas[ok, None]).T @ dirs
    ev, evec = np.linalg.eigh(M)
    axis = evec[:, -1]                  # dominant direction
    axis = axis / (np.linalg.norm(axis) or 1.0)
    # half-angle: acos(|dir . axis|), averaged
    cosang = np.abs(dirs @ axis)
    cosang = np.clip(cosang, -1.0, 1.0)
    half_angle = float(np.arccos(np.average(cosang, weights=areas[ok])))
    # too flat -> disc (would be caught as a plane); too pointy -> line
    if half_angle < math.radians(3) or half_angle > math.radians(85):
        return None
    # residual: point-to-cone-surface distance
    proj = rays @ axis                  # along-axis coord from apex
    perp = np.linalg.norm(rays - np.outer(proj, axis), axis=1)
    expected_perp = np.abs(proj) * math.tan(half_angle)
    d = perp - expected_perp
    resid = float(np.sqrt(np.mean(d * d)))
    length = float(proj.max() - proj.min())
    return {"type": "cone", "apex": apex, "axis": axis,
            "half_angle_rad": half_angle, "length": length,
            "residual": resid}


def _fit_sphere(pts, normals, areas):
    """Sphere fit: centre + radius. Returns dict or None.

    Algebraic (Kasa-style) 4-parameter fit: solve for c so that
    |p - c|^2 = R^2, expanded to a linear system in (cx, cy, cz, R^2).
    """
    if len(pts) < 8:
        return None
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]
    A_mat = np.column_stack([2 * x, 2 * y, 2 * z, np.ones(len(pts))])
    b = x * x + y * y + z * z
    try:
        sol, *_ = np.linalg.lstsq(A_mat, b, rcond=None)
    except Exception:
        return None
    cx, cy, cz, c3 = float(sol[0]), float(sol[1]), float(sol[2]), float(sol[3])
    r2 = c3 + cx * cx + cy * cy + cz * cz
    if r2 <= 1e-6:
        return None
    r = math.sqrt(r2)
    # Reject giant-radius spheres: a nearly-flat patch fits ANY sphere
    # with huge r and tiny residual (a plane is a sphere of infinite
    # radius), so left alone the sphere fit steals every flat face away
    # from the plane fit. A real sphere is at most a few times the
    # patch's own span; anything larger is a plane in disguise.
    span = float(np.linalg.norm(pts.max(axis=0) - pts.min(axis=0)))
    if r > 5.0 * max(span, 1e-6):
        return None
    d = np.linalg.norm(pts - np.array([cx, cy, cz]), axis=1) - r
    resid = float(np.sqrt(np.mean(d * d)))
    return {"type": "sphere", "centre": np.array([cx, cy, cz]),
            "radius": r, "residual": resid}


def fit(mesh, faces) -> dict:
    """Best-fitting primitive for a patch, with its residual in mm."""
    pts = mesh.triangles_center[faces]
    normals = mesh.face_normals[faces]
    areas = mesh.area_faces[faces]
    total = float(areas.sum())

    cands = []
    p = _fit_plane(pts, normals, areas)
    if p:
        cands.append(p)
    if len(faces) >= 8:
        try:
            c = _fit_cylinder(pts, normals, areas)
            if c:
                cands.append(c)
        except Exception:
            pass
        try:
            t = _fit_torus(pts, normals, areas)
            if t:
                cands.append(t)
        except Exception:
            pass
        try:
            k = _fit_cone(pts, normals, areas)
            if k:
                cands.append(k)
        except Exception:
            pass
        try:
            s = _fit_sphere(pts, normals, areas)
            if s:
                cands.append(s)
        except Exception:
            pass
    if not cands:
        return {"type": "unknown", "residual": float("inf"), "area": total,
                "faces": len(faces)}

    best = min(cands, key=lambda d: d["residual"])
    best["area"] = total
    best["faces"] = len(faces)

    # convexity: does the surface bulge toward its own normals?
    if best["type"] == "cylinder":
        to_axis = best["centre"] - pts
        to_axis -= np.outer(to_axis @ best["axis"], best["axis"])
        ln = np.linalg.norm(to_axis, axis=1)
        ok = ln > 1e-9
        if ok.any():
            dot = np.einsum("ij,ij->i", normals[ok], to_axis[ok] / ln[ok, None])
            best["convex"] = bool(np.average(dot, weights=areas[ok]) < 0)
    return best


def merge_cylinders(patches, r_tol=0.06, axis_tol=0.03, centre_tol=0.6):
    """Fuse patches that are the same physical cylinder.

    One surface routinely arrives as several patches - a bore split by
    the seam where the tessellation wraps, or a boss cut into quadrants
    by creases. Left alone it reports as N identical cylinders (a real
    part gave the same R22.967 seven times), which would then be
    emitted as seven concentric bosses.
    """
    cyls = [p for p in patches if p.get("type") == "cylinder"]
    others = [p for p in patches if p.get("type") != "cylinder"]

    merged: list[dict] = []
    for c in sorted(cyls, key=lambda d: -d.get("area", 0)):
        hit = None
        for m in merged:
            if abs(m["radius"] - c["radius"]) > r_tol * max(m["radius"], 1e-6):
                continue
            if 1.0 - abs(float(np.dot(m["axis"], c["axis"]))) > axis_tol:
                continue
            # distance between the two axes, measured perpendicular
            d = c["centre"] - m["centre"]
            d = d - np.dot(d, m["axis"]) * m["axis"]
            if np.linalg.norm(d) > max(centre_tol, 0.10 * m["radius"]):
                continue
            hit = m
            break
        if hit is None:
            merged.append(dict(c))
        else:
            w1, w2 = hit["area"], c["area"]
            tot = w1 + w2 or 1.0
            hit["radius"] = (hit["radius"] * w1 + c["radius"] * w2) / tot
            hit["area"] = tot
            hit["length"] = max(hit["length"], c["length"])
            hit["residual"] = max(hit["residual"], c["residual"])
            hit["faces"] = hit.get("faces", 0) + c.get("faces", 0)
            hit["face_index"] = np.concatenate(
                [hit.get("face_index", np.array([], int)),
                 c.get("face_index", np.array([], int))])
            # a surface reading convex in one patch and concave in
            # another is ambiguous; keep the larger patch's answer
            if w2 > w1:
                hit["convex"] = c.get("convex", hit.get("convex"))
    return others + merged


def analyse(mesh, crease_deg: float = 22.0, min_faces: int = 6,
            max_patches: int = 400) -> list[dict]:
    """Segment, fit, merge duplicates, return patches sorted by area.

    The patch budget tightens on dense meshes. Each kept patch holds its
    own face-index array, so 400 patches of a 50k-face part is a lot of
    memory to carry for features that are advisory anyway - and on a
    small machine that is the difference between finishing and being
    killed by the OS.
    """
    n = len(mesh.faces)
    if n > 30000:
        max_patches = min(max_patches, 120)
        min_faces = max(min_faces, 12)
    elif n > 12000:
        max_patches = min(max_patches, 220)

    out = []
    for faces in segment(mesh, crease_deg, min_faces)[:max_patches]:
        try:
            d = fit(mesh, faces)
        except Exception:
            continue
        d["face_index"] = faces
        out.append(d)
    out = merge_cylinders(out)
    out.sort(key=lambda d: -d.get("area", 0.0))
    return out


def cylinders(patches, max_residual=0.25, min_area=1.0) -> list[dict]:
    return [p for p in patches
            if p.get("type") == "cylinder"
            and p.get("residual", 9e9) <= max_residual
            and p.get("area", 0) >= min_area]


def planes(patches, max_residual=0.25, min_area=1.0) -> list[dict]:
    return [p for p in patches
            if p.get("type") == "plane"
            and p.get("residual", 9e9) <= max_residual
            and p.get("area", 0) >= min_area]
