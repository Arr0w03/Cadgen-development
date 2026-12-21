"""
verify.py
====================================================================
Compare a reconstructed solid against the source STL and report the
metrics that matter for design-intent reconstruction:

    IoU (volumetric)      -- necessary, not sufficient
    Hausdorff distance    -- worst-case surface disagreement
    max deviation         -- same, reported explicitly
    RMS deviation         -- typical surface disagreement

The reconstruction is built ANALYTICALLY, mirroring exactly the Inventor
feature recipe (base cylinder minus N patterned flute prisms, etc.), so
these numbers validate the RECIPE before a single line of VBA is emitted.
Inventor itself is not required to run this.
"""

from __future__ import annotations

import warnings

import numpy as np

warnings.filterwarnings("ignore")


def _sample_surface(mesh, n=40000):
    pts, _ = mesh.sample(n, return_index=True) if hasattr(mesh, "sample") \
        else (mesh.vertices, None)
    return np.asarray(pts)


def surface_deviation(recon, target, n=40000):
    """Two-sided surface deviation between two meshes, in mm.

    Sample points on each surface, measure the nearest-surface distance
    to the other, and combine. Symmetric so neither missing nor extra
    material can hide.
    """
    import trimesh

    a = _sample_surface(recon, n)
    b = _sample_surface(target, n)
    # distance from recon surface -> target surface and vice versa
    _, da, _ = trimesh.proximity.closest_point(target, a)
    _, db, _ = trimesh.proximity.closest_point(recon, b)
    both = np.concatenate([da, db])
    return {
        "hausdorff_mm": round(float(both.max()), 4),
        "max_deviation_mm": round(float(both.max()), 4),
        "rms_deviation_mm": round(float(np.sqrt(np.mean(both ** 2))), 4),
        "mean_deviation_mm": round(float(both.mean()), 4),
        "p95_deviation_mm": round(float(np.percentile(both, 95)), 4),
    }


def volumetric_iou(recon, target, pitch=None):
    """Voxel IoU. Uses a shared grid so intersection/union are exact on
    the grid. Pitch defaults to ~1% of the bbox diagonal."""
    import trimesh

    lo = np.minimum(recon.bounds[0], target.bounds[0])
    hi = np.maximum(recon.bounds[1], target.bounds[1])
    diag = float(np.linalg.norm(hi - lo))
    if pitch is None:
        pitch = max(diag / 120.0, 1e-3)

    # sample a dense point grid, test containment in each solid
    grid = np.mgrid[
        lo[0]:hi[0]:pitch, lo[1]:hi[1]:pitch, lo[2]:hi[2]:pitch
    ].reshape(3, -1).T
    ri = recon.contains(grid)
    ti = target.contains(grid)
    inter = int(np.count_nonzero(ri & ti))
    union = int(np.count_nonzero(ri | ti))
    return {
        "iou": round(inter / union, 4) if union else 0.0,
        "voxel_pitch_mm": round(pitch, 4),
        "recon_voxels": int(ri.sum()),
        "target_voxels": int(ti.sum()),
    }


def compare(recon, target, n=40000, pitch=None):
    """Full metric bundle. `target` should be watertight for IoU; if it
    is not, IoU is skipped and the caller is told why."""
    out = {"surface": surface_deviation(recon, target, n)}
    if target.is_watertight and recon.is_watertight:
        out["volume"] = volumetric_iou(recon, target, pitch)
    else:
        out["volume"] = {"iou": None,
                         "note": "target or recon not watertight; "
                                 "IoU skipped, trust surface deviation"}
    return out


def verdict(metrics, rms_tol=0.15, max_tol=0.6):
    """Deviation-based accept/reject (NOT IoU-based).

    A feature recipe is accepted only when its typical (RMS) and
    worst-case (max) surface deviations are both within tolerance. This
    is the gate that keeps a geometrically wrong shape from being
    accepted on a flattering IoU.
    """
    s = metrics["surface"]
    ok = s["rms_deviation_mm"] <= rms_tol and s["max_deviation_mm"] <= max_tol
    return {
        "accept": bool(ok),
        "rms_tol_mm": rms_tol,
        "max_tol_mm": max_tol,
        "reason": ("within tolerance" if ok else
                   f"rms {s['rms_deviation_mm']} (tol {rms_tol}) / "
                   f"max {s['max_deviation_mm']} (tol {max_tol})"),
    }
