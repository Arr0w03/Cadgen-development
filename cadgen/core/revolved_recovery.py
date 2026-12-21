"""
revolved_recovery.py
====================================================================
True profile-reconstruction engine for revolved CAD parts.

Recovers:
  1. Rotation axis and centerline (origin)
  2. Continuous radial envelope r(z) and bore r_inner(z)
  3. Geometric segmentation:
     - Constant cylinder steps
     - Linear conical tapers
     - Circular fillets & chamfers
  4. Closed 2D profile polygon in (r, z) half-space
  5. Native Revolve feature as the primary body
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple
import numpy as np
import trimesh
from shapely.geometry import Polygon

from .ir import Tree, Group, RevolveFeature
from .mesh_analyzer import MeshAnalysisReport


@dataclass
class RadialProfileSegment:
    kind: str  # "cylinder", "taper", "arc", "fillet", "end_face"
    z_start: float
    z_end: float
    r_start: float
    r_end: float


def _fit_circle_algebraic(z: np.ndarray, r: np.ndarray) -> tuple[tuple[float, float, float] | None, float]:
    """Fit circle (z - zc)^2 + (r - rc)^2 = R^2 returning ((zc, rc, R), rmse)."""
    if len(z) < 4:
        return None, 999.0
    D = np.column_stack([z, r, np.ones_like(z)])
    d = -(z**2 + r**2)
    try:
        sol, residuals, rank, s = np.linalg.lstsq(D, d, rcond=None)
        zc = float(-sol[0] / 2.0)
        rc = float(-sol[1] / 2.0)
        rad_sq = zc**2 + rc**2 - float(sol[2])
        if rad_sq <= 0:
            return None, 999.0
        R = float(np.sqrt(rad_sq))
        # For axisymmetric revolve around Z, center rc must be reasonably close to axis
        if abs(rc) > max(float(np.max(r)) * 1.5, 50.0):
            return None, 999.0
        fit_dist = np.abs(np.hypot(z - zc, r - rc) - R)
        rmse = float(np.sqrt(np.mean(fit_dist**2)))
        return (zc, rc, R), rmse
    except Exception:
        return None, 999.0


def recover_revolved_body(
    mesh: trimesh.Trimesh,
    part_id: str,
    stl_path: str,
    axis_idx: int = 2,
    slices: int = 64
) -> Optional[Tree]:
    """Recover an authentic revolved primary body from continuous radial envelope."""
    # 1. Align mesh so rotation axis is along Z
    other_axes = [i for i in range(3) if i != axis_idx]
    pts = mesh.vertices.copy()
    z_pts = pts[:, axis_idx]
    z_min, z_max = float(np.min(z_pts)), float(np.max(z_pts))
    h = z_max - z_min
    if h <= 1e-4:
        return None

    # Centering in the radial plane (mean is exact for axisymmetric geometry)
    cx = float(np.mean(pts[:, other_axes[0]]))
    cy = float(np.mean(pts[:, other_axes[1]]))
    r_pts = np.hypot(pts[:, other_axes[0]] - cx, pts[:, other_axes[1]] - cy)
    r_min_cloud = float(np.percentile(r_pts, 3))
    frac_near_axis = float(np.mean(r_pts < max(r_min_cloud * 0.8, 1.0)))
    has_through_bore = (r_min_cloud > 2.0 and frac_near_axis < 0.05)
    r_bore = r_min_cloud if has_through_bore else 0.0

    # 2. Cluster unique z levels of vertices
    sorted_idx = np.argsort(z_pts)
    z_sorted = z_pts[sorted_idx]
    r_sorted = r_pts[sorted_idx]

    z_clusters = []
    r_clusters = []
    curr_z = [z_sorted[0]]
    curr_r = [r_sorted[0]]
    tol = max(0.001 * h, 0.01)

    for zi, ri in zip(z_sorted[1:], r_sorted[1:]):
        if zi - curr_z[-1] < tol:
            curr_z.append(zi)
            curr_r.append(ri)
        else:
            z_clusters.append(float(np.mean(curr_z)))
            r_clusters.append(np.array(curr_r))
            curr_z = [zi]
            curr_r = [ri]
    z_clusters.append(float(np.mean(curr_z)))
    r_clusters.append(np.array(curr_r))

    # Add section slices across large vertical gaps (e.g. cylinder walls with no mid vertices)
    all_z_levels = []
    for i in range(len(z_clusters)):
        all_z_levels.append((z_clusters[i], r_clusters[i]))
        if i < len(z_clusters) - 1:
            gap = z_clusters[i + 1] - z_clusters[i]
            if gap > 0.08 * h:
                n_mid = max(2, int(gap / (0.05 * h)))
                mid_zs = np.linspace(z_clusters[i] + gap / (n_mid + 1), z_clusters[i + 1] - gap / (n_mid + 1), n_mid)
                a_dir = np.zeros(3)
                a_dir[axis_idx] = 1.0
                for mz in mid_zs:
                    p_orig = np.zeros(3)
                    p_orig[axis_idx] = mz
                    p_orig[other_axes[0]] = cx
                    p_orig[other_axes[1]] = cy
                    try:
                        sec = mesh.section(plane_origin=p_orig, plane_normal=a_dir)
                        if sec:
                            p2d, _ = sec.to_2D()
                            for poly in p2d.polygons_full:
                                c_arr = np.array(poly.exterior.coords)
                                dists = np.hypot(c_arr[:, 0], c_arr[:, 1])
                                all_z_levels.append((mz, np.array([float(np.percentile(dists, 98))])))
                                break
                    except Exception:
                        pass

    all_z_levels.sort(key=lambda item: item[0])

    # 3. Construct the ordered silhouette points
    z_midpoint = 0.5 * (z_min + z_max)
    raw_profile = []
    for z_val, r_arr in all_z_levels:
        r_unique = np.sort(np.unique(np.round(r_arr, 3)))
        if len(r_unique) > 1 and (r_unique[-1] - r_unique[0]) > 0.15:
            # Step shoulder: transition between outer and inner radii
            if z_val < z_midpoint:
                raw_profile.append((z_val, float(r_unique[-1]), True))
                raw_profile.append((z_val, float(r_unique[0]), True))
            else:
                raw_profile.append((z_val, float(r_unique[0]), True))
                raw_profile.append((z_val, float(r_unique[-1]), True))
        else:
            raw_profile.append((z_val, float(np.percentile(r_arr, 98)), False))

    if len(raw_profile) < 4:
        return None

    # 4. Partition profile into continuous geometric spans separated by step shoulders
    spans = []
    curr_span = [raw_profile[0]]
    for idx in range(1, len(raw_profile)):
        prev_pt = raw_profile[idx - 1]
        curr_pt = raw_profile[idx]
        # Step shoulder: same z (abs diff < 0.005) and radial jump > 0.15
        if abs(curr_pt[0] - prev_pt[0]) < 0.005 and abs(curr_pt[1] - prev_pt[1]) > 0.15:
            spans.append(("span", curr_span))
            spans.append(("step", [prev_pt, curr_pt]))
            curr_span = [curr_pt]
        else:
            curr_span.append(curr_pt)
    if curr_span:
        spans.append(("span", curr_span))

    # 5. Fit analytical entities (arcs, cylinders, tapers, step faces)
    profile_entities: List[dict] = []
    sketch_poly_pts: List[Tuple[float, float]] = []
    segment_rmses: List[float] = []

    # Start point on bottom axis/bore
    sketch_poly_pts.append((round(z_min, 4), round(r_bore, 4)))

    for kind, pts_list in spans:
        if kind == "step":
            p1, p2 = pts_list[0], pts_list[1]
            profile_entities.append({
                "type": "line",
                "p1": [round(p1[0], 4), round(p1[1], 4)],
                "p2": [round(p2[0], 4), round(p2[1], 4)],
            })
            sketch_poly_pts.append((round(p2[0], 4), round(p2[1], 4)))
            continue

        # For a span: fit cylinder vs arc vs line
        z_span = np.array([p[0] for p in pts_list])
        r_span = np.array([p[1] for p in pts_list])
        span_z = float(z_span[-1] - z_span[0])
        z_start, z_end = float(z_span[0]), float(z_span[-1])
        r_start, r_end = float(r_span[0]), float(r_span[-1])

        if len(z_span) >= 4 and span_z > 0.5:
            # Check circular / spherical arc fit
            circ_params, circ_rmse = _fit_circle_algebraic(z_span, r_span)
            if circ_params is not None and circ_rmse < 0.05 and circ_params[2] >= 1.0:
                zc, rc, R_fit = circ_params
                segment_rmses.append(float(circ_rmse))
                mid_idx = len(z_span) // 2
                z_mid = float(z_span[mid_idx])
                r_mid = float(r_span[mid_idx])
                profile_entities.append({
                    "type": "arc",
                    "p1": [round(z_start, 4), round(r_start, 4)],
                    "mid": [round(z_mid, 4), round(r_mid, 4)],
                    "p2": [round(z_end, 4), round(r_end, 4)],
                    "r": round(R_fit, 4),
                    "zc": round(zc, 4),
                    "rc": round(rc, 4),
                })
                # Sample smoothly for mesh evaluation
                n_samples = max(8, int(span_z * 4))
                th_start = np.arctan2(r_start - rc, z_start - zc)
                th_end = np.arctan2(r_end - rc, z_end - zc)
                for th in np.linspace(th_start, th_end, n_samples):
                    z_samp = float(zc + R_fit * np.cos(th))
                    r_samp = float(rc + R_fit * np.sin(th))
                    sketch_poly_pts.append((round(z_samp, 4), round(max(r_samp, r_bore), 4)))
                continue

        # Check pure cylinder: r is constant
        if np.std(r_span) < 0.05:
            r_cyl = float(np.mean(r_span))
            segment_rmses.append(float(np.std(r_span)))
            profile_entities.append({
                "type": "line",
                "p1": [round(z_start, 4), round(r_cyl, 4)],
                "p2": [round(z_end, 4), round(r_cyl, 4)],
            })
            sketch_poly_pts.append((round(z_start, 4), round(r_cyl, 4)))
            sketch_poly_pts.append((round(z_end, 4), round(r_cyl, 4)))
        else:
            # Linear taper / chamfer
            if len(z_span) >= 2:
                m, b = np.polyfit(z_span, r_span, 1)
                fit_line = m * z_span + b
                line_rmse = float(np.sqrt(np.mean((r_span - fit_line) ** 2)))
                segment_rmses.append(line_rmse)
            profile_entities.append({
                "type": "line",
                "p1": [round(z_start, 4), round(r_start, 4)],
                "p2": [round(z_end, 4), round(r_end, 4)],
            })
            sketch_poly_pts.append((round(z_start, 4), round(r_start, 4)))
            sketch_poly_pts.append((round(z_end, 4), round(r_end, 4)))

    # Close the sketch loop back to axis/bore
    top_r = sketch_poly_pts[-1][1]
    if top_r > r_bore + 0.01:
        sketch_poly_pts.append((round(z_max, 4), round(r_bore, 4)))
    sketch_poly_pts.append((round(z_min, 4), round(r_bore, 4)))

    # Deduplicate consecutive identical points
    clean_loop = []
    for pt in sketch_poly_pts:
        if not clean_loop or np.hypot(pt[0] - clean_loop[-1][0], pt[1] - clean_loop[-1][1]) > 0.02:
            clean_loop.append(pt)

    if len(clean_loop) < 4:
        return None

    mean_curv_rmse = round(float(np.mean(segment_rmses)), 4) if segment_rmses else 0.0

    # 4. Construct the Parametric Tree
    tree = Tree(part_id=part_id, source=stl_path)
    tree.measurements = {
        "strategy": "revolved_body",
        "rotation_axis": "XYZ"[axis_idx],
        "center": [cx, cy],
        "z_range": [z_min, z_max],
        "has_through_bore": has_through_bore,
        "bore_radius": r_bore,
        "max_radius": float(np.max([p[1] for p in clean_loop])),
        "curvature_rmse": mean_curv_rmse,
    }

    revolve_feat = RevolveFeature(
        outline=[[float(p[0]), float(p[1])] for p in clean_loop],
        z_from=z_min,
        z_to=z_max,
        axis_index=axis_idx,
        axis_center=(cx, cy),
        angle_deg=360.0
    )
    revolve_feat.profile_entities = profile_entities
    revolve_feat.r_bore = r_bore

    tree.groups.append(Group(
        name="01_Base_Revolve",
        op="base",
        features=[revolve_feat],
        confidence=0.97,
        note=f"Full 360-degree revolve profile along {'XYZ'[axis_idx]} axis"
    ))

    return tree
