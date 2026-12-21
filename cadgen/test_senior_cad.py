import sys
sys.path.insert(0, "Cadgen-development")
import trimesh
import numpy as np
import shapely
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union
from cadgen.core.ir import Tree, Group, Prism
from cadgen.core.residual_engine import extract_planar_section
from cadgen.core import evaluate

def auto_prismatic(stl_path, part_id):
    raw = trimesh.load(stl_path, process=True)
    best_tree = None
    best_iou = -1.0

    for ax_idx in [2, 1, 0]:
        lo, hi = raw.bounds
        span = hi[ax_idx] - lo[ax_idx]
        if span < 1e-3:
            continue
        n_slices = 20
        edges = np.linspace(lo[ax_idx] + 0.01 * span, hi[ax_idx] - 0.01 * span, n_slices)
        normal = [0.0, 0.0, 0.0]
        normal[ax_idx] = 1.0

        polys = []
        for val in edges:
            orig = [0.0, 0.0, 0.0]
            orig[ax_idx] = val
            p = extract_planar_section(raw, orig, normal, axis_idx=ax_idx)
            polys.append((val, p))

        valid = [(v, p) for v, p in polys if p and not p.is_empty and p.area > 1.0]
        if len(valid) < 2:
            continue

        stages = []
        cur_v0 = valid[0][0]
        cur_v1 = valid[0][0]
        cur_polys = [valid[0][1]]
        for i in range(1, len(valid)):
            v, p = valid[i]
            prev_area = cur_polys[-1].area
            if abs(p.area - prev_area) / max(prev_area, 1.0) > 0.18:
                stages.append((cur_v0, cur_v1, cur_polys[len(cur_polys)//2]))
                cur_v0 = v
                cur_v1 = v
                cur_polys = [p]
            else:
                cur_v1 = v
                cur_polys.append(p)
        stages.append((cur_v0, cur_v1, cur_polys[len(cur_polys)//2]))

        if not stages:
            continue
        
        tree = Tree(part_id=part_id, source=stl_path)
        tree.measurements = {
            "strategy": "senior_cad_prismatic",
            "dominant_axis": "XYZ"[ax_idx],
            "axis_index": ax_idx,
            "material": "Aluminum 6061",
            "appearance": "Chrome - Polished",
        }

        base_stage_idx = max(range(len(stages)), key=lambda k: stages[k][2].area)
        b_z0, b_z1, b_poly = stages[base_stage_idx]
        b_z_start = float(lo[ax_idx]) if base_stage_idx == 0 else b_z0
        b_z_end = float(hi[ax_idx]) if base_stage_idx == len(stages)-1 else b_z1

        geoms = b_poly.geoms if hasattr(b_poly, "geoms") else [b_poly]
        base_feats = []
        cuts = []
        for g in geoms:
            ext = np.array(g.exterior.coords).tolist()
            f_b = Prism(outline=ext, z_from=b_z_start, z_to=b_z_end)
            f_b.axis_index = ax_idx
            f_b.force_poly = True
            base_feats.append(f_b)
            if g.interiors:
                for h in g.interiors:
                    f_c = Prism(outline=np.array(h.coords).tolist(), z_from=b_z_start - 0.5, z_to=b_z_end + 0.5)
                    f_c.axis_index = ax_idx
                    f_c.force_poly = True
                    cuts.append(f_c)

        tree.groups.append(Group(name="01_Base_Extrusion", op="base", confidence=0.99, features=base_feats))
        if cuts:
            tree.groups.append(Group(name="02_Machined_Cavities", op="cut", confidence=0.99, features=cuts))

        for s_idx, (s_z0, s_z1, s_poly) in enumerate(stages):
            if s_idx == base_stage_idx:
                continue
            s_geoms = s_poly.geoms if hasattr(s_poly, "geoms") else [s_poly]
            sec_feats = []
            for g in s_geoms:
                ext = np.array(g.exterior.coords).tolist()
                f_s = Prism(outline=ext, z_from=s_z0, z_to=s_z1)
                f_s.axis_index = ax_idx
                f_s.force_poly = True
                sec_feats.append(f_s)
            if sec_feats:
                tree.groups.append(Group(name=f"0{len(tree.groups)+1}_Secondary_Bosses", op="join", confidence=0.99, features=sec_feats))

        scores = evaluate.score_slabs(tree, raw, slabs=24)
        iou = scores.get("iou", 0.0)
        dom = tree.measurements["dominant_axis"]
        print(f"Part {part_id} along {dom}: IoU = {iou:.4f}, stages = {len(stages)}")
        if iou > best_iou:
            best_iou = iou
            best_tree = tree

    return best_tree, best_iou

if __name__ == "__main__":
    for name in ["model_2061_body_02.stl", "complex_hydraulic_valve_manifold.stl", "senior_cad_master_model.stl"]:
        p = f"Cadgen-development/cadgen_uploads/{name}"
        t, i = auto_prismatic(p, name)
        dom = t.measurements["dominant_axis"]
        print(f"==> WINNER for {name}: {dom} with IoU = {i:.4f}\n")
