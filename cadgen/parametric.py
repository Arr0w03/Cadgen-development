"""
parametric.py
====================================================================
STL -> real Inventor feature history.

    python -m cadgen.parametric automated_output/model_2000_body_01.stl

Slices the part at its mid-plane, decomposes the outer boundary and
every opening into circles / arcs / lines, and emits one sketch and one
extrusion per loop.

This is the path that produces an EDITABLE model. The other emitter
traces outlines as polylines: it scores just as well against the scan
and gives you nothing to change.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from .core import recognize, evaluate, curvefit, emit_parametric

ROOT = Path(__file__).resolve().parent.parent


def build(stl_path, part_id=None, fillet_mm=None, tol=None):
    stl_path = str(stl_path)
    part_id = part_id or Path(stl_path).stem

    mesh, axis, frac, _T = recognize.prepare(stl_path)
    plate, conf = recognize.find_plate(mesh)

    # Slice inside the body, off any coplanar face
    pl = None
    for frac_off in (0.0, 0.12, -0.12, 0.3, -0.3):
        pl = recognize._section(mesh, plate.cz + frac_off * plate.thickness)
        if pl is not None and pl.polygons_full:
            break
    if pl is None or not pl.polygons_full:
        raise RuntimeError("no usable section")

    poly = max(pl.polygons_full, key=lambda p: p.area)

    ext = np.asarray(poly.exterior.coords)[:-1]
    outer = curvefit.decompose(ext, tol)

    cuts = []
    for ring in poly.interiors:
        pts = np.asarray(ring.coords)[:-1]
        segs = curvefit.decompose(pts, tol)
        if segs:
            cuts.append(segs)
    # biggest openings first, so Sketch2 is the dominant one
    cuts.sort(key=lambda s: -len(s))

    vba = emit_parametric.emit(
        part_id=part_id,
        outer_segs=outer,
        cut_loops=cuts,
        thickness_mm=plate.thickness,
        metrics=None,
        fillet_mm=fillet_mm,
    )
    return {
        "part_id": part_id, "vba": vba, "outer": outer, "cuts": cuts,
        "thickness": plate.thickness, "plate_conf": conf,
        "bbox": [round(float(v), 3) for v in mesh.extents],
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("cadgen.parametric")
    ap.add_argument("stl")
    ap.add_argument("-o", "--out", default=None)
    ap.add_argument("--fillet", type=float, default=None,
                    help="attempt a fillet of this radius, in mm")
    ap.add_argument("--tol", type=float, default=None,
                    help="fitting tolerance in mm")
    args = ap.parse_args(argv)

    r = build(args.stl, fillet_mm=args.fillet, tol=args.tol)

    print(f"  part      : {r['part_id']}")
    print(f"  bbox mm   : {r['bbox']}")
    print(f"  thickness : {r['thickness']:.3f} mm")
    print(f"  outer     : {curvefit.summarise(r['outer'])}")
    for i, c in enumerate(r["cuts"], start=2):
        print(f"  Sketch{i}   : {curvefit.summarise(c)}")

    out = Path(args.out) if args.out else ROOT / f"{r['part_id']}_parametric.vba"
    out.write_text(r["vba"], encoding="utf-8")
    print(f"  -> {out}  ({len(r['vba'].splitlines())} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
