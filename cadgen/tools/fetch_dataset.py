"""
fetch_dataset.py
====================================================================
Fetch and verify the STL meshes that pair with cad_dataset/parts.

The meshes (~470 MB unpacked) are not in git: `automated_output/` and
`*.stl` are ignored. They live as a zip on a GitHub release, and
cad_dataset/stl_manifest.json pins the zip hash and every STL hash so a
benchmark always runs on exactly the same files.

    # download (needs the GitHub CLI, signed in with access to the repo)
    gh release download dataset-v1 --repo Nikhilv77/cadgen --pattern automated_output.zip

    # unpack into ./automated_output and verify every hash
    python -m cadgen.tools.fetch_dataset automated_output.zip

    # verify an existing ./automated_output without unpacking
    python -m cadgen.tools.fetch_dataset --verify

    # rebuild the manifest after publishing a new release (maintainers)
    python -m cadgen.tools.fetch_dataset automated_output.zip --write-manifest --release dataset-v2
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
STL_DIR = ROOT / "automated_output"
PARTS_DIR = ROOT / "cad_dataset" / "parts"
MANIFEST = ROOT / "cad_dataset" / "stl_manifest.json"
REPO = "Nikhilv77/cadgen"


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def model_key(name: str) -> str:
    """model_2000_body_01 -> model_2000; ground truth is stored per model."""
    return re.sub(r"_body_\d+$", "", name)


def build_manifest(zip_path: Path, release: str) -> dict:
    stls = sorted(STL_DIR.glob("*.stl"))
    parts = sorted(p.name for p in PARTS_DIR.iterdir() if p.is_dir())
    bodies: dict[str, list[str]] = {}
    for p in stls:
        bodies.setdefault(model_key(p.stem), []).append(p.name)
    pairs = {}
    for pid in parts:
        files = bodies.get(model_key(pid))
        if files:
            pairs[pid] = {"stl": files, "single_body": len(files) == 1}
    return {
        "release": release,
        "repo": REPO,
        "asset": zip_path.name,
        "asset_sha256": sha256(zip_path),
        "stl_count": len(stls),
        "parts_with_ground_truth": len(parts),
        "pairs_single_body": sum(1 for v in pairs.values() if v["single_body"]),
        "pairs_multi_body": sum(1 for v in pairs.values() if not v["single_body"]),
        "pairs": pairs,
        "files": {p.name: sha256(p) for p in stls},
    }


def verify(manifest: dict) -> int:
    bad = 0
    for name, digest in manifest["files"].items():
        path = STL_DIR / name
        if not path.is_file():
            print(f"missing  {name}")
            bad += 1
        elif sha256(path) != digest:
            print(f"changed  {name}")
            bad += 1
    print(f"{len(manifest['files']) - bad}/{len(manifest['files'])} STL files verified")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("zip", nargs="?", type=Path, help="automated_output.zip from the release")
    ap.add_argument("--verify", action="store_true", help="only verify ./automated_output")
    ap.add_argument("--write-manifest", action="store_true", help="regenerate the manifest")
    ap.add_argument("--release", default="dataset-v1")
    args = ap.parse_args()

    if args.zip:
        if not args.write_manifest:
            expected = json.loads(MANIFEST.read_text())["asset_sha256"]
            if sha256(args.zip) != expected:
                print(f"{args.zip} does not match the manifest hash; refusing to unpack")
                return 1
        with zipfile.ZipFile(args.zip) as z:
            z.extractall(ROOT)
        print(f"unpacked into {STL_DIR}")
        if args.write_manifest:
            manifest = build_manifest(args.zip, args.release)
            MANIFEST.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")
            print(f"wrote {MANIFEST} ({manifest['stl_count']} STLs, "
                  f"{manifest['pairs_single_body']} single-body pairs)")
            return 0
    elif not args.verify:
        ap.error("pass the release zip, or --verify")

    return 1 if verify(json.loads(MANIFEST.read_text())) else 0


if __name__ == "__main__":
    sys.exit(main())
