"""
ingest.py
====================================================================
Push batch results from disk into Neon.

    python -m cadgen.ingest cadgen_corpus

Reads the *.tree.json / *.validation.json pairs the CLI writes and
upserts one row per part, so re-running is safe and idempotent.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import db
from .core.ir import Tree


def ingest(folder: Path) -> tuple[int, int]:
    ok = fail = 0
    for tf in sorted(folder.glob("*.tree.json")):
        part = tf.name[:-len(".tree.json")]
        vf = folder / f"{part}.validation.json"
        try:
            tree = Tree.from_dict(json.loads(tf.read_text(encoding="utf-8")))
            val = (json.loads(vf.read_text(encoding="utf-8"))
                   if vf.is_file() else {})
            saved, why = db.save(tree, val.get("metrics", {}),
                                 val.get("verdict", "UNKNOWN"))
            if saved:
                ok += 1
            else:
                fail += 1
                print(f"  {part}: {why}", file=sys.stderr)
        except Exception as exc:
            fail += 1
            print(f"  {part}: {type(exc).__name__}: {exc}", file=sys.stderr)
    return ok, fail


def main(argv=None) -> int:
    ap = argparse.ArgumentParser("cadgen.ingest")
    ap.add_argument("folder", nargs="?", default="cadgen_corpus")
    args = ap.parse_args(argv)

    if not db.available():
        print(f"set {db.ENV_VAR} first", file=sys.stderr)
        return 2

    created, why = db.init()
    if not created:
        print(f"schema: {why}", file=sys.stderr)
        return 2

    ok, fail = ingest(Path(args.folder))
    print(f"  ingested {ok}, failed {fail}")
    print(f"  {db.stats()}")
    return 0 if fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
