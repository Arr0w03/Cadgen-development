"""
db.py
====================================================================
Neon (Postgres) storage for the corpus.

The connection string comes from the CADGEN_DATABASE_URL environment
variable. There is a hardcoded Neon URL in rag_cad_codegen.py; it is
NOT copied here, because a live credential in source gets committed,
pushed and cached in every clone. Export it once instead:

    setx CADGEN_DATABASE_URL "postgresql://...neon.tech/neondb?sslmode=require"

Everything degrades gracefully: with no URL set, or Neon unreachable,
the API still analyses and generates. The database is a record of
results, not a dependency of the pipeline.
"""

from __future__ import annotations

import json
import os
import time
from contextlib import contextmanager

ENV_VAR = "CADGEN_DATABASE_URL"

SCHEMA = """
CREATE TABLE IF NOT EXISTS cadgen_parts (
    part_id         TEXT PRIMARY KEY,
    source_path     TEXT,
    strategy        TEXT,
    base_axis       TEXT,
    verdict         TEXT,
    iou             DOUBLE PRECISION,
    iou_stderr      DOUBLE PRECISION,
    confidence      DOUBLE PRECISION,
    group_count     INTEGER,
    feature_count   INTEGER,
    mesh_volume     DOUBLE PRECISION,
    recon_volume    DOUBLE PRECISION,
    bbox_x          DOUBLE PRECISION,
    bbox_y          DOUBLE PRECISION,
    bbox_z          DOUBLE PRECISION,
    face_counts     JSONB,
    tree            JSONB,
    metrics         JSONB,
    updated_at      TIMESTAMPTZ DEFAULT now()
);

CREATE INDEX IF NOT EXISTS cadgen_parts_verdict_idx ON cadgen_parts (verdict);
CREATE INDEX IF NOT EXISTS cadgen_parts_iou_idx     ON cadgen_parts (iou DESC);
"""


def _from_env_file() -> str | None:
    """Read the DSN from a .env file next to the package or project.

    Needed because `setx` only reaches processes started AFTERWARDS -
    an already-running shell, and anything it launches, keeps the old
    environment and reports the database as unconfigured even though
    the variable is set.
    """
    here = os.path.dirname(os.path.abspath(__file__))
    for path in (os.path.join(here, ".env"),
                 os.path.join(os.path.dirname(here), ".env")):
        try:
            # utf-8-sig, not utf-8: PowerShell's `-Encoding utf8` writes a
            # BOM, which otherwise becomes part of the first key name and
            # makes the variable silently invisible.
            with open(path, "r", encoding="utf-8-sig") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    if k.strip() == ENV_VAR:
                        return v.strip().strip('"').strip("'") or None
        except OSError:
            continue
    return None


def dsn() -> str | None:
    return os.environ.get(ENV_VAR) or _from_env_file()


def available() -> bool:
    if not dsn():
        return False
    try:
        import psycopg2  # noqa: F401
        return True
    except Exception:
        return False


@contextmanager
def connect(timeout: int = 5):
    """Short timeout on purpose: a slow database must never be the
    reason an analysis request hangs."""
    import psycopg2
    conn = psycopg2.connect(dsn(), connect_timeout=timeout)
    try:
        yield conn
    finally:
        conn.close()


def init() -> tuple[bool, str]:
    if not dsn():
        return False, f"{ENV_VAR} is not set"
    try:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute(SCHEMA)
            conn.commit()
        return True, "schema ready"
    except Exception as exc:
        return False, f"{type(exc).__name__}: {exc}"


def _py(v):
    """numpy scalar -> Python scalar.

    Belt and braces alongside the fix in evaluate: any numpy value that
    reaches psycopg2 is rendered by repr, so a stray np.float64 turns
    into invalid SQL rather than a number.
    """
    if hasattr(v, "item") and not isinstance(v, (str, bytes, dict, list)):
        try:
            return v.item()
        except Exception:
            return v
    return v


def _clean(obj):
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return _py(obj)


def save(tree, metrics: dict, verdict: str) -> tuple[bool, str]:
    if not available():
        return False, "database not configured"
    m = tree.measurements or {}
    metrics = _clean(metrics or {})
    bbox = m.get("bbox_mm") or [None, None, None]
    row = tuple(_py(x) for x in (
        tree.part_id, tree.source, m.get("strategy"), m.get("base_axis"),
        verdict, metrics.get("iou"), metrics.get("iou_stderr"),
        tree.confidence, len(tree.groups), len(tree.features),
        metrics.get("mesh_volume_mm3"), metrics.get("recon_volume_mm3"),
        bbox[0], bbox[1], bbox[2],
        json.dumps(tree.feature_counts()),
        json.dumps(_clean(tree.to_dict())), json.dumps(metrics),
    ))
    sql = """
        INSERT INTO cadgen_parts (
            part_id, source_path, strategy, base_axis, verdict, iou,
            iou_stderr, confidence, group_count, feature_count,
            mesh_volume, recon_volume, bbox_x, bbox_y, bbox_z,
            face_counts, tree, metrics, updated_at)
        VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s, now())
        ON CONFLICT (part_id) DO UPDATE SET
            source_path = EXCLUDED.source_path,
            strategy    = EXCLUDED.strategy,
            base_axis   = EXCLUDED.base_axis,
            verdict     = EXCLUDED.verdict,
            iou         = EXCLUDED.iou,
            iou_stderr  = EXCLUDED.iou_stderr,
            confidence  = EXCLUDED.confidence,
            group_count = EXCLUDED.group_count,
            feature_count = EXCLUDED.feature_count,
            mesh_volume = EXCLUDED.mesh_volume,
            recon_volume = EXCLUDED.recon_volume,
            bbox_x = EXCLUDED.bbox_x, bbox_y = EXCLUDED.bbox_y,
            bbox_z = EXCLUDED.bbox_z,
            face_counts = EXCLUDED.face_counts,
            tree = EXCLUDED.tree, metrics = EXCLUDED.metrics,
            updated_at = now();
    """
    # Neon is serverless: the pooler drops idle connections, and a
    # long batch WILL hit that. One dropped connection is not a
    # failure worth losing a row over, so reconnect and try again.
    last = ""
    for attempt in range(3):
        try:
            with connect() as conn:
                with conn.cursor() as cur:
                    cur.execute(sql, row)
                conn.commit()
            return True, "saved"
        except Exception as exc:
            last = f"{type(exc).__name__}: {exc}"
            if attempt < 2:
                time.sleep(0.4 * (attempt + 1))
    return False, last


def stats() -> dict:
    if not available():
        return {"connected": False, "reason": f"{ENV_VAR} not set"
                if not dsn() else "psycopg2 missing"}
    try:
        with connect() as conn, conn.cursor() as cur:
            cur.execute("SELECT count(*), avg(iou), "
                        "count(*) FILTER (WHERE verdict='PASS') "
                        "FROM cadgen_parts;")
            n, avg, npass = cur.fetchone()
            cur.execute("SELECT strategy, count(*) FROM cadgen_parts "
                        "GROUP BY strategy ORDER BY 2 DESC;")
            by_strategy = {k or "unknown": v for k, v in cur.fetchall()}
        return {"connected": True, "parts": n or 0,
                "mean_iou": round(float(avg), 4) if avg else None,
                "pass": npass or 0, "by_strategy": by_strategy}
    except Exception as exc:
        return {"connected": False, "reason": f"{type(exc).__name__}: {exc}"}


def recent(limit: int = 200) -> list[dict]:
    if not available():
        return []
    try:
        with connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT part_id, verdict, iou, confidence, strategy, "
                "base_axis, feature_count, updated_at "
                "FROM cadgen_parts ORDER BY updated_at DESC LIMIT %s;",
                (limit,))
            cols = [c[0] for c in cur.description]
            return [dict(zip(cols, r)) for r in cur.fetchall()]
    except Exception:
        return []
