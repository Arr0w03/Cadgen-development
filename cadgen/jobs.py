"""
jobs.py
====================================================================
Background work, so an HTTP request never waits on a mesh.

A full analyse takes 5-20 seconds; per-feature validation adds another
15. Doing that inside a request ties up a worker and times out through
any proxy. Jobs are submitted, run on a small pool, and report progress
by stage.

State lives in two places on purpose:

  memory   - live progress, updated many times a second, never worth a
             database round trip
  Postgres - the record: queued/running/done/failed, the result, the
             error. Survives a restart and is queryable.

The pool is deliberately small. This work is CPU-bound; more threads
than cores would only add contention and make every job slower.
"""

from __future__ import annotations

import json
import os
import threading
import time
import traceback
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import db
from .schema import STAGES


DEFAULT_WORKERS = int(os.environ.get("CADGEN_WORKERS", 4))
_POOL = ThreadPoolExecutor(max_workers=DEFAULT_WORKERS, thread_name_prefix="cadgen-job")
_LIVE: dict[str, dict] = {}
_CANCELLED_JOBS: set[str] = set()
_LOCK = threading.Lock()
_MAX_LIVE = 200


def new_id(prefix: str = "job") -> str:
    return f"{prefix}_{uuid.uuid4().hex[:12]}"


def cancel_all() -> int:
    """Stop all running and queued jobs, purge the thread pool, and start fresh."""
    global _POOL
    count = 0
    with _LOCK:
        for jid, rec in _LIVE.items():
            st = rec.get("state")
            if st in ("queued", "running"):
                rec["state"] = "cancelled"
                rec["error"] = "Session restarted / cancelled by user"
                _CANCELLED_JOBS.add(jid)
                count += 1

    try:
        _POOL.shutdown(wait=False, cancel_futures=True)
    except Exception:
        pass
    _POOL = ThreadPoolExecutor(max_workers=DEFAULT_WORKERS, thread_name_prefix="cadgen-job")

    if db.available():
        try:
            with db.connect() as conn, conn.cursor() as cur:
                cur.execute(
                    "UPDATE cadgen_jobs SET state = 'cancelled', error = 'Session restarted' "
                    "WHERE state IN ('queued', 'running');"
                )
                conn.commit()
        except Exception:
            pass
    return count


# --------------------------------------------------------------------
# state
# --------------------------------------------------------------------

def _remember(job_id: str, **fields):
    with _LOCK:
        rec = _LIVE.setdefault(job_id, {"job_id": job_id})
        rec.update(fields)
        rec["updated_at"] = time.time()
        if len(_LIVE) > _MAX_LIVE:
            done = [k for k, v in _LIVE.items()
                    if v.get("state") in ("done", "failed")]
            for k in sorted(done, key=lambda k: _LIVE[k]["updated_at"])[:50]:
                _LIVE.pop(k, None)
        return dict(rec)


def get(job_id: str) -> dict | None:
    with _LOCK:
        rec = _LIVE.get(job_id)
        if rec:
            return dict(rec)
    if not db.available():
        return None
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT job_id, kind, state, stage, progress, result, error,"
                " model_id, project_id FROM cadgen_jobs WHERE job_id = %s;",
                (job_id,))
            row = cur.fetchone()
            if not row:
                return None
            cols = ["job_id", "kind", "state", "stage", "progress", "result",
                    "error", "model_id", "project_id"]
            return dict(zip(cols, row))
    except Exception:
        return None


def recent(limit: int = 50) -> list[dict]:
    if not db.available():
        with _LOCK:
            return sorted(_LIVE.values(),
                          key=lambda r: -r.get("updated_at", 0))[:limit]
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "SELECT job_id, kind, state, stage, progress, model_id, error,"
                " created_at FROM cadgen_jobs ORDER BY created_at DESC"
                " LIMIT %s;", (limit,))
            cols = [c[0] for c in cur.description]
            rows = [dict(zip(cols, r)) for r in cur.fetchall()]
        # live progress beats the last persisted snapshot
        with _LOCK:
            for r in rows:
                live = _LIVE.get(r["job_id"])
                if live:
                    r.update({k: live[k] for k in
                              ("state", "stage", "progress") if k in live})
        return rows
    except Exception:
        return []


def _persist(job_id, **fields):
    if not db.available():
        return
    sets, vals = [], []
    for k, v in fields.items():
        sets.append(f"{k} = %s")
        vals.append(json.dumps(v) if k == "result" else v)
    if not sets:
        return
    sets.append("updated_at = now()")
    vals.append(job_id)
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                f"UPDATE cadgen_jobs SET {', '.join(sets)} WHERE job_id = %s;",
                vals)
            conn.commit()
    except Exception:
        pass          # a job must not fail because bookkeeping failed


def _insert(job_id, kind, project_id=None, model_id=None):
    if not db.available():
        return
    try:
        with db.connect() as conn, conn.cursor() as cur:
            cur.execute(
                "INSERT INTO cadgen_jobs (job_id, kind, project_id, model_id,"
                " state, stage, progress) VALUES (%s,%s,%s,%s,'queued',%s,0)"
                " ON CONFLICT (job_id) DO NOTHING;",
                (job_id, kind, project_id, model_id, STAGES[0]))
            conn.commit()
    except Exception:
        pass


# --------------------------------------------------------------------
# progress handle handed to the worker
# --------------------------------------------------------------------

class Progress:
    """What a job function uses to report where it has got to."""

    def __init__(self, job_id: str):
        self.job_id = job_id
        self._last_persist = 0.0

    def is_cancelled(self) -> bool:
        with _LOCK:
            if self.job_id in _CANCELLED_JOBS:
                return True
            rec = _LIVE.get(self.job_id)
            return bool(rec and rec.get("state") == "cancelled")

    def stage(self, name: str, extra: str = ""):
        if self.is_cancelled():
            raise InterruptedError(f"Job {self.job_id} cancelled by session restart")
        try:
            frac = (STAGES.index(name) + 1) / len(STAGES)
        except ValueError:
            frac = None
        fields = {"stage": name, "note": extra}
        if frac is not None:
            fields["progress"] = round(frac, 3)
        _remember(self.job_id, **fields)

        # persist at most a few times a second: the live view is memory,
        # the database only needs the milestones
        now = time.time()
        if now - self._last_persist > 0.4:
            self._last_persist = now
            p = {"stage": name}
            if frac is not None:
                p["progress"] = round(frac, 3)
            _persist(self.job_id, **p)


# --------------------------------------------------------------------
# submission
# --------------------------------------------------------------------

def submit(kind: str, fn, *args, track_project_id=None, track_model_id=None,
           **kwargs) -> str:
    """Queue `fn(progress, *args, **kwargs)` and return its job id.

    The tracking ids are named apart from anything the job itself takes.
    They used to be `project_id` / `model_id`, which this function
    swallowed for its own bookkeeping - so the job never received them,
    minted its own model id, and the caller was handed an id that no
    row ever used. Anything the job needs goes through **kwargs
    untouched.
    """
    job_id = new_id()
    _remember(job_id, kind=kind, state="queued", stage=STAGES[0],
              progress=0.0, model_id=track_model_id,
              project_id=track_project_id)
    _insert(job_id, kind, track_project_id, track_model_id)

    def _run():
        with _LOCK:
            if job_id in _CANCELLED_JOBS or _LIVE.get(job_id, {}).get("state") == "cancelled":
                return
        _remember(job_id, state="running")
        _persist(job_id, state="running")
        prog = Progress(job_id)
        try:
            result = fn(prog, *args, **kwargs)
            with _LOCK:
                if job_id in _CANCELLED_JOBS or _LIVE.get(job_id, {}).get("state") == "cancelled":
                    return
            _remember(job_id, state="done", progress=1.0,
                      stage=STAGES[-1], result=result)
            _persist(job_id, state="done", progress=1.0,
                      stage=STAGES[-1], result=result)
        except InterruptedError:
            _remember(job_id, state="cancelled", error="Session restarted")
            _persist(job_id, state="cancelled", error="Session restarted")
        except Exception as exc:
            with _LOCK:
                if job_id in _CANCELLED_JOBS or _LIVE.get(job_id, {}).get("state") == "cancelled":
                    return
            msg = f"{type(exc).__name__}: {exc}"
            _remember(job_id, state="failed", error=msg,
                      traceback=traceback.format_exc())
            _persist(job_id, state="failed", error=msg)

    _POOL.submit(_run)
    return job_id


def pool_status() -> dict:
    with _LOCK:
        states: dict[str, int] = {}
        for r in _LIVE.values():
            states[r.get("state", "?")] = states.get(r.get("state", "?"), 0) + 1
    return {"workers": _POOL._max_workers, "tracked": len(_LIVE),
            "states": states}
