"""
schema.py
====================================================================
Project / model / feature / reconstruction / validation / job tables.

Jobs live in Postgres rather than Redis. Redis would mean another
service to run, secure and keep alive, and it buys nothing here: the
queue is low-volume and the durability of a real table is worth more
than the throughput. A job survives a server restart, and its history
is queryable with the same tools as everything else.

All ids are text so a caller can use a uuid, a slug, or a filename
without the schema caring.
"""

SCHEMA = """
CREATE TABLE IF NOT EXISTS cadgen_projects (
    project_id   TEXT PRIMARY KEY,
    name         TEXT NOT NULL,
    notes        TEXT,
    created_at   TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS cadgen_models (
    model_id       TEXT PRIMARY KEY,
    project_id     TEXT REFERENCES cadgen_projects(project_id) ON DELETE CASCADE,
    filename       TEXT,
    stored_path    TEXT,
    format         TEXT DEFAULT 'stl',
    units          TEXT DEFAULT 'mm',
    triangle_count INTEGER,
    bbox_x         DOUBLE PRECISION,
    bbox_y         DOUBLE PRECISION,
    bbox_z         DOUBLE PRECISION,
    volume_mm3     DOUBLE PRECISION,
    area_mm2       DOUBLE PRECISION,
    watertight     BOOLEAN,
    created_at     TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS cadgen_models_project_idx
    ON cadgen_models (project_id);

CREATE TABLE IF NOT EXISTS cadgen_reconstructions (
    reconstruction_id TEXT PRIMARY KEY,
    model_id          TEXT REFERENCES cadgen_models(model_id) ON DELETE CASCADE,
    target_cad        TEXT DEFAULT 'inventor',
    strategy          TEXT,
    base_axis         TEXT,
    cad_ir            JSONB,
    generated_code    TEXT,
    iou               DOUBLE PRECISION,
    verdict           TEXT,
    confidence        DOUBLE PRECISION,
    status            TEXT DEFAULT 'complete',
    created_at        TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS cadgen_recon_model_idx
    ON cadgen_reconstructions (model_id);

CREATE TABLE IF NOT EXISTS cadgen_features (
    feature_id        TEXT PRIMARY KEY,
    reconstruction_id TEXT REFERENCES cadgen_reconstructions(reconstruction_id)
                      ON DELETE CASCADE,
    model_id          TEXT,
    group_name        TEXT,
    idx               INTEGER,
    kind              TEXT,
    params            JSONB,
    confidence        DOUBLE PRECISION,
    status            TEXT,
    deviation         DOUBLE PRECISION,
    created_at        TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS cadgen_features_recon_idx
    ON cadgen_features (reconstruction_id);
CREATE INDEX IF NOT EXISTS cadgen_features_status_idx
    ON cadgen_features (status);

CREATE TABLE IF NOT EXISTS cadgen_validations (
    validation_id     TEXT PRIMARY KEY,
    reconstruction_id TEXT REFERENCES cadgen_reconstructions(reconstruction_id)
                      ON DELETE CASCADE,
    iou               DOUBLE PRECISION,
    missing_fraction  DOUBLE PRECISION,
    excess_fraction   DOUBLE PRECISION,
    mesh_volume       DOUBLE PRECISION,
    recon_volume      DOUBLE PRECISION,
    volume_error_pct  DOUBLE PRECISION,
    features_passed   INTEGER,
    features_failed   INTEGER,
    metrics           JSONB,
    records           JSONB,
    status            TEXT,
    created_at        TIMESTAMPTZ DEFAULT now()
);

CREATE TABLE IF NOT EXISTS cadgen_jobs (
    job_id      TEXT PRIMARY KEY,
    kind        TEXT NOT NULL,
    project_id  TEXT,
    model_id    TEXT,
    state       TEXT NOT NULL DEFAULT 'queued',
    stage       TEXT,
    progress    DOUBLE PRECISION DEFAULT 0,
    result      JSONB,
    error       TEXT,
    created_at  TIMESTAMPTZ DEFAULT now(),
    updated_at  TIMESTAMPTZ DEFAULT now()
);
CREATE INDEX IF NOT EXISTS cadgen_jobs_state_idx ON cadgen_jobs (state);
CREATE INDEX IF NOT EXISTS cadgen_jobs_model_idx ON cadgen_jobs (model_id);
"""

#: the pipeline stages a caller can expect to see, in order
STAGES = [
    "uploaded",
    "mesh_validated",
    "geometry_analyzed",
    "features_detected",
    "cad_ir_built",
    "cad_generated",
    "validated",
]
