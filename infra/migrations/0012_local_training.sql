ALTER TABLE lab_runs DROP CONSTRAINT lab_runs_kind_check;
ALTER TABLE lab_runs ADD CONSTRAINT lab_runs_kind_check
    CHECK (kind IN ('chat', 'document_sync', 'training')) NOT VALID;

CREATE TABLE lab_training_jobs (
    run_id uuid PRIMARY KEY REFERENCES lab_runs (run_id),
    position bigint GENERATED ALWAYS AS IDENTITY UNIQUE,
    request_key uuid NOT NULL UNIQUE,
    input jsonb NOT NULL,
    dataset_bytes bytea NOT NULL,
    claimed_at timestamptz,
    comparison jsonb,
    problem jsonb
);

CREATE TABLE lab_training_artifacts (
    artifact_id uuid PRIMARY KEY,
    training_run_id uuid NOT NULL UNIQUE REFERENCES lab_training_jobs (run_id),
    kind text NOT NULL CHECK (kind IN ('classifier', 'adapter')),
    version integer NOT NULL CHECK (version > 0),
    payload jsonb NOT NULL,
    UNIQUE (kind, version)
);

CREATE TABLE lab_training_worker (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    updated_at timestamptz NOT NULL,
    backend jsonb NOT NULL
);