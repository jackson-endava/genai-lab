CREATE TABLE lab_evaluation_datasets (
    dataset_version_id uuid PRIMARY KEY,
    name text NOT NULL,
    version integer NOT NULL CHECK (version > 0),
    route text NOT NULL REFERENCES lab_prompts (name),
    description text NOT NULL,
    document_id uuid,
    fixture_sha256 text CHECK (fixture_sha256 ~ '^[0-9a-f]{64}$'),
    cases jsonb NOT NULL,
    request_key uuid UNIQUE,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (name, version),
    UNIQUE (route, dataset_version_id),
    CHECK (num_nonnulls(document_id, fixture_sha256) = CASE WHEN route = 'document-selection' THEN 1 ELSE 0 END)
);

CREATE TABLE lab_evaluation_runs (
    run_id uuid PRIMARY KEY,
    route text NOT NULL REFERENCES lab_prompts (name),
    dataset_version_id uuid NOT NULL,
    baseline_version_id uuid NOT NULL,
    candidate_version_id uuid NOT NULL,
    settings jsonb NOT NULL,
    trigger text NOT NULL CHECK (trigger IN ('candidate', 'manual', 'retry')),
    event_id uuid UNIQUE REFERENCES lab_prompt_events (event_id),
    retry_of uuid REFERENCES lab_evaluation_runs (run_id),
    request_key uuid UNIQUE,
    status text NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'succeeded', 'failed')),
    snapshot jsonb,
    problem jsonb,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    started_at timestamptz,
    ended_at timestamptz,
    FOREIGN KEY (route, dataset_version_id) REFERENCES lab_evaluation_datasets (route, dataset_version_id),
    FOREIGN KEY (route, baseline_version_id) REFERENCES lab_prompt_versions (name, version_id),
    FOREIGN KEY (route, candidate_version_id) REFERENCES lab_prompt_versions (name, version_id),
    CHECK (baseline_version_id <> candidate_version_id)
);

CREATE INDEX lab_evaluations_pending ON lab_evaluation_runs (created_at, run_id) WHERE status IN ('queued', 'running');

CREATE TABLE lab_evaluation_pairs (
    run_id uuid NOT NULL REFERENCES lab_evaluation_runs (run_id),
    case_key text NOT NULL,
    repetition integer NOT NULL CHECK (repetition BETWEEN 1 AND 3),
    baseline jsonb NOT NULL,
    candidate jsonb NOT NULL,
    change text NOT NULL CHECK (change IN ('regression', 'improvement', 'unchanged', 'error')),
    PRIMARY KEY (run_id, case_key, repetition)
);

CREATE TABLE lab_evaluation_events (
    sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES lab_evaluation_runs (run_id),
    stage text NOT NULL CHECK (stage IN ('queue', 'freeze', 'baseline', 'candidate', 'score', 'complete')),
    status text NOT NULL CHECK (status IN ('running', 'succeeded', 'failed', 'skipped', 'cancelled')),
    case_key text,
    repetition integer,
    reason text,
    timestamp timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE INDEX lab_evaluation_event_history ON lab_evaluation_events (run_id, sequence);