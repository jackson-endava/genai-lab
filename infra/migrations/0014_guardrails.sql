CREATE TABLE lab_policy_versions (
    version_id uuid PRIMARY KEY DEFAULT gen_random_uuid(),
    version integer GENERATED ALWAYS AS IDENTITY UNIQUE,
    note text NOT NULL,
    rules jsonb NOT NULL CHECK (jsonb_typeof(rules) = 'array'),
    request_key uuid UNIQUE,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE TABLE lab_policy_active (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    version_id uuid NOT NULL REFERENCES lab_policy_versions (version_id),
    revision bigint NOT NULL CHECK (revision > 0)
);

WITH seed AS (
    INSERT INTO lab_policy_versions (note, rules) VALUES ('Initial permissive local policy', '[]') RETURNING version_id
)
INSERT INTO lab_policy_active (version_id, revision) SELECT version_id, 1 FROM seed;

SELECT lab_cache_invalidate('policy:active', 'policy_registry_initialized');

CREATE TABLE lab_policy_comparisons (
    comparison_id uuid PRIMARY KEY,
    version_id uuid NOT NULL REFERENCES lab_policy_versions (version_id),
    baseline_revision bigint NOT NULL,
    request_key uuid NOT NULL UNIQUE,
    report jsonb NOT NULL,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp()
);

CREATE INDEX lab_policy_comparisons_history ON lab_policy_comparisons (version_id, created_at DESC);

CREATE TABLE lab_policy_activations (
    revision bigint PRIMARY KEY,
    version_id uuid NOT NULL REFERENCES lab_policy_versions (version_id),
    previous_version_id uuid NOT NULL REFERENCES lab_policy_versions (version_id),
    comparison_id uuid NOT NULL REFERENCES lab_policy_comparisons (comparison_id),
    request_key uuid NOT NULL UNIQUE,
    activated_at timestamptz NOT NULL DEFAULT clock_timestamp()
);