CREATE TABLE lab_runs (
    run_id uuid PRIMARY KEY,
    trace_id uuid NOT NULL UNIQUE,
    request_id uuid NOT NULL UNIQUE,
    status text NOT NULL CHECK (status IN ('running', 'succeeded', 'failed', 'cancelled')),
    config_snapshot jsonb NOT NULL,
    started_at timestamptz NOT NULL,
    ended_at timestamptz,
    kind text NOT NULL DEFAULT 'chat' CHECK (kind IN ('chat', 'document_sync', 'training'))
);

CREATE TABLE lab_trace_events (
    sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id uuid NOT NULL REFERENCES lab_runs (run_id) ON DELETE CASCADE,
    payload jsonb NOT NULL
);

CREATE INDEX lab_trace_events_by_run ON lab_trace_events (run_id, sequence);
CREATE INDEX lab_cache_recent_traces ON lab_trace_events (sequence DESC)
WHERE payload->>'stage' = 'cache' AND payload->>'cache' IS NOT NULL;

CREATE TABLE lab_chat_replay_inputs (
    run_id uuid PRIMARY KEY REFERENCES lab_runs (run_id) ON DELETE CASCADE,
    input_verifier bytea NOT NULL CHECK (octet_length(input_verifier) = 32),
    replay_key uuid UNIQUE
);

CREATE TABLE lab_documents (
    document_id uuid PRIMARY KEY,
    scope text NOT NULL DEFAULT 'local' CHECK (scope = 'local'),
    source text NOT NULL CHECK (source IN ('upload', 'folder')),
    name text NOT NULL,
    state text NOT NULL CHECK (state IN ('ready', 'failed', 'deleted')),
    active_version_id uuid,
    deletion_reason text CHECK (deletion_reason IN ('requested', 'missing')),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    updated_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (scope, source, name),
    CHECK ((state = 'ready') = (active_version_id IS NOT NULL)),
    CHECK ((state = 'deleted') = (deletion_reason IS NOT NULL))
);

CREATE TABLE lab_document_versions (
    version_id uuid PRIMARY KEY,
    document_id uuid NOT NULL REFERENCES lab_documents (document_id),
    version integer NOT NULL CHECK (version > 0),
    sha256 text NOT NULL CHECK (sha256 ~ '^[0-9a-f]{64}$'),
    size_bytes integer NOT NULL CHECK (size_bytes >= 0),
    parser_version text NOT NULL,
    state text NOT NULL CHECK (state IN ('parsed', 'failed')),
    text_sha256 text CHECK (text_sha256 ~ '^[0-9a-f]{64}$'),
    text_characters integer CHECK (text_characters > 0),
    page_count integer CHECK (page_count > 0),
    problem jsonb,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (document_id, version),
    UNIQUE (document_id, version_id),
    CHECK ((state = 'parsed') = (text_sha256 IS NOT NULL AND text_characters IS NOT NULL)),
    CHECK ((state = 'failed') = (problem IS NOT NULL))
);

ALTER TABLE lab_documents ADD FOREIGN KEY (document_id, active_version_id)
    REFERENCES lab_document_versions (document_id, version_id);

CREATE TABLE lab_document_jobs (
    run_id uuid PRIMARY KEY REFERENCES lab_runs (run_id),
    position bigint GENERATED ALWAYS AS IDENTITY UNIQUE,
    operation text NOT NULL CHECK (operation IN ('upload', 'scan', 'delete', 'reindex', 'rechunk', 'flush')),
    idempotency_key uuid NOT NULL UNIQUE,
    input jsonb NOT NULL,
    retry_of uuid REFERENCES lab_document_jobs (run_id),
    processing_at timestamptz
);

CREATE TABLE lab_knowledge_settings (
    scope text PRIMARY KEY CHECK (scope = 'local'),
    chunk_mode text NOT NULL CHECK (chunk_mode IN ('fixed', 'semantic', 'hierarchical')),
    inbox_paused boolean NOT NULL DEFAULT false
);

CREATE TABLE lab_document_purges (
    run_id uuid PRIMARY KEY REFERENCES lab_document_jobs (run_id),
    cleanup jsonb
);

CREATE TABLE lab_retrieval_indexes (
    index_id uuid PRIMARY KEY,
    document_id uuid NOT NULL,
    version_id uuid NOT NULL,
    mode text NOT NULL CHECK (mode IN ('fixed', 'semantic', 'hierarchical')),
    chunker_version text NOT NULL,
    embedding_model text NOT NULL,
    embedding_digest text NOT NULL,
    dimension integer NOT NULL CHECK (dimension > 0),
    collection text NOT NULL,
    chunk_count integer NOT NULL CHECK (chunk_count > 0),
    parent_count integer NOT NULL CHECK (parent_count >= 0),
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    FOREIGN KEY (document_id, version_id) REFERENCES lab_document_versions (document_id, version_id),
    UNIQUE (version_id, mode, chunker_version, embedding_model, embedding_digest, dimension)
);

CREATE INDEX lab_retrieval_indexes_by_version ON lab_retrieval_indexes (version_id);

CREATE TABLE lab_retrieval_chunks (
    index_id uuid NOT NULL REFERENCES lab_retrieval_indexes (index_id) ON DELETE CASCADE,
    chunk_id uuid NOT NULL,
    parent_id uuid,
    is_parent boolean NOT NULL,
    text_sha256 text NOT NULL CHECK (text_sha256 ~ '^[0-9a-f]{64}$'),
    page integer CHECK (page > 0),
    section text,
    start_offset integer NOT NULL CHECK (start_offset >= 0),
    end_offset integer NOT NULL CHECK (end_offset > start_offset),
    token_estimate integer NOT NULL CHECK (token_estimate > 0),
    PRIMARY KEY (index_id, chunk_id),
    FOREIGN KEY (index_id, parent_id) REFERENCES lab_retrieval_chunks (index_id, chunk_id),
    CHECK (NOT is_parent OR parent_id IS NULL)
);

CREATE TABLE lab_prompts (
    name text PRIMARY KEY CHECK (name IN ('chat', 'document-selection')),
    scope text NOT NULL DEFAULT 'local' CHECK (scope = 'local'),
    active_version_id uuid NOT NULL,
    active_revision integer NOT NULL DEFAULT 1 CHECK (active_revision > 0)
);

CREATE TABLE lab_prompt_versions (
    version_id uuid PRIMARY KEY,
    name text NOT NULL REFERENCES lab_prompts (name),
    version integer NOT NULL CHECK (version > 0),
    content jsonb NOT NULL,
    state text NOT NULL CHECK (state IN ('draft', 'candidate', 'active', 'retired')),
    approved_revision integer CHECK (approved_revision > 0),
    has_served boolean NOT NULL DEFAULT false,
    created_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    UNIQUE (name, version),
    UNIQUE (name, version_id),
    CHECK (approved_revision IS NULL OR state = 'candidate'),
    CHECK (state <> 'active' OR has_served)
);

ALTER TABLE lab_prompts ADD FOREIGN KEY (name, active_version_id) REFERENCES lab_prompt_versions (name, version_id);

CREATE UNIQUE INDEX lab_prompt_one_active_version ON lab_prompt_versions (name) WHERE state = 'active';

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
    CONSTRAINT lab_evaluation_dataset_source_check
        CHECK (num_nonnulls(document_id, fixture_sha256) <= CASE WHEN route = 'document-selection' THEN 1 ELSE 0 END)
);

CREATE TABLE lab_evaluation_defaults (
    route text PRIMARY KEY REFERENCES lab_prompts (name),
    dataset_version_id uuid NOT NULL,
    FOREIGN KEY (route, dataset_version_id) REFERENCES lab_evaluation_datasets (route, dataset_version_id)
);

CREATE TABLE lab_prompt_events (
    sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_id uuid NOT NULL UNIQUE,
    request_key uuid NOT NULL UNIQUE,
    fingerprint text NOT NULL,
    name text NOT NULL,
    version_id uuid NOT NULL,
    payload jsonb NOT NULL,
    evaluation_dataset_version_id uuid,
    FOREIGN KEY (name, version_id) REFERENCES lab_prompt_versions (name, version_id),
    FOREIGN KEY (name, evaluation_dataset_version_id) REFERENCES lab_evaluation_datasets (route, dataset_version_id),
    CONSTRAINT lab_prompt_event_evaluation_dataset_check
        CHECK ((payload->>'evaluation' IS NOT NULL) = (evaluation_dataset_version_id IS NOT NULL))
);

CREATE INDEX lab_prompt_event_history ON lab_prompt_events (name, sequence DESC);
CREATE INDEX lab_prompt_comparison_outbox ON lab_prompt_events (sequence) WHERE payload->>'evaluation' IS NOT NULL;

CREATE FUNCTION lab_pin_evaluation_dataset() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    IF NEW.payload->>'evaluation' IS NOT NULL THEN
        SELECT dataset_version_id INTO STRICT NEW.evaluation_dataset_version_id
        FROM lab_evaluation_defaults WHERE route = NEW.name;
    END IF;
    RETURN NEW;
END;
$$;

CREATE TRIGGER lab_pin_evaluation_dataset BEFORE INSERT ON lab_prompt_events
FOR EACH ROW EXECUTE FUNCTION lab_pin_evaluation_dataset();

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
    CONSTRAINT lab_evaluation_distinct_prompts_check CHECK (
        baseline_version_id <> candidate_version_id OR (
            route = 'document-selection' AND
            COALESCE(settings->'system_prompts'->>'baseline_version_id', '') <>
            COALESCE(settings->'system_prompts'->>'candidate_version_id', '')
        )
    )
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

CREATE TABLE lab_cache_scope (
    scope text PRIMARY KEY CHECK (scope = 'local'),
    instance_id uuid NOT NULL UNIQUE
);

CREATE TABLE lab_cache_revisions (
    namespace text PRIMARY KEY,
    revision bigint NOT NULL CHECK (revision > 0)
);

CREATE TABLE lab_cache_invalidations (
    sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    namespace text NOT NULL,
    revision bigint NOT NULL,
    reason text NOT NULL,
    request_key uuid UNIQUE,
    occurred_at timestamptz NOT NULL DEFAULT clock_timestamp(),
    hidden_at timestamptz,
    origin_run_id uuid REFERENCES lab_runs (run_id) ON DELETE SET NULL,
    UNIQUE (namespace, revision)
);

CREATE INDEX lab_cache_invalidation_run ON lab_cache_invalidations (origin_run_id, sequence) WHERE origin_run_id IS NOT NULL;

CREATE FUNCTION lab_cache_invalidate(target text, cause text, action_key uuid DEFAULT NULL)
RETURNS lab_cache_invalidations LANGUAGE plpgsql AS $$
DECLARE
    next_revision bigint;
    event lab_cache_invalidations;
BEGIN
    INSERT INTO lab_cache_revisions (namespace, revision) VALUES (target, 1)
      ON CONFLICT (namespace) DO UPDATE SET revision = lab_cache_revisions.revision + 1
      RETURNING revision INTO next_revision;
        INSERT INTO lab_cache_invalidations (namespace, revision, reason, request_key, origin_run_id)
                VALUES (target, next_revision, cause, action_key, NULLIF(current_setting('genai.workflow_run_id', true), '')::uuid)
                RETURNING * INTO event;
    RETURN event;
END;
$$;

CREATE FUNCTION lab_cache_document_changed() RETURNS trigger LANGUAGE plpgsql AS $$
DECLARE
    affected lab_documents;
    cause text;
BEGIN
    IF TG_OP = 'UPDATE' THEN
        IF OLD.active_version_id IS NOT DISTINCT FROM NEW.active_version_id THEN
            RETURN NULL;
        END IF;
        affected := NEW;
        cause := CASE WHEN NEW.active_version_id IS NULL THEN 'source_retired' ELSE 'source_activated' END;
    ELSIF TG_OP = 'INSERT' THEN
        IF NEW.active_version_id IS NULL THEN
            RETURN NULL;
        END IF;
        affected := NEW;
        cause := 'source_activated';
    ELSE
        IF OLD.active_version_id IS NULL THEN
            RETURN NULL;
        END IF;
        affected := OLD;
        cause := 'source_retired';
    END IF;
    PERFORM lab_cache_invalidate('rag:all', cause);
    PERFORM lab_cache_invalidate('rag:source:' || affected.source, cause);
    PERFORM lab_cache_invalidate('rag:document:' || affected.document_id::text, cause);
    RETURN NULL;
END;
$$;

CREATE TRIGGER lab_cache_document_revision AFTER INSERT OR UPDATE OF active_version_id OR DELETE ON lab_documents
FOR EACH ROW EXECUTE FUNCTION lab_cache_document_changed();

CREATE FUNCTION lab_cache_prompt_changed() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM lab_cache_invalidate('prompt:' || NEW.name, 'prompt_activated');
    RETURN NULL;
END;
$$;

CREATE TRIGGER lab_cache_prompt_revision AFTER UPDATE OF active_revision ON lab_prompts
FOR EACH ROW WHEN (OLD.active_revision IS DISTINCT FROM NEW.active_revision) EXECUTE FUNCTION lab_cache_prompt_changed();

CREATE FUNCTION lab_cache_layout_changed() RETURNS trigger LANGUAGE plpgsql AS $$
BEGIN
    PERFORM lab_cache_invalidate('rag:default-layout', 'default_layout_changed');
    RETURN NULL;
END;
$$;

CREATE TRIGGER lab_cache_layout_revision AFTER UPDATE OF chunk_mode ON lab_knowledge_settings
FOR EACH ROW WHEN (OLD.chunk_mode IS DISTINCT FROM NEW.chunk_mode) EXECUTE FUNCTION lab_cache_layout_changed();

CREATE TABLE lab_training_jobs (
    run_id uuid PRIMARY KEY REFERENCES lab_runs (run_id),
    position bigint GENERATED ALWAYS AS IDENTITY UNIQUE,
    request_key uuid NOT NULL UNIQUE,
    input jsonb NOT NULL,
    dataset_bytes bytea,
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
    approved_at timestamptz,
    deleted_at timestamptz,
    imported_at timestamptz CHECK (imported_at IS NULL OR approved_at IS NOT NULL),
    UNIQUE (kind, version)
);

CREATE TABLE lab_training_worker (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    updated_at timestamptz NOT NULL,
    backend jsonb NOT NULL
);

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

CREATE TABLE lab_workflow_worker (
    singleton boolean PRIMARY KEY DEFAULT true CHECK (singleton),
    lease_pid integer NOT NULL CHECK (lease_pid > 0),
    seen_at timestamptz NOT NULL,
    evaluations_configured boolean NOT NULL
);