ALTER TABLE lab_runs ADD COLUMN kind text NOT NULL DEFAULT 'chat'
    CHECK (kind IN ('chat', 'document_sync'));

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
    operation text NOT NULL CHECK (operation IN ('upload', 'scan', 'delete')),
    idempotency_key uuid NOT NULL UNIQUE,
    input jsonb NOT NULL,
    retry_of uuid REFERENCES lab_document_jobs (run_id),
    processing_at timestamptz
);