ALTER TABLE lab_document_jobs DROP CONSTRAINT lab_document_jobs_operation_check;
ALTER TABLE lab_document_jobs ADD CHECK (operation IN ('upload', 'scan', 'delete', 'reindex'));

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
    index_id uuid NOT NULL REFERENCES lab_retrieval_indexes (index_id),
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