ALTER TABLE lab_knowledge_settings ADD COLUMN inbox_paused boolean NOT NULL DEFAULT false;

CREATE TABLE lab_document_purges (
    run_id uuid PRIMARY KEY REFERENCES lab_document_jobs (run_id),
    cleanup jsonb
);