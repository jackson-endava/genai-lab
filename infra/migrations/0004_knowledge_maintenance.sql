ALTER TABLE lab_document_jobs DROP CONSTRAINT lab_document_jobs_operation_check;
ALTER TABLE lab_document_jobs ADD CHECK (operation IN ('upload', 'scan', 'delete', 'reindex', 'rechunk', 'flush'));

CREATE TABLE lab_knowledge_settings (
    scope text PRIMARY KEY CHECK (scope = 'local'),
    chunk_mode text NOT NULL CHECK (chunk_mode IN ('fixed', 'semantic', 'hierarchical'))
);

INSERT INTO lab_knowledge_settings (scope, chunk_mode) VALUES ('local', 'hierarchical');

ALTER TABLE lab_retrieval_chunks DROP CONSTRAINT lab_retrieval_chunks_index_id_fkey;
ALTER TABLE lab_retrieval_chunks ADD FOREIGN KEY (index_id) REFERENCES lab_retrieval_indexes (index_id) ON DELETE CASCADE;