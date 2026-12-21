ALTER TABLE lab_runs DROP CONSTRAINT lab_runs_kind_check;
ALTER TABLE lab_runs ADD CONSTRAINT lab_runs_kind_check
    CHECK (kind IN ('chat', 'document_sync', 'training')) NOT VALID;