ALTER TABLE lab_cache_invalidations ADD COLUMN origin_run_id uuid REFERENCES lab_runs (run_id) ON DELETE SET NULL;
CREATE INDEX lab_cache_invalidation_run ON lab_cache_invalidations (origin_run_id, sequence) WHERE origin_run_id IS NOT NULL;

CREATE OR REPLACE FUNCTION lab_cache_invalidate(target text, cause text, action_key uuid DEFAULT NULL)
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