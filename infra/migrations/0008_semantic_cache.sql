CREATE TABLE lab_cache_scope (
    scope text PRIMARY KEY CHECK (scope = 'local'),
    instance_id uuid NOT NULL UNIQUE
);

INSERT INTO lab_cache_scope (scope, instance_id) VALUES ('local', gen_random_uuid());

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
    UNIQUE (namespace, revision)
);

CREATE FUNCTION lab_cache_invalidate(target text, cause text, action_key uuid DEFAULT NULL)
RETURNS lab_cache_invalidations LANGUAGE plpgsql AS $$
DECLARE
    next_revision bigint;
    event lab_cache_invalidations;
BEGIN
    INSERT INTO lab_cache_revisions (namespace, revision) VALUES (target, 1)
      ON CONFLICT (namespace) DO UPDATE SET revision = lab_cache_revisions.revision + 1
      RETURNING revision INTO next_revision;
    INSERT INTO lab_cache_invalidations (namespace, revision, reason, request_key)
      VALUES (target, next_revision, cause, action_key) RETURNING * INTO event;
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

CREATE INDEX lab_cache_recent_traces ON lab_trace_events (sequence DESC)
WHERE payload->>'stage' = 'cache' AND payload->>'cache' IS NOT NULL;