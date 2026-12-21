CREATE TABLE lab_prompts (
    name text PRIMARY KEY CHECK (name IN ('chat', 'document-selection')),
    scope text NOT NULL DEFAULT 'local' CHECK (scope = 'local'),
    active_version_id uuid,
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

CREATE UNIQUE INDEX lab_prompt_one_active_version ON lab_prompt_versions (name) WHERE state = 'active';

INSERT INTO lab_prompts (name) VALUES ('chat'), ('document-selection');

INSERT INTO lab_prompt_versions (version_id, name, version, content, state, has_served) VALUES
    (gen_random_uuid(), 'chat', 1,
     '{"template":"","owner":"lab","change_note":"Preserve ordinary chat with no extra system message."}', 'active', true),
    (gen_random_uuid(), 'document-selection', 1,
     '{"template":"Choose the excerpt that directly answers the question.","owner":"lab","change_note":"Preserve the local excerpt selection instruction."}', 'active', true);

UPDATE lab_prompts p SET active_version_id = v.version_id FROM lab_prompt_versions v WHERE v.name = p.name;
ALTER TABLE lab_prompts ALTER COLUMN active_version_id SET NOT NULL;
ALTER TABLE lab_prompts ADD FOREIGN KEY (name, active_version_id) REFERENCES lab_prompt_versions (name, version_id);

CREATE TABLE lab_prompt_events (
    sequence bigint GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    event_id uuid NOT NULL UNIQUE,
    request_key uuid NOT NULL UNIQUE,
    fingerprint text NOT NULL,
    name text NOT NULL,
    version_id uuid NOT NULL,
    payload jsonb NOT NULL,
    FOREIGN KEY (name, version_id) REFERENCES lab_prompt_versions (name, version_id)
);

CREATE INDEX lab_prompt_event_history ON lab_prompt_events (name, sequence DESC);
CREATE INDEX lab_prompt_comparison_outbox ON lab_prompt_events (sequence) WHERE payload->>'evaluation' IS NOT NULL;