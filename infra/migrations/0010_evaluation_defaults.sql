ALTER TABLE lab_evaluation_datasets DROP CONSTRAINT lab_evaluation_datasets_check;
ALTER TABLE lab_evaluation_datasets ADD CONSTRAINT lab_evaluation_dataset_source_check
    CHECK (num_nonnulls(document_id, fixture_sha256) <= CASE WHEN route = 'document-selection' THEN 1 ELSE 0 END);

CREATE TABLE lab_evaluation_defaults (
    route text PRIMARY KEY REFERENCES lab_prompts (name),
    dataset_version_id uuid NOT NULL,
    FOREIGN KEY (route, dataset_version_id) REFERENCES lab_evaluation_datasets (route, dataset_version_id)
);

INSERT INTO lab_evaluation_defaults (route, dataset_version_id)
SELECT route, dataset_version_id FROM lab_evaluation_datasets
WHERE (name, version) IN (('bedrock-chat', 1), ('bedrock-rag', 1));

ALTER TABLE lab_prompt_events ADD COLUMN evaluation_dataset_version_id uuid;
ALTER TABLE lab_prompt_events ADD FOREIGN KEY (name, evaluation_dataset_version_id)
    REFERENCES lab_evaluation_datasets (route, dataset_version_id);

UPDATE lab_prompt_events e SET evaluation_dataset_version_id = d.dataset_version_id
FROM lab_evaluation_defaults d WHERE e.name = d.route AND e.payload->>'evaluation' IS NOT NULL;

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

ALTER TABLE lab_prompt_events ADD CONSTRAINT lab_prompt_event_evaluation_dataset_check
    CHECK ((payload->>'evaluation' IS NOT NULL) = (evaluation_dataset_version_id IS NOT NULL));

ALTER TABLE lab_evaluation_runs DROP CONSTRAINT lab_evaluation_runs_check;
ALTER TABLE lab_evaluation_runs ADD CONSTRAINT lab_evaluation_distinct_prompts_check CHECK (
    baseline_version_id <> candidate_version_id OR (
        route = 'document-selection' AND
        COALESCE(settings->'system_prompts'->>'baseline_version_id', '') <>
        COALESCE(settings->'system_prompts'->>'candidate_version_id', '')
    )
);