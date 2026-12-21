DELETE FROM lab_runs WHERE kind NOT IN ('chat', 'document_sync', 'training');
ALTER TABLE lab_runs VALIDATE CONSTRAINT lab_runs_kind_check;
DELETE FROM lab_migrations WHERE split_part(version, '_', 1) = '0011';

CREATE TEMP TABLE replaced_eval_datasets ON COMMIT DROP AS
SELECT dataset_version_id FROM lab_evaluation_datasets
WHERE request_key IS NULL AND (name, version) IN (('bedrock-chat', 1), ('bedrock-rag', 1));

WITH fixtures (name, route, description, fixture_sha256, cases) AS (VALUES
    ('bedrock-chat', 'chat', 'Labeled local AWS chat fixture; no uploaded documents are used.', NULL, $cases$
    [
        {"key":"bedrock-provider","question":"Which cloud provider operates Amazon Bedrock?","expected":"answer","required_phrases":["AWS"],"forbidden_phrases":["Microsoft Azure","Google Cloud"],"reference_answer":"Amazon Web Services (AWS) operates Amazon Bedrock.","tags":["aws","bedrock"]},
        {"key":"aws-full-name","question":"What does the acronym AWS stand for?","expected":"answer","required_phrases":["Amazon Web Services"],"reference_answer":"AWS stands for Amazon Web Services.","tags":["aws","acronym"]}
    ]$cases$::jsonb),
    ('bedrock-rag', 'document-selection', 'Labeled questions scoped to an indexed copy of the bundled Bedrock study note.', '05911ff999a4b74130df8ac134c93889932b9731134ac784c276b6af699a19f6', $cases$
    [
        {"key":"knowledge-bases-vectors","question":"How do Amazon Bedrock Knowledge Bases use a vector store?","expected":"cited","required_phrases":["embeddings","vector store"],"forbidden_phrases":["does not need embeddings"],"reference_answer":"Amazon Bedrock Knowledge Bases use a vector store to index and retrieve document embeddings.","tags":["bedrock","retrieval"]},
        {"key":"knowledge-bases-price-unknown","question":"What is the monthly subscription price for Amazon Bedrock Knowledge Bases in New Zealand dollars?","expected":"abstained","tags":["bedrock","missing-evidence"]}
    ]$cases$::jsonb)
), added AS (
    INSERT INTO lab_evaluation_datasets (dataset_version_id, name, version, route, description, fixture_sha256, cases)
    SELECT gen_random_uuid(), fixture.name,
        COALESCE((SELECT max(version) FROM lab_evaluation_datasets WHERE name = fixture.name), 0) + 1,
        fixture.route, fixture.description, fixture.fixture_sha256, fixture.cases
    FROM fixtures fixture
    RETURNING route, dataset_version_id
)
INSERT INTO lab_evaluation_defaults (route, dataset_version_id)
SELECT route, dataset_version_id FROM added
ON CONFLICT (route) DO UPDATE SET dataset_version_id = EXCLUDED.dataset_version_id
WHERE lab_evaluation_defaults.dataset_version_id IN (SELECT dataset_version_id FROM replaced_eval_datasets);

CREATE TEMP TABLE replaced_eval_runs ON COMMIT DROP AS
SELECT run_id FROM lab_evaluation_runs
WHERE dataset_version_id IN (SELECT dataset_version_id FROM replaced_eval_datasets);

DELETE FROM lab_evaluation_events WHERE run_id IN (SELECT run_id FROM replaced_eval_runs);
DELETE FROM lab_evaluation_pairs WHERE run_id IN (SELECT run_id FROM replaced_eval_runs);
DELETE FROM lab_evaluation_runs WHERE run_id IN (SELECT run_id FROM replaced_eval_runs);

UPDATE lab_prompt_events
SET payload = payload - 'evaluation', evaluation_dataset_version_id = NULL
WHERE evaluation_dataset_version_id IN (SELECT dataset_version_id FROM replaced_eval_datasets);

DELETE FROM lab_evaluation_datasets
WHERE dataset_version_id IN (SELECT dataset_version_id FROM replaced_eval_datasets);