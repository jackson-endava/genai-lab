INSERT INTO lab_knowledge_settings (scope, chunk_mode) VALUES ('local', 'hierarchical');
INSERT INTO lab_cache_scope (scope, instance_id) VALUES ('local', gen_random_uuid());

WITH defaults (name, version_id, content) AS (VALUES
    ('chat', gen_random_uuid(),
     '{"template":"","owner":"lab","change_note":"Preserve ordinary chat with no extra system message."}'::jsonb),
    ('document-selection', gen_random_uuid(),
     '{"template":"Choose the excerpt that directly answers the question.","owner":"lab","change_note":"Preserve the local excerpt selection instruction."}'::jsonb)
), prompts AS (
    INSERT INTO lab_prompts (name, active_version_id)
    SELECT name, version_id FROM defaults
    RETURNING name, active_version_id
)
INSERT INTO lab_prompt_versions (version_id, name, version, content, state, has_served)
SELECT prompts.active_version_id, prompts.name, 1, defaults.content, 'active', true
FROM prompts JOIN defaults USING (name);

WITH datasets AS (
    INSERT INTO lab_evaluation_datasets (dataset_version_id, name, version, route, description, fixture_sha256, cases)
    VALUES
        (gen_random_uuid(), 'bedrock-chat', 1, 'chat',
         'Labeled local AWS chat fixture; no uploaded documents are used.', NULL, $cases$
         [
             {
                 "key": "bedrock-provider",
                 "question": "Which cloud provider operates Amazon Bedrock?",
                 "expected": "answer",
                 "required_phrases": ["AWS"],
                 "forbidden_phrases": ["Microsoft Azure", "Google Cloud"],
                 "reference_answer": "Amazon Web Services (AWS) operates Amazon Bedrock.",
                 "tags": ["aws", "bedrock"]
             },
             {
                 "key": "aws-full-name",
                 "question": "What does the acronym AWS stand for?",
                 "expected": "answer",
                 "required_phrases": ["Amazon Web Services"],
                 "reference_answer": "AWS stands for Amazon Web Services.",
                 "tags": ["aws", "acronym"]
             }
         ]$cases$::jsonb),
        (gen_random_uuid(), 'bedrock-rag', 1, 'document-selection',
         'Labeled questions scoped to an indexed copy of the bundled Bedrock study note.',
         '05911ff999a4b74130df8ac134c93889932b9731134ac784c276b6af699a19f6', $cases$
         [
             {
                 "key": "knowledge-bases-vectors",
                 "question": "How do Amazon Bedrock Knowledge Bases use a vector store?",
                 "expected": "cited",
                 "required_phrases": ["embeddings", "vector store"],
                 "forbidden_phrases": ["does not need embeddings"],
                 "reference_answer": "Amazon Bedrock Knowledge Bases use a vector store to index and retrieve document embeddings.",
                 "tags": ["bedrock", "retrieval"]
             },
             {
                 "key": "knowledge-bases-price-unknown",
                 "question": "What is the monthly subscription price for Amazon Bedrock Knowledge Bases in New Zealand dollars?",
                 "expected": "abstained",
                 "tags": ["bedrock", "missing-evidence"]
             }
         ]$cases$::jsonb)
    RETURNING route, dataset_version_id
)
INSERT INTO lab_evaluation_defaults (route, dataset_version_id)
SELECT route, dataset_version_id FROM datasets;

WITH policy AS (
    INSERT INTO lab_policy_versions (note, rules) VALUES ('Initial permissive local policy', '[]') RETURNING version_id
)
INSERT INTO lab_policy_active (version_id, revision) SELECT version_id, 1 FROM policy;

SELECT lab_cache_invalidate('policy:active', 'policy_registry_initialized');