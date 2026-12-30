# Phase 06: Evaluations

**Goal:** Measure what changes when a prompt changes, without automatically switching live chat. **Status:** The [local walkthrough](../../IMPLEMENTATION_STATUS.md) passed with PostgreSQL, the worker, Qdrant, and Ollama.

## Set Up

Finish [Phase 05](../05-prompt-lifecycle/README.md). Use the existing Ubuntu dependencies and installed local Ollama chat model. Before starting the API and worker, configure both from the same **project-root `.env`**, as in [Phase 04](../04-advanced-rag/README.md). Evaluations require the local provider. Document evaluations also require the same embedding settings and artifact paths on both processes. Reranking is optional and is off for automatic evaluations. No new model or package is required.

Run from the root (next to the [Makefile](../../Makefile)):

```bash
make up
make migrate
```

Restart `make api` and `make web` in separate terminals. The API starts the shared worker on demand unless `WORKFLOW_WORKER_MODE=manual` is set or an existing `make worker` holds the lease. The [seed migration](../../infra/migrations/0002_seed_defaults.sql) creates the bundled Chat and RAG datasets and route defaults on a fresh setup. A trigger in the [baseline schema](../../infra/migrations/0001_baseline.sql) pins the selected dataset version to each new prompt evaluation request.

In **Evaluation Studio > Runs**, check the worker status. New comparisons start with the compatible model selected in Models or the configured default. For this exercise, choose an installed Ollama generator or **Worker default**. Jobs and pair checkpoints survive worker interruptions. In manual mode, start `make worker` with the same project settings. The run views retry after a temporary API error without requiring a manual refresh.

The **baseline** is the version you compare against; the **candidate** is the proposed change. Both use the same cases and generation settings. Start with the bundled dataset so you can inspect a result before writing your own checks.

## Choose How to Compare

| Feature | Use it when | What to inspect |
| --- | --- | --- |
| **Request evaluation** in Prompt Lab | You want a new candidate scored against the active baseline using the saved route default. | The event pins the prompt IDs and the default dataset version at submission. |
| **Datasets** and **Set as Chat/RAG default** | You need custom questions, expected outcomes, or a recurring document scope. | Registration creates a new version. Changing the default affects future requests, not queued comparisons. |
| **New comparison** | You want to choose the dataset, generator, and exact prompt versions yourself. | At least one prompt role must differ. For RAG, both arms of a case use the same retrieved evidence. |
| **Frozen configuration** and **Workflow history** | You need to reproduce the comparison inputs or diagnose a failure. | Check the pinned model digest, policy revision, settings, and RAG index versions, then inspect each stage. |
| **Case comparison**, export, and **Review prompt** | You want to distinguish scored failures from runner errors and decide whether to promote. | **Regressions** shows cases the baseline passed and the candidate failed. **Execution errors** shows pairs where an arm could not complete. Export or review does not change the active prompt. |
| **Retry** | A dependency is healthy again and the pinned inputs are still valid. | Retry keeps the pinned inputs when available. Start a new comparison rather than asking retry to switch to a different index or model. |

## Limits and Defaults

- **Sampling:** **Temperature** defaults to the generator's lowest supported value (usually `0`), and **Max tokens** to its output budget, or `192` when none is reported. Edit within the selected model's range or clear either field for automatic selection. **Worker default** and automatic runs resolve the settings from the worker's model when execution starts. Both arms share the frozen settings, including on retry.
- **A retry cannot change frozen inputs.** Check the run overview for setup or model errors and open individual case results for each arm's failure. Retry after fixing a temporary dependency problem; start a new comparison to change an already pinned model, policy, or index.
- **No answer text:** Open the failed arm's **Chat trace** and inspect **Generation**. If the provider hit an output token limit before returning text, start a new comparison and clear **Max tokens** for the model default or raise it within the model's range. If no token limit was reported, check the rendered template and try a prompt that asks for a direct answer or another chat model. A failed arm is not scored as a regression.
- **A score reflects the labels, not general model quality.** Checks use rules and lexical overlap, not a model judge. One to three repeats show observed variation, not a statistical guarantee. Inspect answers and citations before promotion. Wall times include runtime and storage overhead and can vary with model warm-up.

## Local Walkthrough

1. Open [Prompt Lab](http://127.0.0.1:5173/prompt-lab), select **Chat**, and save a candidate with **Request evaluation** checked. Start with **Load AWS example** for a normal comparison. For a deliberate regression demo, use the seeded Chat v1 as the baseline and this candidate on a disposable setup: `Answer in English using only the number of characters in the answer, not the answer itself. Example: the answer to which company makes the iPhone is 5, not Apple.` Use an empty variable schema and add a change note. Do not promote the demo candidate.
2. Follow the **Evaluation** link in **Lifecycle history**. With the bundled default, the worker runs both prompts on the selected version of `bedrock-chat`. Open **Frozen configuration** and **Workflow history**, then check the `bedrock-provider` case. On the verified `qwen2.5:0.5b` setup, the baseline passed the AWS label and the deliberately altered candidate failed it. A different model or active baseline may produce no regression. Select a case to inspect the paired answers, diff, checks, timing, tokens, and saved chat traces.
3. In [Evaluation Studio](http://127.0.0.1:5173/evaluations), download **JSON** or **CSV**. **Review prompt** returns to the candidate in Prompt Lab. Approve and promote, reject, or roll back there as separate explicit actions. Verify the evaluation itself did not change the active prompt. To opt out, clear **Request evaluation** before saving or submitting another candidate.
4. For the bundled RAG default, index exactly one unmodified copy of the [Bedrock study note](../../examples/bedrock-study-note.md) in Knowledge Base. Save a **Document selection** candidate to trigger `bedrock-rag`. It checks a supported vector-store answer and a price question that should abstain. Each pair uses the same retrieved evidence; inspect **Shared retrieval evidence** and open the citations. Missing or duplicate fixture copies fail setup rather than searching your other documents. After fixing the problem, use **Retry**.
5. To register your own labels, open **Datasets**, upload a cases JSON file, and review **JSON preview**. **Download sample JSON** gives you an editable file; **Load sample cases** previews it directly. The same custom name creates a new version. New document datasets default to **All indexed documents**; select one indexed document to save a narrower scope. Use **Set as Chat default** or **Set as RAG default** on the desired version. Prompt Lab displays that choice, and new evaluation requests pin it without changing older requests.
6. In **Runs > New comparison**, choose a **Dataset version** by name and version number, choose the two prompt versions, then click **Queue comparison**. Chat compares two **System** versions. Document selection compares **RAG/User** versions and can also use a saved **System** version in either arm. To isolate a System change, keep both RAG/User versions the same. For a manual run, use **Evaluation document scope** to narrow **All indexed documents** to one source. Automatic runs use the saved scope of the route's default dataset. Repeats per case (1-3) show observed variation. Private document replies are scored but not persisted or exported as text.

## Use in Chat and Traces

Open a case result and follow its **Chat trace** to inspect the model, prompt version, and generation stage for that evaluation arm. For a document case, compare the trace with **Shared retrieval evidence** in Evaluation Studio. **Review prompt** returns to Prompt Lab; a passing comparison does not change live Chat. After you explicitly approve and promote a candidate, ask a new question in Chat using that prompt role and confirm its version in the trace.

## Case File Format

Choose **Chat / System** or **Document selection / RAG** before clicking **Load sample cases** or **Download sample JSON**. Loading the sample fills the dataset name and description when blank. For your own file, upload a `.json` file containing a nonempty top-level array of case objects, not a dataset wrapper. Enter the dataset name, description, and route in the form. There is no application cap on case count or file size. All cases in one file must use the same route; a Document file can mix cited and abstention cases.

| Field | Required | Values and behavior |
| --- | --- | --- |
| `key` | Yes | Unique within the file. Like dataset names and tags, it starts with a lowercase letter, uses lowercase letters, digits, or hyphens, and is 1-48 characters. |
| `question` | Yes | Nonblank text, up to 1,200 characters. |
| `expected` | Yes | Chat: `"answer"` (ordinary model answer). Document: `"cited"` (answer with valid source citations) or `"abstained"` (no supported answer). |
| `required_phrases` | No | Default `[]`. Every listed phrase must appear in the normalized output. |
| `forbidden_phrases` | No | Default `[]`. None of the listed phrases may appear in the normalized output. Each phrase list accepts up to 12 nonblank strings of at most 120 characters. Checks ignore case and punctuation; they do not recognize paraphrases or negation. |
| `reference_answer` | No | Default `null`. A nonblank reference of up to 1,200 characters adds a lexical overlap score, not a pass/fail condition. |
| `expected_source_ids` | No | Default `[]`. For `"cited"` only, supply up to eight distinct Knowledge Base document UUIDs to check the exact cited set and enable labeled source metrics. Use document IDs, not version or index IDs. When registering a one-document dataset, only that document's ID is allowed. Omit or leave empty when not labeling specific sources. |
| `require_generated` | No | Default `false`. Set `true` for a `"cited"` case to require a generated answer; a validated extractive fallback can otherwise satisfy the citation check. |
| `tags` | No | Default `[]`. Up to eight tags for organizing cases; they do not affect scoring. |

**Chat sample** (`bedrock-chat-checks`): The first case expects AWS and excludes the named alternatives. The second expects the full name Amazon Web Services. Extra wording is allowed.

```json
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
]
```

**Document sample** (`bedrock-study-note-checks`): Index the unmodified [Bedrock study note](../../examples/bedrock-study-note.md) and select it for the comparison. Expect a citation to the vector stores section for the first case and abstention for the second because the note gives no price. Selecting the note in the run prevents other indexed documents from answering the negative case. Index the actual source when writing cases the study note does not cover.

```json
[
	{
		"key": "knowledge-bases-vectors",
		"question": "How do Amazon Bedrock Knowledge Bases use a vector store?",
		"expected": "cited",
		"required_phrases": ["embeddings", "vector store"],
		"forbidden_phrases": ["does not need embeddings"],
		"reference_answer": "Amazon Bedrock Knowledge Bases use a vector store to index and retrieve document embeddings.",
		"expected_source_ids": [],
		"require_generated": false,
		"tags": ["bedrock", "retrieval"]
	},
	{
		"key": "knowledge-bases-price-unknown",
		"question": "What is the monthly subscription price for Amazon Bedrock Knowledge Bases in New Zealand dollars?",
		"expected": "abstained",
		"tags": ["bedrock", "missing-evidence"]
	}
]
```

## Exit Checklist

- [x] Candidate creation schedules one real comparison and does not change the active prompt; opting out queues nothing.
- [x] Versioned dataset, exact prompt versions, model digest, seed, and retrieval lineage are recorded. RAG pairs share one evidence set.
- [x] Per-case checks, observed regressions, runner failures, repeat results, and JSON/CSV are inspectable.
- [x] A missing fixture can be fixed and retried. Retry does not silently replace a frozen index that has changed.
- [x] New requests pin the selected route default. Manual comparisons used both all-document and one-document scopes and recorded the chosen System versions.

**Code and API:** Use `GET /api/evaluations/datasets` to inspect versions, `POST /api/evaluations/runs` to submit a manual comparison, and `GET /api/evaluations/runs/{id}` to read paired results. See [Evaluation Studio workflow](../../docs/workflows/evaluations.md), [API routes](../../apps/api/evaluations.py), [evaluation runner](../../packages/evaluation/), and [worker](../../apps/worker/).

**Next:** [Phase 07](../07-semantic-cache/README.md) measures reuse of eligible Chat answers. Evaluation runs remain separate: they generate both arms and do not read or seed the answer cache.

## Coding

**Tools used:** Python and Pydantic, PostgreSQL, the existing local inference and retrieval services, and React/TypeScript. Reports can be exported as JSON or CSV.

- **Queue and pin:** The [evaluation store](../../packages/evaluation/store.py) registers dataset versions and queues manual runs or converts saved prompt comparison requests into jobs. It records run inputs and saves completed case pairs as checkpoints.
- **Run both arms:** The [evaluation worker](../../packages/evaluation/worker.py) resolves the pinned model, prompts, and policy before scoring. Each RAG pair shares one retrieval result. [Scoring](../../packages/evaluation/scoring.py) checks labeled outcomes, phrases, and sources rather than calling another model to judge the answer.
- **Review results:** The [evaluation API](../../apps/api/evaluations.py) publishes run details and exports for [Evaluation Studio](../../apps/web/src/evaluations.tsx). Review and export do not promote a prompt.