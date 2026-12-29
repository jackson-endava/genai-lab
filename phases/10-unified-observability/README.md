# Phase 10: Unified Observability

**Goal:** Run the whole workbench together and explain what changed across runs. **Status:** The core local integration gate is verified. See [evidence and limits](../../IMPLEMENTATION_STATUS.md#evidence).

## Set Up

Finish [Phase 09](../09-guardrails/README.md) and the earlier walkthroughs. Use an Ubuntu environment with the [Phase 01 prerequisites](../01-local-infrastructure/README.md#install-prerequisites), installed local Ollama generation and embedding models, a pulled reranker prepared in [Phase 04](../04-advanced-rag/README.md), and the [Phase 08 training environment](../08-fine-tuning/README.md). Use a fresh local lab for the update, deletion, and policy activation exercises. Run the commands from the project root, where the [Makefile](../../Makefile) lives.

To practice alongside an existing lab, use a separate Compose project and unused loopback ports. Point that API and worker at the same isolated store ports and use separate `DOCUMENT_DATA_DIR`, `DOCUMENT_WATCH_DIR`, and `TRAINING_DATA_DIR` paths. Use a separate `API_PORT` and matching web proxy as described in [Phase 02](../02-local-inference-and-ui/README.md#local-verification-and-notes). When finished, clean up only the resources you created for the exercise.

1. Run `make bootstrap`. Before starting the API and worker, set the following in the root `.env`, using your installed tags and local Ollama URL. Keep the generated database password private. Set `TRAINING_VENV` there if you use a custom path for the isolated environment.

	```dotenv
	MODEL_PROVIDER=local
	LOCAL_MODEL_NAME=qwen2.5:0.5b
	LOCAL_MODEL_BASE_URL=http://127.0.0.1:11434
	MODEL_DEVICE=cpu
	EMBEDDING_MODEL_NAME=all-minilm:22m
	EMBEDDING_MODEL_BASE_URL=http://127.0.0.1:11434
	RERANKER_MODEL_NAME=qwen2.5:0.5b
	CACHE_ENABLED=1
	TRAINING_DEVICE=cpu
	```

2. Run `make install-api install-web` if dependencies are not installed. Run `make up`, `make health`, and `make migrate`. Expect PostgreSQL, Qdrant, and Redis to report healthy and the configured Ollama tag to be available. The [migrations](../../infra/migrations/) add cache invalidation links, private replay verification, and the worker heartbeat without changing active policies or prompts.
3. In separate terminals, run `make api` and `make web` with the same project configuration. Open [Operations](http://127.0.0.1:5173/operations) and [Infrastructure](http://127.0.0.1:5173/operations/infrastructure). Expect API, generation, embeddings, and reranker readiness, on-demand document and evaluation work, and measured API CPU time and peak RSS. If using manual mode, also run `make worker` and check its readiness. Training starts on submission or explicit enable. No paid inference or cloud account is required.

## Operations Controls

| Action | Use it to | What to expect |
| --- | --- | --- |
| Filter by run kind or document, or open a run ID | Follow a source from update into indexes, cache invalidations, and evaluations. | Use matching version IDs and linked runs, not timestamp proximity. |
| Compare and export | Inspect stage timing, settings, and differences between runs of the same kind. | JSON, CSV, and OTLP expose recorded fields and spans, not private conversation or passage text. |
| **Replay this Chat run** | Repeat a completed, governed local request with the original input and verified configuration. | Replay creates a linked run without cache reuse. It refuses to substitute a newer policy or source. |
| **Simulate provider unavailable** | See failure and skipped stages without stopping the model service. | The intentional failure is scoped to the replay and sends no model request. |
| **Infrastructure** | Diagnose database, model, and worker readiness before retrying. | Measurements are scoped to the API process where reported; missing metrics are not zero. |
| **Reset lab data** | Start over on a disposable lab after saving anything you need. | Requires explicit confirmation and idle workers. It clears managed lab data, not the inbox originals or installed Ollama weights. |

## Limits and Defaults

- **Replay needs a successful, governed local Chat run.** Cache hits, pinned trials, previous replays, and older runs without input verification are excluded. Re-enter the exact original messages in order. Replay uses the recorded sampling settings without reading or writing cache entries. If the recorded inputs or versions no longer verify, it reports why rather than using the current replacements. Matching settings do not guarantee identical output.
- **Traces are not transcripts or whole-host telemetry.** Operations lists the latest 50 matching runs; use a run ID to open an older saved one. Exports omit conversation and passage text. CPU time and peak memory are measured for the API process, not the whole host or GPU. Local trace history does not require the optional collector.
- **Reset is permanent for managed lab data.** Use it only on a disposable lab, after stopping workers and saving anything you need. A normal `make down` preserves the volumes and is not a reset.

## Use in Chat and Traces

Start with a fresh, governed Chat request with **Use cache** off. Follow the **Run ID** link in the saved trace to [Operations](http://127.0.0.1:5173/operations). Use Chat's trace for the stages of this one answer; use Operations to follow the linked document version, cache invalidation, evaluation, or replay. After a replay, compare the source and replay runs by their recorded IDs and spans. Exports contain measurements and lineage, not your conversation.

## Final Integration Gate

1. Upload the unmodified [Bedrock Cache Lab fixture](../../examples/cache-bedrock-activities.md) and follow the [Phase 07 walkthrough](../07-semantic-cache/README.md#local-walkthrough). In Chat, turn on **Use documents** and **Rerank**, leave **Use cache** off, and ask the fixture question. Chat searches all compatible active indexes, so use the fixture as the only indexed source for this exercise. Leave **Use governance** and **Use system prompt** on for a replayable run. Replay keeps the Document prompt off when it was not used. Follow the run to Operations. Inspect the policy, retrieval ranks, parent IDs when present, prompt and model versions, output checks, and citation offsets.
2. Before changing the source or policy, open **Replay this Chat run** on the fresh, uncached run. Re-enter exactly the original message or ordered messages and confirm. Compare against the source in Operations. The new run uses the same pinned local configuration and skips cache reads and writes. Repeat with **Simulate provider unavailable**. Expect a linked failed run with later stages skipped, without stopping Ollama. Timing, tokens, and even output may differ on a successful replay.
3. Warm an eligible answer with **Ask with cache** and verify a valid paraphrase hit preserves citations. Update the disposable source with a changed public paragraph and wait for activation. Use the document filter in Operations to inspect the new index, old/new document versions, and scoped invalidation. An old answer cannot hit. Replay for the retired index reports `replay_evidence_changed` without generating; start a new Chat run to use the replacement.
4. Save a Document selection prompt candidate and compare it with the active version in [Evaluation Studio](../06-evaluations/README.md), scoped to the replacement document. Match the evaluation's frozen index and version to the activation event. Review the real comparison, explicitly approve and promote, then roll back. Follow the [Phase 09 synthetic policy example](../09-guardrails/README.md) to compare and approve a policy. Check that blocked Chat skips cache, retrieval, and inference, and that replay cannot bypass the active policy. Delete the disposable source; expect a retirement invalidation and no reuse of old citations.
5. In [Model Lab](../08-fine-tuning/README.md), choose a bundled causal text base, train on the synthetic PII example, and reload the saved model for comparison on the same validation and test splits. Inspect both runs in Operations. Approve the model, stop the idle worker, and verify a Chat reply records the approved artifact digest in its trace.
6. Stop the API and workers, run `make down`, then `make up` and `make health`. Restart the native processes against the same volumes and artifact directories. Reopen the prior document update, retirement, evaluation, Chat replay, and registered training artifacts. If you enabled the optional collector, check it separately using the [Operations workflow](../../docs/workflows/operations.md#optional-collector).

- [x] Fresh local stores and schema, measured readiness, and Operations and Help served through the web proxy.
- [x] Cited retrieval, paraphrase reuse, replacement, scoped invalidation, evaluation on the exact new version, and retirement.
- [x] Reviewed prompt and policy changes, enforcement before inference, linked replay and scoped failure, and sanitized OTLP export.
- [x] CPU training and reload comparisons ran locally. The original clean integration run reopened saved records after a Compose restart; the later text-model and Chat flow was verified separately in Phase 08.

**API:** `GET /api/operations/runs` lists related history, `GET /api/operations/runs/{run_id}` opens one workflow, and `GET /api/operations/runs/{run_id}/otlp` exports its recorded spans. Start a confirmed Chat replay with `POST /api/runs/{run_id}/replay`. See [Operations](../../docs/workflows/operations.md) for scope and failure handling.

**Scope:** Verification used real local services and HTTP calls on fresh volumes. It did not include a browser click-through or running the optional collector. On a disposable lab, the [Operations reset](../../docs/workflows/operations.md#reset-lab-data) can clear the results after verification and restore bundled defaults. **Next:** Use the [workflow index](../../WORKFLOWS.md) to run your own experiments.

## Coding

**Tools used:** PostgreSQL for workflow lineage, FastAPI and React/TypeScript for Operations, Python process resource counters, and OpenTelemetry Protocol (OTLP) JSON export.

- **Connect workflows:** The [cache lineage migration](../../infra/migrations/0016_cache_workflow_lineage.sql) links document changes to their cache invalidations. The [Operations service](../../packages/observability/operations.py) reads related runs by stored IDs and projects allowlisted fields and measured spans for [the Operations view](../../apps/web/src/operations.tsx) and its exports.
- **Replay without substituting inputs:** The [replay schema](../../infra/migrations/0017_chat_replay.sql) supports verifying re-entered input without storing the original conversation. The [Chat replay implementation](../../packages/inference/chat.py) uses the pinned configuration and evidence checks, bypasses cache reuse, and records the new run against its source.
- **Measure readiness:** The [worker entry point](../../apps/worker/main.py) records a heartbeat while it holds the database lease; Operations reports that alongside API process counters. The optional [collector configuration](../../infra/config/otel-collector.yaml) receives exported spans and is not required for local history.