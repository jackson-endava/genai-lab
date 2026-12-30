# Local Agentic AI Lab

A local-first GenAI workbench for learning how inference, retrieval-augmented generation (RAG), prompt management, evaluations, caching, fine-tuning, governance, and observability fit together. All ten [phases](PHASES.md) build on the same application. AWS Bedrock is a subject for the sample documents and questions; the default lab neither calls AWS nor emulates the Bedrock API.

Start with [Phase 01](phases/01-local-infrastructure/README.md) on your own Ubuntu environment, including WSL, then use [Phase 02](phases/02-local-inference-and-ui/README.md) to send a model-only message and inspect its trace. Later phases add document citations, prompt versions, evaluations, answer reuse, training, governance, and cross-workflow lineage.

The default setup needs no cloud account or GPU. Internet access may be needed to obtain dependencies, container images, or models. The lab is a loopback, single-user learning environment, not a production deployment. All ten phase walkthroughs have recorded local verification. See [implementation status](IMPLEMENTATION_STATUS.md#evidence) for what was exercised and which optional paths were not.

## Quick Start

1. Install missing tools using the [Phase 01 prerequisites](phases/01-local-infrastructure/README.md#install-prerequisites). Compose runs the stores; Ollama runs separately.
2. From the directory containing the [Makefile](Makefile), run `make bootstrap`. It checks your tools and creates the root `.env` from the [environment template](.env.example) if needed. Keep the generated database password private.
3. Start Ollama if it is not already running. Use `ollama list` to find an installed chat model. For example, run `ollama pull qwen2.5:0.5b` if you need the starter model, then set both values in the root `.env`:

	```dotenv
	LOCAL_MODEL_NAME=qwen2.5:0.5b
	LOCAL_MODEL_BASE_URL=http://localhost:11434
	```

	Use the exact installed tag and the URL of your running Ollama server. Leave remote settings blank for the local walkthrough. See [Phase 01 troubleshooting](phases/01-local-infrastructure/README.md#troubleshooting) if `make health` still reports Ollama as not ready.
4. From the project root, start the databases, check readiness, and prepare the app:

	```bash
	make up
	make health
	make install-api install-web
	make migrate
	```

5. In separate project-root terminals, run `make api` and `make web`. Open [Chat](http://127.0.0.1:5173/chat), leave **Use documents** and **Use cache** off, and send `Explain local inference in one sentence.` A reply should stream and **Generation** should show a completed stage. Use [Infrastructure](http://127.0.0.1:5173/operations/infrastructure) if the model is unavailable, and see [Phase 02](phases/02-local-inference-and-ui/README.md#run-and-inspect) to reopen the saved run.

Once the API and web server are running, open [Lab guides](http://127.0.0.1:5173/api/guides/README.md) or use **Help** in a workbench screen to open its workflow. Without the lab running, use the [phase roadmap](PHASES.md) and [workflow index](WORKFLOWS.md) in GitHub or your editor.

## Where to Go Next

| To learn how to... | Start here |
| --- | --- |
| Upload a document and ask a cited question | [Phase 03: Document Sync](phases/03-document-sync/README.md), then [Phase 04: Advanced RAG](phases/04-advanced-rag/README.md). Parsing makes text readable; indexing makes it searchable. |
| Compare instructions before making them live | [Phase 05: Prompt Lifecycle](phases/05-prompt-lifecycle/README.md) and [Phase 06: Evaluations](phases/06-evaluations/README.md). Saving or scoring a candidate does not promote it. |
| Reuse answers or check policy decisions | [Phase 07: Semantic Cache](phases/07-semantic-cache/README.md) and [Phase 09: Guardrails](phases/09-guardrails/README.md). Redis readiness alone does not enable caching. |
| Train and use a small text model | [Phase 08: Fine-Tuning](phases/08-fine-tuning/README.md) for the separate Python environment, dataset mapping, and approval. |
| Inspect an existing lab without redoing the exercises | [Phase 10: Use in Chat and Traces](phases/10-unified-observability/README.md#use-in-chat-and-traces) to open, compare, and export saved runs. |

Follow the [phase roadmap](PHASES.md) for the full sequence, or use [Workflows](WORKFLOWS.md) to look up a specific task.

## Run and Stop the Lab

- Keep the API and web server running in separate terminals. If you change `API_PORT`, pass the same value to `make api` and `make web`. Set `WEB_PORT` separately if needed and use the URL printed by the web server.
- The API starts the shared worker for saved document jobs and evaluations. Run `make worker` for continuous inbox scanning or when `WORKFLOW_WORKER_MODE=manual`. Model Lab uses a separate training worker. Keep the API and any standalone workers on the same store and artifact settings. Restart the affected processes after changing the root `.env`.
- To stop normally, use `Ctrl+C` in the native process terminals and run `make down` from the project root. Lab data stays in Compose volumes and the configured artifact directories. Ollama is managed separately. [Reset lab data](docs/workflows/operations.md#reset-lab-data) is a different, destructive action for disposable labs only.

## PostgreSQL Baseline

On an empty database, `make migrate` creates the full [PostgreSQL schema](infra/migrations/0001_baseline.sql) and loads the [bundled defaults](infra/migrations/0002_seed_defaults.sql). Run it from the project root after `make up` and before `make api` or any worker. Rerunning it on the same baseline is safe and does not reload the defaults.

This baseline replaces the earlier incremental SQL history. If `make migrate` reports a different migration history, use a fresh database, for example in a [separate local lab](phases/10-unified-observability/README.md#set-up). Do not clear the migration ledger to force an upgrade. Recreating only PostgreSQL permanently removes its records but does not delete files, Redis data, Qdrant vectors, or installed models.

## Troubleshoot Startup

| Symptom | First check |
| --- | --- |
| Stores are healthy but `make health` reports Ollama is not ready | Check both `LOCAL_MODEL_NAME` and `LOCAL_MODEL_BASE_URL` in the root `.env`, then confirm the exact tag with `ollama list`. [Phase 01](phases/01-local-infrastructure/README.md#troubleshooting) explains what that command checks. |
| Web page loads but services show **Status unavailable** | Check that `make api` is running and open [API health](http://127.0.0.1:8000/api/health) on its actual port. Vite must use the same `API_PORT`. If Infrastructure instead reports **Not ready**, inspect the failing dependency. |
| Document upload succeeded but Chat finds no evidence | Check the active version's index in [Knowledge Base](docs/workflows/knowledge-base.md). Configure embeddings and [reindex parsed-only sources](phases/04-advanced-rag/README.md#local-walkthrough). |
| Model Lab reports **Worker stopped** or asks for the training environment | A stopped worker is normal. If the API cannot find the separate interpreter, follow [Phase 08 setup](phases/08-fine-tuning/README.md#set-up) and check `TRAINING_VENV` before restarting the API. |

## Choose Local Ollama Models

Run the commands below from the project root in Ubuntu or WSL. Pick one tag per role you need; these are alternatives, not a download checklist. Pull from the same Ollama instance the lab uses, then confirm the exact tag with `ollama list`. Open [Models](http://127.0.0.1:5173/models) and click **Refresh** to see it under the correct role.

| Role | What it returns | Who runs the model |
| --- | --- | --- |
| Chat | Generated text from a conversation. | Ollama. |
| Embedding | A vector for each query or document chunk, used to find candidates. | Ollama's `/api/embed`. |
| Reranking | A relevance decision for each query/passage pair in the shortlist. | Ollama's `/api/chat` for local chat-capable models, or `/api/generate` for Qwen3 text rerankers. |

You can use the same installed tag for Chat and reranking. The app selects each role independently; Ollama manages the model's memory and device placement. No second inference server, paid API, shared model directory, or manual SHA is required.

### Chat Models

```bash
ollama pull qwen2.5:0.5b
ollama pull llama3.2:1b
ollama pull gemma3:1b
ollama pull smollm2:360m
ollama pull qwen3:0.6b
```

Choose a Chat model, or set `LOCAL_MODEL_NAME` in the root `.env` to make it the default after an API restart. `qwen2.5:0.5b` is the lab's verified starter.

### Embedding Models

```bash
ollama pull all-minilm:22m
ollama pull nomic-embed-text:latest
ollama pull snowflake-arctic-embed:latest
ollama pull mxbai-embed-large:latest
ollama pull qwen3-embedding:0.6b
```

Set `EMBEDDING_MODEL_NAME` to the chosen tag in the root `.env` before restarting the API and worker. `all-minilm:22m` is the verified [Phase 04](phases/04-advanced-rag/README.md) starter. Ollama uses the GPU when supported and falls back to CPU; check actual placement in Models while loaded. Reindex existing documents after changing the embedding model; switching only a reranker does not require reindexing.

### Reranking Models

Start with `qwen2.5:0.5b`, which was verified in Retrieval Lab. Any installed local Ollama chat-capable model can be selected; the five [Chat models](#chat-models) are example tags, not an allowlist. Use an instruction-tuned model that can return structured output. Embedding-only models, cloud tags, and encoder-only rerankers cannot use this interface.

1. Run `ollama list` against the Ollama instance in `LOCAL_MODEL_BASE_URL`. If your chosen tag is already there, you do not need to pull it again. Otherwise run `ollama pull qwen2.5:0.5b` or pull your preferred tag from the list above.
2. In [Models](http://127.0.0.1:5173/models), click **Refresh** and select the tag under **Active reranker**, or click **Load** on its row. Load checks that the model returns a valid judgment before switching live retrieval. **Unload** releases its Ollama residency, including for Chat if it uses the same tag, but keeps the reranker selection for on-demand loading.
3. To persist the selection across API restarts or use it in a standalone worker, set `RERANKER_MODEL_NAME=qwen2.5:0.5b` (or your exact installed tag) in the project-root `.env`. Restart `make api` and, if running, `make worker` from the project root.
4. With a [Phase 04 index](phases/04-advanced-rag/README.md) ready, compare the same query in Retrieval Lab with **Rerank** off and on. Expect `1` for passages the model judges answer the query, `0` for the others, and the scoring revision on the reranked side. Ties keep the original RRF order. These are decisions, not confidence values. Compare actual results before relying on a new model.

### Optional Qwen3 Rerankers

Qwen3 text rerankers use their generated `yes` or `no` verdict directly; the lab no longer requests token probabilities. The following registry tags are downloadable, but their weights have not been verified in this lab. Choose one and check **Load** and a retrieval comparison. The 4B and 8B tags require more memory and disk than the 0.6B tags.

```bash
ollama pull dengcao/qwen3-reranker-0.6b:q8_0
ollama pull dengcao/qwen3-reranker-0.6b:f16
ollama pull dengcao/qwen3-reranker-4b:q4_k_m
ollama pull dengcao/qwen3-reranker-4b:q8_0
ollama pull dengcao/qwen3-reranker-8b:q4_k_m
ollama pull dengcao/qwen3-reranker-8b:q8_0
```

### Upgrade Reranking

- **`Put a reranking-capable llama-server on PATH`:** Restart the lab API and worker on the updated code. BGE and Jina encoders use a ranking head, not a text generator, and the Ollama interface used here cannot run that head. They may still appear as **Unavailable**. Replace their tag in `RERANKER_MODEL_NAME` or select a chat-capable tag under **Active reranker**. Do not install a second scorer for this walkthrough. The lab no longer reads `OLLAMA_MODELS`; leave Ollama's own configuration unchanged.
- **`Ollama did not return both Qwen3 rerank token probabilities`:** Restart the lab API and worker and retry **Load**. If the updated app reports that the tag did not produce a yes/no verdict, use a local instruction-tuned chat tag instead. The app does not invent a judgment or silently fall back.
- Switching the reranker does not require reindexing. The scoring protocol version changed, so rerun comparisons rather than trying to replay a run made with the retired scorer.

## Technology Stack

| Component | What it does |
| --- | --- |
| React, TypeScript, Vite, React Flow | Serve the workbench and visualize real run stages; Vite proxies local API calls during development. |
| FastAPI, Pydantic, server-sent events (SSE) | Validate requests and stream generation, run IDs, and progress. Native Python workers handle longer jobs. |
| Ollama; optional OpenAI-compatible provider | Generate text. The local walkthrough uses Ollama for embeddings and reranking. Complete local configuration wins in `auto`, and an unavailable selected provider does not trigger a fallback. |
| PyMuPDF | Extract text from PDFs. |
| PostgreSQL | Persist jobs, versions, policies, artifact metadata, and run lineage. |
| Qdrant, Redis, local files | Store retrieval vectors and semantic cache candidates, expiring cached answers, and document/model artifacts, respectively. |
| PyTorch, Transformers, PEFT, safetensors | Fine-tune causal text models in an isolated Python environment and save weights. Only approved compatible versions are selectable in Chat. |
| Presidio and OpenTelemetry conventions | Apply local PII rules and export sanitized, measured spans without requiring a hosted collector. |

## Project Structure

| Location | Responsibility |
| --- | --- |
| [apps/api/](apps/api/) | FastAPI entry point, HTTP routes, and supervision of workers. |
| [apps/web/](apps/web/) | Workbench views, local API client, and build configuration. |
| [apps/worker/](apps/worker/) | Inbox and evaluation processing, native training, and trained-model generation entry points. |
| [packages/](packages/) | Shared contracts and implementations for inference, documents, retrieval, prompts, evaluations, cache, training, governance, and observability. |
| [infra/](infra/) | Docker Compose services, ordered PostgreSQL migrations, and the optional collector configuration. |
| [scripts/](scripts/) | Bootstrap, health, schema migration, and documentation checks. |
| [examples/](examples/) and [training/](training/) | Learning documents, datasets, and the isolated training dependency list. Managed weights are stored locally, not distributed with the guides. |
| [phases/](phases/) and [docs/](docs/) | Ordered exercises, task-oriented workflows, architecture, and recorded engineering decisions. |
| [Makefile](Makefile), [package.json](package.json), [.env.example](.env.example) | Root commands, npm workspace configuration, and the template for local settings. |

## Documentation

- [Phase roadmap](PHASES.md): learn the features in dependency order, from setup to tracing a full workflow.
- [Workflow index](WORKFLOWS.md): jump directly to a screen or task you need now.
- [Project specification](LOCAL_AGENTIC_AI_LAB.md): goals, scope, provider requirements, and acceptance criteria.
- [Architecture](docs/architecture.md) and [design decisions](docs/adr/): see what each process owns and how data flows. The [Bedrock mapping](docs/architecture.md#bedrock-workflow-mapping) explains where the local lab differs from AWS.
- [Implementation status](IMPLEMENTATION_STATUS.md) and [documentation map](docs/documentation-map.md): check recorded behavior, limitations, and the owner of each guide.

From the project root, `make check-docs` validates local links and guide ownership, and `make build-web` type-checks and builds the workbench. Neither command reruns a phase's local service walkthrough.