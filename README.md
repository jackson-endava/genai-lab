# Local Agentic AI Lab

A local-first GenAI workbench for learning how inference, retrieval-augmented generation (RAG), prompt management, evaluations, caching, fine-tuning, governance, and observability fit together. It uses AWS Bedrock as a learning subject, but the default lab makes no AWS calls and does not emulate the Bedrock API. All ten [phases](PHASES.md) build on the same application.

Start with [Phase 01](phases/01-local-infrastructure/README.md) on your own Ubuntu environment, including WSL, then use [Phase 02](phases/02-local-inference-and-ui/README.md) to send a model-only message and inspect its trace. Later phases add document citations, prompt versions, evaluations, answer reuse, training, governance, and cross-workflow lineage.

The default setup needs no cloud account or GPU. Internet access may be needed to obtain dependencies, container images, or models. The lab is a loopback, single-user learning environment, not a production deployment. See [implementation status](IMPLEMENTATION_STATUS.md) for verified behavior and remaining limits.

## Quick Start

1. Install missing tools using the [Phase 01 prerequisites](phases/01-local-infrastructure/README.md#install-prerequisites). Compose runs the stores; Ollama runs separately.
2. From the directory containing the [Makefile](Makefile), run `make bootstrap`. It checks your tools and creates the root `.env` from the [environment template](.env.example) if needed. Keep the generated database password private.
3. Start Ollama if it is not already running. Use `ollama list` to find an installed chat model. For example, run `ollama pull qwen2.5:0.5b` if you need the starter model, then set both values in the root `.env`:

	```dotenv
	LOCAL_MODEL_NAME=qwen2.5:0.5b
	LOCAL_MODEL_BASE_URL=http://localhost:11434
	```

	Use the exact installed tag and the URL of your running Ollama server. Leave remote settings blank for the local walkthrough. See [Phase 01 troubleshooting](phases/01-local-infrastructure/README.md#configure-and-run) if `make health` still reports Ollama as not ready.
4. From the project root, start the databases, check readiness, and prepare the app:

	```bash
	make up
	make health
	make install-api install-web
	make migrate
	```

5. In separate project-root terminals, run `make api` and `make web`. Open [Chat](http://127.0.0.1:5173/chat) to send a message or [Infrastructure](http://127.0.0.1:5173/operations/infrastructure) to check dependencies. [Phase 02](phases/02-local-inference-and-ui/README.md) explains provider selection and how to inspect a saved run.

Open [Lab guides](http://127.0.0.1:5173/api/guides/README.md) or use the workbench's Help button to read the rendered documentation. Its links open in new tabs. GitHub and editor previews control their own Markdown link behavior; use Ctrl-click (Cmd-click on macOS) there.

The API starts a short-lived worker for saved document jobs and evaluations. Run `make worker` for continuous inbox watching or when `WORKFLOW_WORKER_MODE=manual`. Follow [Phase 04](phases/04-advanced-rag/README.md) before asking questions over indexed documents, [Phase 07](phases/07-semantic-cache/README.md) to enable the cache, and [Phase 08](phases/08-fine-tuning/README.md) to install the separate training environment. Stop native processes before running `make down`; it preserves the Compose volumes.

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
| PyTorch, Transformers, PEFT, safetensors | Train small classifiers and LoRA artifacts in an isolated Python environment. Only approved causal artifacts can generate chat replies. |
| Presidio and OpenTelemetry conventions | Apply local PII rules and export sanitized, measured spans without requiring a hosted collector. |

## Project Structure

| Location | Responsibility |
| --- | --- |
| [apps/api/](apps/api/) | FastAPI entry point, HTTP routes, and supervision of workers. |
| [apps/web/](apps/web/) | Workbench views, local API client, and build configuration. |
| [apps/worker/](apps/worker/) | Inbox and evaluation processing, native training, and trained-model generation entry points. |
| [packages/](packages/) | Shared contracts and implementations for inference, documents, retrieval, prompts, evaluations, cache, training, governance, and observability. |
| [infra/](infra/) | Docker Compose services, ordered PostgreSQL migrations, and the optional collector configuration. |
| [scripts/](scripts/) | Bootstrap, health, schema migration, model provisioning, and documentation checks. |
| [examples/](examples/) and [training/](training/) | Learning documents, datasets, and the isolated training dependency list. Managed weights are stored locally, not distributed with the guides. |
| [phases/](phases/) and [docs/](docs/) | Ordered exercises, task-oriented workflows, architecture, and recorded engineering decisions. |
| [Makefile](Makefile), [package.json](package.json), [.env.example](.env.example) | Root commands, npm workspace configuration, and the template for local settings. |

## Documentation

- [Phase roadmap](PHASES.md): learn the features in dependency order, from setup to tracing a full workflow.
- [Workflow index](WORKFLOWS.md): jump directly to a screen or task you need now.
- [Project specification](LOCAL_AGENTIC_AI_LAB.md): goals, scope, provider requirements, and acceptance criteria.
- [Architecture](docs/architecture.md) and [design decisions](docs/adr/): see what each process owns and how data flows. The [Bedrock mapping](docs/architecture.md#bedrock-workflow-mapping) explains where the local lab differs from AWS.
- [Implementation status](IMPLEMENTATION_STATUS.md) and [documentation map](docs/documentation-map.md): check recorded behavior, limitations, and the owner of each guide.