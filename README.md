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

## Technology Stack

| Component | What it does |
| --- | --- |
| React, TypeScript, Vite, React Flow | Serve the workbench and visualize real run stages; Vite proxies local API calls during development. |
| FastAPI, Pydantic, server-sent events (SSE) | Validate requests and stream generation, run IDs, and progress. Native Python workers handle longer jobs. |
| Ollama; optional OpenAI-compatible provider | Generate text. The local walkthrough also uses Ollama for embeddings. Complete local configuration wins in `auto`, and an unavailable selected provider does not trigger a fallback. |
| PyMuPDF and optional llama.cpp | Extract text from PDFs and score compatible encoder rerankers pulled through Ollama, respectively. |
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