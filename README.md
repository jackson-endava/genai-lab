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
| Qwen3 text reranker | A relevance score for each query/passage pair, derived from `yes` and `no` token probabilities. | Ollama's `/api/generate`, with a one-token scoring prompt rather than a chat conversation. |
| BGE or Jina encoder reranker | A numeric relevance score for each query/passage pair, not text or an embedding vector. | The lab's managed llama.cpp scorer, using the Ollama-pulled weights. |

Rerankers use the same [Models](http://127.0.0.1:5173/models) interface for **Load**, **Unload**, and selection, but not the same inference interface. An encoder reranker scores a query and passage together using its ranking head. Ollama can store that model and report its metadata, but the Ollama API used by this lab does not serve encoder reranking. Sending the tag to Chat or to `/api/embed` does not return the ranking scores.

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

### Reranker Tags Without llama.cpp

These are published Qwen3 text reranker tags, covering three model sizes and different quantizations. Their registry manifests were checked, not their inference results. They use the Ollama-only scoring path, with no second runtime to install. Use **Load** and a retrieval comparison to verify a tag on your daemon. The 4B and 8B tags require considerably more memory and disk than the 0.6B tags.

```bash
ollama pull dengcao/qwen3-reranker-0.6b:q8_0
ollama pull dengcao/qwen3-reranker-0.6b:f16
ollama pull dengcao/qwen3-reranker-4b:q4_k_m
ollama pull dengcao/qwen3-reranker-4b:q8_0
ollama pull dengcao/qwen3-reranker-8b:q4_k_m
ollama pull dengcao/qwen3-reranker-8b:q8_0
```

In **Models > Active reranker**, select the installed tag or click its **Load** button. Load runs a scoring probe before switching the active model. Set `RERANKER_MODEL_NAME` in the root `.env` only when you want the same default after an API restart or in a standalone worker. The lab records the pulled revision automatically; no manual SHA or reranker cache directory is needed.

### Qwen3 Missing `yes` or `no` Probabilities

`Ollama did not return both Qwen3 rerank token probabilities (yes and no)` means the lab could not compute a relevance score, even if the pull succeeded or Ollama printed `yes`. The lab needs scores for **both exact lowercase tokens** among the first token's returned alternatives. The running daemon may not support [`logprobs` and `top_logprobs`](https://docs.ollama.com/api/generate), or a supported daemon may return alternatives that omit one of the tokens. Upgrading Ollama helps in the first case, but does not guarantee both tokens in the second.

1. Use the same base URL as `LOCAL_MODEL_BASE_URL` in the root `.env`. For a default local daemon, check its version and tags with:

	```bash
	ollama_url=http://127.0.0.1:11434
	curl -fsS "$ollama_url/api/version"
	OLLAMA_HOST="$ollama_url" ollama list
	```

2. Verify that the exact pulled tag is a Qwen3 **Reranker**, not a Qwen3 chat or embedding model. Update and restart the Ollama daemon if it lacks token-probability support; then refresh Models and retry **Load**.
3. If Load still reports missing probabilities, try a different published Qwen3 reranker tag and validate it with **Load** and a real retrieval comparison. If none pass, use an encoder with the setup below or leave **Rerank** off to use the normal fused retrieval results. The lab does not invent a probability or silently switch scoring methods.

### Set Up BGE or Jina Encoder Scoring

For `qllama/bge-reranker-v2-m3:q4_k_m`, **Unavailable** and `Put a reranking-capable llama-server on PATH` mean the API sees the pulled tag but cannot find the required scorer executable. **Selected for live retrieval** means it is the requested model, not that it is loaded or working. **llama.cpp** names the scorer, **Q4_K_M** is the weight quantization, and a label such as **Revision a4a2faf8** identifies the pulled revision for comparison and replay.

1. Confirm the tag is already in `ollama list`. If not, pull one of these encoder tags. They all require the scorer in step 2; only the weights come from Ollama.

	```bash
	ollama pull qllama/bge-reranker-v2-m3:q4_k_m
	ollama pull qllama/bge-reranker-v2-m3:q8_0
	ollama pull hf.co/gpustack/jina-reranker-v1-tiny-en-GGUF:Q4_K_M
	```

2. Run `uname -m` in Ubuntu or WSL. Download a recent Linux CPU archive for that architecture from the [llama.cpp releases](https://github.com/ggml-org/llama.cpp/releases). Use a build supporting `--reranking` and `--host` with a Unix socket path ending in `.sock`. Extract the archive in a user-owned directory and keep its executable and libraries together. A Windows executable or a build that only supports a TCP host is not suitable for this lab.
3. In the shell that will run `make api` and in any separate shell that runs `make worker`, add the directory containing the Linux `llama-server` executable to `PATH`. Substitute the actual directory in the first line:

	```bash
	export PATH="$HOME/.local/opt/llama.cpp/bin:$PATH"
	command -v llama-server
	llama-server --version
	llama-server --help | grep -E -- '--reranking|--host'
	```

	`command -v` should print the executable path, and the help should describe reranking and Unix socket support. Restart the API and any standalone worker from those shells; an already running process will not see your new `PATH`. Do not start `llama-server` yourself: the lab starts it on a private Unix socket, scores on CPU, and reuses the pulled GGUF without downloading it again.
4. If Models instead reports an unreadable GGUF, follow the [user-owned Ollama store directions](docs/workflows/retrieval-lab.md#select-an-ollama-reranker). Ollama and the lab must see the same Linux model path; do not broaden permissions on the system model store.
5. In **Models**, click **Refresh** and **Load**. Expect the tag to show as loaded with CPU placement. With a [Phase 04 index](phases/04-advanced-rag/README.md) ready, compare the same query in Retrieval Lab with **Rerank** off and on. The reranked side should show passage scores and the model revision.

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