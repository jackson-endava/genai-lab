# Local Agentic AI Lab — Implementation Specification

- **Purpose:** Product and architecture specification.
- **Primary audience:** Learners, solution architects, and maintainers.
- **Target environment:** Ubuntu Linux (native services and/or Docker Compose); hardware-neutral configuration.
- **Constraint:** Local-first, open-weight models and open-source software; optional remote model API; no mandatory paid cloud inference or AWS account.
- **Primary use case:** AWS Bedrock documentation Q&A and agentic learning workbench.
- **Priority:** Learn architecture, observe every stage, and demonstrate functionality; accuracy, latency, and throughput are secondary.
- **Documentation rule:** No workstation-specific GPU/VRAM declarations in code, comments, examples, generated docs, or UI copy.

> **Instructions to an implementing agent:** Treat this file as the source-of-truth product and architecture specification. Build incrementally in the prescribed phase order. Do not silently drop requirements, claim stub features are implemented, or assume access to GPUs, paid APIs, cloud accounts, or external connectors. Before implementing, inspect the repository, document assumptions, and produce a phase plan. Verify changes by running the local application directly. Keep a feature matrix with statuses `not_started`, `stubbed`, `implemented`, and `verified`. If a decision is unspecified, choose a simple local-first default and document it.

For the current setup and controls, start with the [README quick start](README.md#quick-start) and the [phase roadmap](PHASES.md). This specification describes required behavior and optional extensions; [Implementation Status](IMPLEMENTATION_STATUS.md#evidence) records what was exercised. For code ownership and process boundaries, see [Architecture](docs/architecture.md).

## 1. Vision and non-goals

Build **one cohesive monorepo** containing a functioning local AI application and an interactive **AI Architecture Workbench**. Users should be able to upload documents, chat with a locally served model, inspect retrieval and cache decisions, configure prompts and guardrails, run evaluations, and watch changes propagate through indexing and caches.

This is a **learning laboratory**, not a production SaaS. Prefer explicit, understandable components over black-box abstractions. Small models and sequential execution are acceptable. The UI must expose both user-query execution and administrative workflows (document synchronization, prompt promotion, evaluation, guardrail changes, model training).

Non-goals for initial releases: production-grade accuracy, high throughput, multi-node deployment, live AWS resource mutation, required internet access at runtime, and fully autonomous unsafe tool execution.

## 2. Core acceptance scenario

A learner can:

1. Upload the [Bedrock study note](examples/bedrock-study-note.md) through the UI and observe parsing, chunking, embedding, vector indexing, and version activation.
2. Ask "How do Amazon Bedrock Knowledge Bases use a vector store?" and inspect the complete request trace: input policy → cache lookup → hybrid retrieval → fusion → reranking → parent expansion → prompt rendering → local LLM → output validation → cited response.
3. Ask a paraphrase and inspect exact/semantic cache lookup, match score, eligibility checks, and hit/miss reason.
4. Replace, edit, or delete a source document and watch incremental synchronization, index changes, and affected cache invalidation.
5. Change a prompt, save a **candidate** version, automatically run baseline-versus-candidate evaluations on a fixed dataset, inspect diffs, and approve promotion or rollback.
6. Add a denied topic or blocked phrase in the UI; test permitted and denied examples; see policy decisions and regression metrics.
7. Fine-tune a small causal text model, compare it with its base on separate holdouts, and approve a version for Chat.
8. Replay a previous execution using a recorded configuration snapshot and see where results differ.

All screens must show **real backend events**, not fabricated demonstration timings or fake success states. Example/seed data must be clearly labeled.

## 3. Functional modules

| ID | Module | Required capabilities |
|---|---|---|
| M01 | Local inference | Ollama model discovery, loading/unloading, generation, streaming, sampling parameters, quantization metadata, CPU/GPU placement where observable |
| M02 | Prompt registry | Templates, variables, immutable versions, draft/candidate/active/retired status, diff, approval, rollback, experiment linkage |
| M03 | Document registry and sync | UI upload, local watched-folder scan, insert/update/delete, hashes, document versions, parse status, recovery and reconciliation |
| M04 | Chunking | Fixed, semantic, hierarchical parent-child; preview boundaries and chunk provenance |
| M05 | Embeddings | Local model, batch embedding, embedding version/dimension, migration and reindex |
| M06 | Retrieval | Dense vectors, BM25/sparse lexical retrieval, metadata filters, RRF fusion, configurable top-k |
| M07 | Reranking | Optional Ollama text relevance judgments, score comparison, selected evidence |
| M08 | RAG answering | Grounded generation, citations to source/page/section, abstention when insufficient evidence |
| M09 | Semantic cache | Exact key, vector candidates, eligibility/equivalence validation, TTL, scoped invalidation, observability |
| M13 | Guardrails | Denied topics, word/regex filters, PII detection, injection checks, input/output rules, policy versioning, review decisions |
| M14 | Evaluations | Versioned datasets, retrieval metrics, response quality, guardrail precision/recall, regressions, comparisons |
| M15 | Fine-tuning | Base selection, causal text training, train/validation/test splits, artifact registry, approved Chat models |
| M16 | Observability | Cross-workflow traces, spans, events, timings, token counts, artifacts, failures, replay, comparison |
| M17 | UI workbench | Chat, ingestion explorer, retrieval explorer, prompt lab, cache explorer, governance, evaluation, model lab |
| M18 | Security | Local auth if needed, path restrictions, prompt-injection boundaries, PII-safe logs, explicit permissions |

## 4. Reference stack and local hardware strategy

The [local setup](README.md#quick-start) uses a small installed Ollama chat tag. The [retrieval walkthrough](phases/04-advanced-rag/README.md) uses `all-minilm:22m` and can add an Ollama-pulled reranker. See the [architecture](docs/architecture.md) for process and storage ownership.

- **UI:** React + TypeScript + React Flow; polished responsive information architecture, accessible graph nodes, status badges, detail drawers, filters, comparisons, timeline, progress indicators, empty/error states, and accessible tabular alternatives. Prioritize clarity over visual effects.
- **API:** Python FastAPI, Pydantic models, REST requests, and server-sent events (SSE) for live traces.
- **LLM runtime:** Ollama (or a compatible local runtime behind a provider adapter), plus an optional OpenAI-compatible remote API adapter; select providers only through explicit environment configuration.
- **Primary generator:** a small quantized open-weight instruction model (for example a Qwen 3–4B class model); select an available tag after validating runtime compatibility. Allow larger models optionally through configuration, not hardware assumptions.
- **Embedding model:** Qwen3-Embedding-0.6B or another installed Ollama embedding tag. Use Ollama's automatic GPU placement with CPU fallback.
- **Reranker:** An installed local Ollama text model, including the same instruction model used for Chat or a compatible Qwen3 text reranker. The lab asks for a relevance judgment without a second inference runtime.
- **Vector index:** Qdrant; **metadata and versions:** PostgreSQL; **cache:** Redis for exact cache plus Qdrant for semantic candidates; **files:** local filesystem.
- **Document processing:** PyMuPDF extracts selectable PDF text; the lab also parses TXT and Markdown. Scan-only PDFs need OCR before upload.
- **Guardrails:** Deterministic local rules and Presidio recognizers for supported PII types.
- **Fine-tuning:** PyTorch, Transformers, and PEFT LoRA in an isolated worker, with CPU as the default.
- **Observability:** Versioned local events and OpenTelemetry-compatible exports first. The optional loopback OpenTelemetry Collector runs in a separate Compose profile; no external tracing account is required.
- **Packaging:** Ubuntu-first setup scripts and Docker Compose for databases/services; support native Ollama and optional native Python training. Do not require GPU passthrough to Docker if unnecessary.

**Hardware-neutral resource rule:** Do not hardcode, document, assert, or infer a particular GPU model, VRAM capacity, RAM capacity, CPU type, or device identity. Detect available execution backends at runtime, configure placement and concurrency using environment variables, and support CPU fallback. Prefer one active generative model, sequential model swaps, and isolated training jobs. Report observed resource use only through runtime telemetry, without embedding workstation specifications in source or documentation.

**Licensing:** Prefer permissively licensed software/open-weight models; verify each model, dataset, and documentation license before redistribution. Open weights do not automatically imply unrestricted open-source licensing.

### 4.1 Mandatory model provider selection and environment contract

The project must support **both** a local inference endpoint and an optional API-based model. Provider selection is configuration-driven; never hardcode secrets, provider credentials, model names, endpoints, or machine-specific resources in application logic. A key by itself does not establish a usable provider; a remote model identifier and endpoint/provider configuration are also required.

Use this **unambiguous precedence**, matching the requirement to prefer local when configured:

1. If `LOCAL_MODEL_NAME` and `LOCAL_MODEL_BASE_URL` are set, select **local** even if a remote API key is also set. Verify the local service and requested model exist; if unavailable, report an error (no silent remote fallback).
2. Otherwise, if `MODEL_API_KEY`, `MODEL_API_BASE_URL`, and `MODEL_API_NAME` are all set, select **API** and validate connectivity/configuration. `MODEL_API_BASE_URL` should use a compatible adapter (OpenAI-compatible by default; other providers require an explicit adapter).
3. Otherwise, **fail fast** with a clear error naming the missing configuration. Do not silently choose a default model, connect to a cloud service, or continue in a nonfunctional state.

An optional `MODEL_PROVIDER=auto|local|api` may explicitly force a provider; in `auto`, use the precedence above. Forced selection must validate only the selected provider and fail if incomplete. Never print API keys in logs, UI, traces, or exceptions.

```dotenv
# Copy to .env and edit; do not commit .env
MODEL_PROVIDER=auto
LOCAL_MODEL_BASE_URL=http://localhost:11434
LOCAL_MODEL_NAME=          # e.g. a verified small Ollama model tag
MODEL_API_BASE_URL=
MODEL_API_NAME=
MODEL_API_KEY=
EMBEDDING_MODEL_NAME=      # chosen small local embedding model
RERANKER_MODEL_NAME=       # installed local Ollama text-generation tag
MODEL_DEVICE=auto          # auto|cpu|cuda; detect support at runtime
MODEL_MAX_CONCURRENT=1
```

**Note:** Blank `LOCAL_MODEL_NAME` means local is *not configured*. The `.env.example` is intentionally safe and must not accidentally select a model. Phase 1 documents available small model tags and lets the learner choose one explicitly in `.env`. Demonstrate local selection and missing or unavailable model configuration by running the app. Describe API-only, forced modes, and local precedence; only run a real API request when an optional provider is explicitly configured. The UI should display selected provider/model, health, and meaningful errors without exposing credentials.

Use the selected generator's reported temperature and output-token bounds in Chat sampling settings. Let learners edit either default within the supported range. Use documented lab defaults when limits are unavailable, and use reported context only as a fallback for local models without separate output metadata. Save the resolved settings with cache lineage, traces, and evaluation snapshots so a later model default does not change an existing run.

**Model-specific services:** Embeddings, reranking, and training remain local by default, independently configured, and should have explicit health checks. Do not infer that setting a remote generation API key enables those services.

## 5. System architecture

```mermaid
flowchart TD
  UI[React Workbench] --> API[FastAPI / Experiment Controller]
  API --> TRACE[Execution Event / Trace Store]
  API --> DOC[Document Sync Service]
  API --> PROMPT[Prompt Registry]
  API --> EVAL[Evaluation Runner]
  API --> CHAT[Chat Service]
  API --> TRAIN[Training Queue]
  DOC --> PARSE[Parse / Chunk / Embed]
  PARSE --> QD[(Qdrant)]
  DOC --> PG[(PostgreSQL)]
  PROMPT --> PG
  TRAIN --> PG
  TRAIN --> WORKER[Optional Training Worker]
  CHAT --> POLICY[Input Guardrails]
  POLICY --> CACHE[Exact + Semantic Cache]
  CACHE -->|Document-grounded miss| RAG[Dense + Sparse / RRF / Rerank]
  CACHE -->|Model-only miss| LLM[Ollama / Local Model]
  CACHE -->|Hit| OUT[Output Guardrails / Citations]
  RAG --> QD
  EVAL --> RAG
  EVAL --> LLM
  RAG --> LLM
  LLM --> OUT
  OUT --> CACHE
  CHAT --> TRACE
  DOC --> TRACE
  PROMPT --> TRACE
  EVAL --> TRACE
  WORKER --> TRACE
  TRACE --> PG
```

This is a logical view; actual execution has conditional branches. A cache hit skips retrieval and generation, a blocked request stops before cache lookup, and model-only queries do not use RAG. The event model must record skipped stages and reasons.

### 5.1 Required cross-cutting identifiers

`request_id`, `trace_id`, `span_id`, `workflow_run_id`, `experiment_id`, `tenant_or_scope_id`, `model_version`, `prompt_version`, `guardrail_policy_version`, `document_version`, `index_version`, `embedding_model_version`, `retrieval_config_version`, `evaluation_dataset_version`, `cache_namespace`.

Persist a configuration snapshot for each run. Use stable IDs for documents and immutable IDs for document versions/chunks. Store artifact references rather than large binary blobs in trace events.

## 6. Document ingestion and synchronization

### 6.1 Sources and operations

- UI upload of PDF, TXT, Markdown; optional HTML. Local folder scanner supports create/modify/delete, with periodic reconciliation rather than relying only on filesystem notifications.
- Each document has stable `document_id`, path/source, SHA-256 content hash, version, timestamp, access scope, status, active index version.
- **Insert:** detect new source → parse → chunk → embed → stage vectors → verify → activate.
- **Update:** compare hash → generate a new immutable version → stage changed chunks/vectors → verify → atomically switch active version. Where practical, reuse unchanged chunks and avoid unnecessary embeddings.
- **Delete:** immediately mark source inactive for retrieval, then remove associated vectors and invalidate affected caches; retain tombstone/audit metadata.
- **Flush:** with distinct confirmation, permanently purge the local registry, version history, managed document copies, chunks, and owned vectors. Preserve inbox originals and run traces.
- Handle partial failure, retries, duplicate uploads, unsupported file types, malformed PDFs, and index/registry reconciliation.
- Changing chunker or embedding model creates a new index version; never mix incompatible embedding dimensions in one collection.

### 6.2 Chunking and retrieval experiments

Implement fixed-size overlapping chunks, semantic boundary chunking, and hierarchical parent-child chunking. In hierarchical mode, index child chunks for search but retrieve the associated parent context for generation. Display the tree, boundaries, token sizes, and provenance.

Hybrid retrieval uses dense similarity plus BM25/sparse lexical results, with configurable top-k and Reciprocal Rank Fusion. Then rerank candidates and optionally expand parent sections. Expose per-candidate dense score, sparse rank, fusion rank, reranker score, final selection, and source citation.

### 6.3 Document workflow UI

`Upload/scan → Detect change → Parse → Chunk → Embed → Stage index → Verify → Activate → Invalidate cache`.

A document detail page must show: versions and hashes, raw/extracted text, parent-child chunks, vector IDs, per-step durations/status/errors, inserted/updated/deleted chunks, active index, and affected evaluation/cache runs. Allow reindex and replay. Do not expose stale versions in normal retrieval.

## 7. Prompt lifecycle and automatic comparison

Prompts are immutable versioned templates with metadata, variables, role, intended route, owner, status, model constraints, and change notes.

**Workflow:** `Edit → Save candidate → Snapshot evaluation configuration → Run baseline and candidate on the same versioned dataset → Score and compare → Review regressions → Approve/reject → Promote or rollback → Invalidate affected cache namespace`.

- A draft save must **not** activate the prompt.
- Automatically schedule a local evaluation job after candidate creation (configurable opt-out for expensive runs).
- Compare both versions with the same model, retrieval index, dataset, generation settings, and guardrail policy whenever feasible. Capture nondeterminism and repeated-run variance where relevant.
- Show per-case input, retrieved evidence, rendered prompt, outputs, citations, evaluator scores, failures, latency, token counts, and side-by-side diffs.
- Promotion requires explicit user action. Maintain previous active version for rollback.
- Prompt changes must update cache eligibility keys/invalidate impacted responses. Do not blindly clear unrelated cache namespaces.

## 8. Semantic caching

Build this component **from scratch** for learning, then optionally compare against existing libraries.

1. Exact cache: normalized request plus scope/context/version fingerprint.
2. Semantic candidate search: embed query and retrieve nearest cached queries.
3. Eligibility gates: tenant/scope, permissions, prompt version, model/config, document/index version, conversation context, freshness/TTL, guardrail policy.
4. Conservative answer-equivalence check: similarity alone is insufficient; optionally use a reranker or local LLM verifier with a strict policy. If uncertain, treat as miss.
5. Cache hit: return stored validated response and citation provenance; re-run applicable output/access checks.
6. Cache miss: execute the local model or RAG workflow, validate the result, and store only eligible responses. Any active compatible local document can supply evidence without source-hash approval; only validated generated answers, not fallback excerpts or abstentions, enter the RAG cache.
7. Invalidate on source document activation/deletion, prompt promotion, policy changes, or model/config changes where those changes affect response correctness.

Cache UI must display hit/miss, candidate scores, validation verdict, exact eligibility failure, TTL, namespace, response lineage, and invalidation event history. Measure hit rate, false-hit rate, latency, and saved generations. Never cache user-specific secrets into shared scope.

## 9. Guardrails and governance

UI **Governance Studio** supports versioned policies containing:

- Denied-topic categories matched lexically against configured phrases.
- Blocked words/phrases, regex filters, and allowlist exceptions.
- Input and output checks, PII detection/redaction, prompt-injection indicators, and structured-output validation.
- Actions: `allow`, `block`, `redact`, `log`, `human_review`; configurable per rule and stage.
- Test console with example requests and explanations of which rule matched.
- Regression datasets with both prohibited and permitted examples; false-positive/false-negative metrics.

Explain detector limitations in the UI. Policy edits create immutable candidates for local comparison and require explicit approval of a passing report against the current active revision. Activation advances cache lineage atomically. Store version and rule decision metadata in traces, without copying matched text. Link from Chat to the run's input and output policy decisions in Governance Studio without changing enforcement. A `human_review` verdict withholds the answer; it does not open a review queue. Denied-topic examples are educational configuration, not evidence of universal safety guarantees.

## 10. Evaluation and experiments

Versioned datasets contain questions, expected outcomes, optional reference answers, source document IDs, expected policy decisions, and tags. Include AWS Bedrock questions and adversarial/negative cases.

Evaluate:

- **Retrieval:** recall@k, MRR/nDCG when relevance labels exist, citation/source coverage.
- **Generation:** groundedness, answer relevance, citation validity, abstention on missing evidence; local LLM-as-judge scores are approximate and must be labeled.
- **Guardrails:** precision/recall, false blocks, missed blocks, policy regressions.
- **Cache:** hit rate, verified hit correctness, false reuse, invalidation behavior.
- **Operations:** latency per span, failures, resource usage, token counts when available.

Provide a UI for baseline/candidate comparison, individual failures, diffed traces, metric trends, and exportable JSON/CSV reports. Run relevant evaluations after prompt, retrieval configuration, document index, guardrail policy, and adapter changes. Distinguish running an evaluation from *promotion*; promotions require approval.

## 11. Text model fine-tuning

Let learners select a bundled causal text profile or confirm a compatible public Hugging Face checkpoint before setting model-specific hyperparameters. Offer the synthetic PII detection exercise and licensed text uploads. Pin the base, dataset, import mapping, and train/validation/test plan per run. Fine-tune one model at a time with LoRA in the optional worker and record loss, checkpoints, and comparisons against the base on separate held-out splits. Use CPU by default. Preserve model cards, export, rename, and approval; approval makes a version selectable in Chat without changing the current model.

Allow compatible public safetensors checkpoints up to 5 GiB and local text dataset uploads up to 10 GiB. Keep large payloads on local disk. Preview a bounded JSON sample, suggest its record layout and fields, and let users override the mapping or choose supervised pairs, chat messages, or text continuation. For supervised pairs, allow ordered input and context fields but reject paths that overlap each other or the single target. The worker validates the full pinned input. Model compatibility and available hardware still govern training and serving.

## 12. UI information architecture

| Screen | Essential features |
|---|---|
| Chat & Traces | Active model display, prompt selection, citations, streaming, live graph and table, span details, saved trace lookup |
| Knowledge Base | Upload, folder sync, version history, hash diff, chunks, embedding/index status, deletion and reindex trace |
| Retrieval Lab | Query, dense vs sparse results, RRF, rerank scores, parent expansion, config comparison |
| Prompt Lab | Templates, variables, versions, diffs, baseline/candidate evaluation, promote/rollback |
| Cache Lab | Exact/semantic candidates, scores, gates, hit/miss, TTL, invalidation lineage |
| Governance Studio | Denied topics, word/regex filters, policy versions, test console, false-positive analysis, per-run Chat policy trace |
| Evaluation Studio | Datasets, runs, metrics, side-by-side outputs, regression diff, export |
| Models | Installed model inventory and load/unload by role, plus approved trained models for Chat |
| Model Lab | Checked training bases, text datasets, comparisons, model cards, version approval and deletion |
| Operations | Workflow history, sanitized exports, versions, comparisons, replay and failures |
| Infrastructure | Readiness and dependency details, distinct from failure to reach the status endpoint |

Use the same names in UI controls, workflow guides, and phase walkthroughs. Label loading, empty, unavailable, and completed states distinctly. Keep a result tied to the inputs or version that produced it, and distinguish inspection and preview from actions that run work or change live state.

Every significant action must create a backend workflow run and visible trace. Use React Flow for visual graphs; clicking a node opens its config, inputs, outputs, artifacts, timing, and status. Offer accessible list/table alternatives. UI must clearly label simulated fixtures, approximate metrics, and unavailable services. For document create/update/delete, prompt edit/compare/promote/rollback, evaluation dataset/run changes, cache invalidation, guardrail policy edits, and adapter changes, show a dedicated **before → workflow stages → after** view, live event progress, version diff, affected downstream components, failure/retry, and relevant re-evaluation/invalidation. Every page must have a short maintained workflow Markdown linked from the UI help area.

## 13. API surface

These routes cover the main workbench workflows. The [FastAPI entry point](apps/api/main.py) and [route modules](apps/api/) define the typed request and response contracts.

```text
GET    /api/health
GET    /api/models
POST   /api/chat
GET    /api/runs                        # recent governed Chat runs
GET    /api/runs/{run_id}
GET    /api/runs/{run_id}/events         # SSE
POST   /api/runs/{run_id}/replay
GET    /api/operations/runs             # optional kind and document_id filters
GET    /api/operations/runs/{run_id}
GET    /api/operations/runs/{run_id}/otlp
GET    /api/operations/status

POST   /api/documents/upload
GET    /api/documents
GET    /api/documents/{id}/versions
POST   /api/documents/{id}/reindex
DELETE /api/documents/{id}
POST   /api/documents/sync
GET    /api/documents/sync-runs/{id}

POST   /api/retrieval/search
POST   /api/retrieval/compare

GET    /api/prompts
POST   /api/prompts/{name}/versions
POST   /api/prompts/{name}/versions/{version_id}/compare
POST   /api/prompts/{name}/versions/{version_id}/{action}
POST   /api/prompts/{name}/rollback

POST   /api/cache/lookup
POST   /api/cache/invalidate
GET    /api/cache/stats

GET    /api/policies
POST   /api/policies/versions
POST   /api/policies/test
POST   /api/policies/versions/{version_id}/comparisons
POST   /api/policies/{version}/promote

GET    /api/evaluations/datasets
POST   /api/evaluations/runs
GET    /api/evaluations/runs/{id}
GET    /api/evaluations/compare

GET    /api/training/status
POST   /api/training/hub/check
POST   /api/training/datasets/check
POST   /api/training/jobs
POST   /api/training/jobs/upload
GET    /api/training/jobs/{id}
GET    /api/training/artifacts
POST   /api/training/artifacts/{artifact_id}/compare
POST   /api/training/artifacts/{artifact_id}/approve
```

Prompt version actions are `approve`, `promote`, and `reject`. Request an automatic evaluation when saving or submitting a candidate, or queue one in Evaluation Studio. Cache lookup is read-only; eligible Chat answers populate the cache. Long-running ingestion, evaluation, and training run as queued jobs.

## 14. Data model sketch

```text
Document(id, source, scope, active_version_id, state)
DocumentVersion(id, document_id, sha256, parser_version, created_at, state)
Chunk(id, document_version_id, parent_chunk_id, text_ref, token_count, page, section)
IndexVersion(id, embedding_model, dimension, chunker_config, state)
VectorMapping(chunk_id, index_version_id, qdrant_point_id)
Prompt(id, name, route)
PromptVersion(id, prompt_id, template, variables_schema, status, created_at)
GuardrailPolicyVersion(id, rules_json, status, created_at)
EvaluationDatasetVersion(id, cases_json_ref, created_at)
EvaluationRun(id, dataset_version, baseline_snapshot, candidate_snapshot, status)
EvaluationCaseResult(id, run_id, case_id, metrics_json, artifacts_ref)
WorkflowRun(id, kind, trace_id, config_snapshot, status, started_at, ended_at)
TraceEvent(id, run_id, span_id, parent_span_id, kind, status, timestamps, data_ref)
CacheEntry(id, scope, exact_key, embedding_ref, answer_ref, lineage, expires_at)
AdapterVersion(id, base_model, training_run_id, artifact_path, metrics_json)
```

Maintain referential integrity and explicit schema migrations. Store large prompts, documents, and trace payloads by reference if needed; redact or omit sensitive fields from telemetry.

## 15. Monorepo layout and documentation ownership

Organize the repository by **reusable domain modules** and **independently navigable learning phases**. Never duplicate core business logic across phase directories. Phase directories link to implementation, UI routes, API contracts, and local learning exercises.

```text
local-agentic-ai-lab/
  README.md                      # Short project map, quick start, phase links
  LOCAL_AGENTIC_AI_LAB.md        # Full source-of-truth requirements
  WORKFLOWS.md                   # Maintained system-wide workflow index and diagrams
  PHASES.md                      # Phase status, dependencies, direct links
  IMPLEMENTATION_STATUS.md       # Observed results and implementation limits
  .env.example                   # All required configuration, no credentials
  Makefile                       # Ubuntu-friendly setup, start, and health commands
  docs/
    architecture.md              # High-level architecture, dependencies, decisions
    documentation-map.md         # Owners and update triggers for each doc/page
    workflows/                   # One Markdown workflow per UI page/feature
      chat-and-traces.md
      infrastructure.md
      knowledge-base.md
      retrieval-lab.md
      prompt-lab.md
      evaluations.md
      cache-lab.md
      governance.md
      model-and-training.md
      operations.md
    adr/
  phases/
    01-local-infrastructure/README.md
    02-local-inference-and-ui/README.md
    03-document-sync/README.md
    04-advanced-rag/README.md
    05-prompt-lifecycle/README.md
    06-evaluations/README.md
    07-semantic-cache/README.md
    08-fine-tuning/README.md
    09-guardrails/README.md
    10-unified-observability/README.md
  apps/
    web/                         # React + TypeScript + React Flow
    api/                         # FastAPI app, thin HTTP interfaces
    worker/                      # Background workflows, jobs and events
  packages/
    core/                        # Typed contracts, config, event schemas
    inference/                   # Provider selection and adapters
    documents/                   # CRUD, versioning, parsing, reconciliation
    retrieval/                   # Chunking, embedding, hybrid, reranking
    prompts/                     # Registry, rendering, promotion
    caching/                     # Exact and semantic caching
    governance/                  # Guardrails and policies
    evaluation/                  # Datasets, scoring and comparisons
    training/                    # Offline recipes, job state and artifact comparisons
    observability/               # Events, spans, workflow state
  training/
    requirements.txt             # Isolated training environment dependencies
    datasets/
    adapters/                    # Managed local artifacts, not bundled model weights
  infra/
    compose/
    migrations/
    config/
  scripts/
    ubuntu/
  examples/
```

The running API serves its generated contract at `http://127.0.0.1:8000/docs`; typed definitions live with the [API routes](apps/api/) and [domain packages](packages/). Learning exercises live in [the phase guides](PHASES.md), with reusable examples in [examples](examples/) and [training datasets](training/datasets/).

**Required phase README template (brief, useful, and consistent):** Goal and GenAI concept; prerequisites; working directory and configuration; installed services/models; source-code links; UI route; APIs; 3–8 local usage steps with expected results; workflow-doc link; known limitations; next-phase dependency. Use relative Markdown links. Keep documentation concise; avoid duplicating the specification or lengthy generated boilerplate.

**Documentation update contract:** Any feature/code/API/UI/config/schema change MUST update the affected `phases/NN-*/README.md`, `docs/workflows/<page>.md`, and (if system-wide flow or dependencies change) `WORKFLOWS.md`, `docs/architecture.md`, and `PHASES.md`. New pages require a workflow Markdown file and an entry in `docs/documentation-map.md`. Each workflow document must state entry trigger, user actions, backend stages, decisions, data/version effects, invalidations, failure/retry behavior, and links to implementation. Run `make check-docs` locally for links and ownership. Documentation and code changes belong together.

## 16. Implementation phases and exit criteria

### Phase 1 — Ubuntu local infrastructure and model installation

**This is the mandatory first phase.** Detect existing tools, check versions and health, then install/configure missing prerequisites locally: Python tooling, Node.js/package manager, Docker Engine + Compose, PostgreSQL, Qdrant, Redis, Ollama, and chosen small local models. Prefer reproducible Ubuntu scripts, pinned image/model versions, persistent volumes, health checks, and idempotent `make bootstrap`, `make up`, `make health`, `make down` targets. Use Compose for databases and services; document when a runtime is native. Do not assume all prerequisites are already installed or blindly reinstall existing tools. No paid API is required for the default setup. **Exit:** a clean Ubuntu environment can follow the phase README, start infrastructure, validate model availability, and inspect real service health. Provide an Infrastructure UI page once the frontend exists; until then expose a truthful CLI health report.

### Phase 2 — Provider selection, local inference, and UI foundation

Build the monorepo app foundation, FastAPI, React, inference provider abstraction, model selector, chat, streaming, event schema, trace explorer, and clear configuration errors. Enforce the provider contract in §4.1. **Exit:** use a local model or configured API model to answer a question and inspect a genuine trace; with neither configured, startup or first inference must fail clearly (not silently fall back).

### Phase 3 — Document registry and synchronization

Build upload/folder scan, PDF/TXT/Markdown parsing, versioning, hashes, insert/update/delete, idempotent jobs, and visual workflow with step artifacts, progress, retry, error, and rollback behavior. **Exit:** demonstrate insert, update, delete and accurate status events. No fake indexing.

### Phase 4 — Advanced RAG

Implement embedding, Qdrant, fixed/semantic/hierarchical chunking, dense + BM25 sparse retrieval, RRF, reranking, parent expansion, citations, and retrieval comparison UI. **Exit:** answer AWS Bedrock questions with source citations and show retrieval/reranking evidence; updated/deleted documents cannot be returned.

### Phase 5 — Prompt registry and lifecycle

Implement templates, immutable versions, variables, diffs, candidate/active states, rendering traces, approval, rollback, and automatic evaluation trigger hooks. **Exit:** create a candidate prompt without activating it, compare it to active, and see exact version in traces.

### Phase 6 — Evaluation engine and prompt-change comparisons

Build versioned datasets, runner, frozen baseline/candidate snapshots, per-case diffs, metrics, regression dashboard, and automatic comparisons on prompt candidate creation. **Exit:** prompt edits trigger real baseline-vs-candidate runs; user can review, approve/promote, reject, or roll back. The UI shows full evaluation workflow, failures and progress.

### Phase 7 — Semantic caching

Build exact + semantic lookup, similarity/equivalence gates, TTL, version-aware eligibility and invalidation, cache explorer, and metrics. **Exit:** validated paraphrases hit while questions requiring different evidence or changed document/prompt/policy versions miss; UI shows cache lifecycle and invalidation lineage.

### Phase 8 — Text model fine-tuning

Train a bundled or confirmed public causal text base with a synthetic PII example or a mapped upload. **Exit:** one training job at a time, reproducible validation and test comparisons on CPU, and an approved model usable in Chat with saved artifact lineage.

### Phase 9 — Guardrails and governance

Build the [Guardrails walkthrough](phases/09-guardrails/README.md) around a denied-topic editor, word/regex filters, allowlists, PII/injection checks, input/output decisions, policy versions, preview, and policy comparisons. **Exit:** compare a draft before approval, stop blocked input before cache lookup, retrieval, or inference, and verify that a policy change prevents reuse of earlier cached answers.

### Phase 10 — Unified observability and advanced experiments

Integrate cross-workflow tracing, comparisons, replay, failure injection, optional self-hosted observability, exports, health and resource telemetry. **Exit:** trace document update → index/cache changes → evaluation → query with exact version lineage.

**Phase dependency rule:** Run each phase's real backend and UI or CLI locally, inspect actual traces where available, and update the README and workflow before marking it complete. Maintain the phase status and links in `PHASES.md`. Never present a planned or mocked feature as implemented.

## 17. Hands-on learning use cases

| Use case | Sample question/action | Modules exercised |
|---|---|---|
| AWS Bedrock Q&A | "How do Amazon Bedrock Knowledge Bases use a vector store?" | ingestion, RAG, citations, evaluation |
| Service comparison | "Bedrock Knowledge Bases vs Kendra?" | hybrid retrieval, reranking, prompt versions |
| Document update | Replace a paragraph about vector stores and ask again | versioning, incremental sync, cache invalidation |
| Hierarchical chunking | Compare fixed vs parent-child on a long AWS PDF | chunk trees, retrieval metrics |
| Semantic cache | "Explain Bedrock" after "What is Bedrock?" | embeddings, equivalence, TTL, trace |
| Prompt regression | Add mandatory citations to v2 | prompt diff, evaluations, promotion |
| Guardrail policy | Deny a sample topic; test legitimate exceptions | denied topics, word filters, false positives |
| Prompt injection | Insert malicious instructions into a retrieved PDF | trust boundaries, guardrail testing |
| Fine-tuned text model | Train on synthetic PII labels, compare separate holdouts, and select the approved result in Chat | dataset, training, model cards, inference, trace lineage |

Seed a small legally redistributable or user-supplied AWS-focused document collection and a versioned 30–50-question evaluation set. Documentation content may become stale; show source date and index version. Fixtures must not be misrepresented as current AWS pricing, region availability, or API state.

## 18. Local verification and learning

- Develop and run the lab locally. Do not add automated software test suites, test-only tooling, or CI/CD pipelines.
- Run Python entry points, services, and the UI or API directly. Document steps, expected results, and what to inspect when a service fails. Demonstrate that earlier phases still work when a later phase changes a shared component.
- Record actual commands, observed outcomes, and unverified paths in [implementation status](IMPLEMENTATION_STATUS.md). Do not infer success from fixtures or claim a result that was not observed.
- Model, retrieval, prompt, and policy evaluations remain learning features of the workbench, separate from software verification. Label nondeterministic model outputs and explain how to interpret comparisons.

## 20. Operational and safety guidelines

- No required cloud services; downloading model weights/dependencies may require internet during setup.
- Docker Compose runs the stores in the `core` profile and the optional collector in `observability`. Training runs in a separate native Python environment. Start only needed services and use measured runtime metrics rather than workstation specifications.
- Configuration via `.env.example` with no real secrets. Restrict uploads, file paths, and subprocesses. Consequential actions require approval.
- Don't log passwords, API keys, private document content, or unredacted PII. Provide configurable retention/deletion.
- Use migration scripts, health endpoints, backups for registries, and graceful failure when Ollama is unavailable.
- Show actual GPU/RAM/latency metrics only when collected; never fabricate telemetry.
- Keep API and model-provider adapters swappable for future experiments.

## 21. Agent execution instructions

When given this file, an implementation agent should:

1. Read the whole spec and inspect existing repository files; do not overwrite working features.
2. Produce an architecture decision record (ADR) for major choices and a phase-specific task checklist.
3. Implement **one phase at a time** with a working backend, a UI or CLI, inspectable traces where available, and a short local walkthrough.
4. Maintain interfaces and versioned event schemas so later phases can plug in without rewrites.
5. Run the actual application locally and inspect the result; state what could not be verified.
6. Document concise Ubuntu setup commands, model downloads, configurable device selection, and service startup. Never include workstation-specific GPU/VRAM specifications.
7. Update the feature matrix, `PHASES.md`, phase README, relevant page workflow Markdown, and central `WORKFLOWS.md` when affected; provide a short demo and known limitations after each phase.
8. Do not perform destructive filesystem operations, install unknown external tools, or connect cloud accounts without explicit user approval.
9. Ask only when a missing decision blocks a safe implementation; otherwise choose a simple documented default.

### Definition of done for every module

A module is complete only when it has: a functional API, a real local UI or CLI demonstration, typed contracts, persistent/configured state where applicable, observable execution events, error handling, a concise phase README, an updated per-page workflow Markdown, any necessary central workflow update, valid relative links, and an exercise learners can reproduce.

---

**Guiding principle:** The purpose is not to create the smartest chatbot. It is to make the **entire GenAI and agentic architecture understandable, observable, configurable, reproducible, and locally executable**, without hardcoded machine specifications.
