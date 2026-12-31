# Architecture

The [lab specification](../LOCAL_AGENTIC_AI_LAB.md) defines the product. This layout assigns each part one home while the [phases](../PHASES.md) add to the same stack. See the [monorepo decision](adr/0001-incremental-monorepo.md) and [workflow index](../WORKFLOWS.md).

## Repository Layout

```text
apps/                 api (FastAPI), web (React/TypeScript), worker (jobs)
packages/             core, inference, documents, retrieval,
                      prompts, caching, governance, evaluation, training, observability
infra/                compose, migrations, config
training/             datasets, requirements.txt, local adapters
scripts/              host setup, probes, migrations, model provisioning
docs/                 architecture, documentation map, adr, workflows
phases/               numbered learning guides; no production code
examples/             small, labeled usage examples
```

Use the [README](../README.md#project-structure) to find entry points. The FastAPI-generated contract at `http://127.0.0.1:8000/docs` describes the running routes; the versioned payloads are defined with their [domain code](../packages/). Phase guides and [workflows](../WORKFLOWS.md) own executable walkthroughs, so experiments do not need a separate implementation tree.

The read-only [guide route](../apps/api/guides.py) renders project Markdown for workbench Help with `markdown-it-py`. It resolves relative links to other guides and published source files and opens links in new tabs. Local settings, managed artifacts, and paths outside the publication scope are not served.

## Runtime Paths

- **Ask:** The browser submits a typed Chat request. The API checks policy, optionally looks up an eligible cache answer, and otherwise runs retrieval and the selected generator as needed. Grounding and output policy decide what can be delivered. Server-sent events carry live output and stage metadata; the saved trace pins versions without storing the conversation.
- **Change data:** The API queues document, evaluation, or training work. A worker claims the job, records progress, and commits the new active version or report only when its required steps finish. A document replacement preserves its identity but changes the active version and associated index lineage.
- **Investigate:** Operations joins the saved artifact or source versions, run links, and recorded spans. It does not infer a relationship from matching timestamps or treat missing telemetry as zero.

## Component Ownership

- The web app talks to versioned FastAPI contracts and receives real workflow events over SSE. API and worker call shared Python domain modules; the web app does not connect directly to databases or model providers.
- `core` owns configuration and cross-domain contracts; `observability` owns event storage and run snapshots. Document versions, permissions, model/prompt/policy versions, and index configuration follow every relevant workflow.
- Inference discovers each generator's output budget and sampling bounds, then resolves them after model selection. Chat and cache lookup share the output budget; evaluations freeze both settings. Saved replays keep their original settings. The reranker's structured scoring limits and training dataset token limits are separate.
- PostgreSQL stores metadata, versions, workflow state, and traces. Qdrant stores compatible index versions and semantic cache candidates; Redis handles exact cache and expiry. Documents and large artifacts are stored locally by reference. Inactive versions are excluded from normal retrieval.
- [Phase 03](../phases/03-document-sync/README.md) adds a PostgreSQL document queue and registry. A separate worker drains and reconciles the configured inbox. File bytes and parsed text live in a private content-addressed store; document jobs reuse the run and event tables with their own typed payloads. See [ADR 0002](adr/0002-document-jobs-local-artifacts.md).
- [Phase 04](../phases/04-advanced-rag/README.md) extends the worker with chunking, local embedding, Qdrant staging, and verification before activation. Ollama automatically places the embedding model. Search can rerank with a pulled text-generation tag through Ollama, validating one relevance judgment per passage. Ordinary document Chat selects one passage from the shortlist and gives the local generator one supporting excerpt. It validates citations against current source spans and saves the ranked candidates and grounding version without document text. See [ADR 0003](adr/0003-versioned-local-retrieval.md).
- Knowledge Base maintenance uses the same worker queue. PostgreSQL stores the default chunk strategy, which changes only after a verified rebuild. A confirmed purge deletes local registry and index rows while saving the list of scoped vectors and managed artifacts to remove. Retry uses that list and protects new uploads. Inbox originals and trace history remain. The embedding inventory combines PostgreSQL lineage with exact Qdrant counts.
- The [Models screen](workflows/model-and-training.md) discovers installed Ollama tags and separates chat, embedding, and reranker roles. Selecting and loading a reranker changes live API requests; the worker keeps its configured default. Rerank traces, cache, and replay use the installed tag digest and scoring protocol revision. The embedding identity still comes from shared API and worker configuration; loading a tag does not switch index compatibility.
- [Phase 05](../phases/05-prompt-lifecycle/README.md) adds the PostgreSQL prompt registry and [Prompt Lab](workflows/prompt-lab.md). Chat renders the active version or a pinned local trial version, preserving render lineage in SSE and PostgreSQL. Approval binds to the active revision, and candidate saves can record comparison requests for the later evaluation worker. See [ADR 0004](adr/0004-versioned-prompt-registry.md).
- [Phase 06](../phases/06-evaluations/README.md) consumes comparison requests in the existing worker. PostgreSQL owns immutable datasets, route defaults pinned on prompt events, versioned snapshots, and pair checkpoints. The [Evaluation Studio](workflows/evaluations.md) reads progress and reports; the worker reuses local chat and shares one bounded retrieval result per pair over all compatible indexes or a selected document. See [ADR 0005](adr/0005-local-evaluation-comparisons.md).
- [Phase 07](../phases/07-semantic-cache/README.md) adds opt-in local model-only and scoped RAG reuse. Redis holds bounded, expiring answers; Qdrant proposes semantic candidates; PostgreSQL owns scoped revisions and decision history. Reuse requires current index and prompt lineage, valid citations, and applicable policy checks. Chat keeps cache entries separate when governance is off. The governed read-only lookup returns the stored answer and any citations, not new inference. See [Cache Lab](workflows/cache-lab.md) and [ADR 0006](adr/0006-scoped-semantic-cache.md).
- [Model Lab](../phases/08-fine-tuning/README.md) fine-tunes a bundled GPT-2 base or a checked public causal text checkpoint with LoRA. The API previews bounded JSON samples with the same record-to-text mapper the worker uses. A PostgreSQL queue lock admits one job at a time and pins the base, settings, dataset digest, mapping, and split plan. A native worker validates and indexes text rows on disk, trains in batches, and reports separate validation and test results. Approved variants use the shared Chat and evaluation pipeline with pinned artifact digests and run isolated CPU inference. Exports ship verified weights; deletion preserves training evidence. See [ADR 0008](adr/0008-offline-training.md).
- [Phase 09](../phases/09-guardrails/README.md) adds a PostgreSQL policy registry and [Governance Studio](workflows/governance.md). Opted-in Chat pins the active policy before cache, retrieval, or inference, and checks outgoing answers. Opted-out Chat skips both policy stages and cannot use governed cache entries or replay. Prompt comparisons pin the same revision for both arms. Activation records an audit event and advances the cache revision atomically. See [ADR 0009](adr/0009-versioned-guardrails.md).
- [Phase 10](../phases/10-unified-observability/README.md) adds [Operations](workflows/operations.md) over existing Chat, document, training, and evaluation histories. Cache invalidations recorded during document jobs link to the originating run in the same transaction; an index ID resolves to its registered document and version. The worker publishes a lease heartbeat, and exports project allowlisted fields and measured spans. Confirmed Chat replay verifies re-entered input and pinned artifacts and uses the existing policy and inference path without cache access. See [ADR 0010](adr/0010-local-operation-lineage.md).
- Operations reset requires typed confirmation, an idle API, and stopped workers. It rebuilds only the explicitly owned PostgreSQL schema objects from the migrations and clears owned vector IDs, Redis namespaces, and managed artifact files. It preserves configured inbox originals and runtime models. See the [reset workflow](workflows/operations.md#reset-lab-data).
- The [PostgreSQL baseline](../infra/migrations/0001_baseline.sql) creates the final tables, constraints, indexes, and triggers. Chat, document sync, and training are the only kinds in the shared run table. A separate [seed migration](../infra/migrations/0002_seed_defaults.sql) creates the bundled prompts, evaluation datasets and defaults, cache instance, and initial policy. The runner refuses migration histories from the retired incremental chain.
- Compose owns shared services in the `core` profile; native Ollama is the default model runtime. API inference can be selected explicitly without switching local embedding, reranking, or training to a remote provider. The native training worker is optional and does not block core startup. The opt-in `observability` profile receives manually exported OTLP traces on loopback; the core never depends on it.
- Security boundaries are incremental: scope document and cache access before the governance UI, and require confirmation for consequential changes. Default to loopback; require explicit controls before exposing services beyond it.

## Target Run Contract

[Phase 01](../phases/01-local-infrastructure/README.md) provides host bootstrap and the database lifecycle. Bootstrap checks tools and initializes local configuration without installing system packages or weights. Core services publish only on loopback and use project-scoped volumes. [Phase 02](../phases/02-local-inference-and-ui/README.md) adds `make migrate`, `make api`, and `make web`. The web dev server proxies over loopback. FastAPI streams answers and events; PostgreSQL stores versioned trace metadata, not conversation text.

For saved document and evaluation jobs, the API supervises a short-lived native worker under the same advisory lease used by `make worker`. Set `WORKFLOW_WORKER_MODE=manual` to disable automatic starts. Only the standalone worker watches the inbox continuously. Cache Lab, Prompt Lab, and new evaluations use the compatible Models selection or an eligible default. Local generation loads the selected model on demand. Chat uses active prompt versions managed in Prompt Lab.

Model Lab checks public Hub bases in a short-lived helper from the isolated training environment. A check reads metadata and the pinned config; only confirmed training downloads weights. The optional training worker can start on submission, retry, or comparison, and saved variants reload locally. Set `TRAINING_HF_DOWNLOADS=0` for an offline lab. Verify phases through the [final integration walkthrough](../phases/10-unified-observability/README.md).

## Bedrock Workflow Mapping

The lab reproduces selected [Amazon Bedrock](https://docs.aws.amazon.com/bedrock/latest/userguide/what-is-bedrock.html) workflows with local components. It is not a Bedrock SDK endpoint or an AWS service emulator. The loopback, single-user deployment does not provide IAM, managed capacity, private endpoints, or cross-Region inference.

| Bedrock workflow | Local equivalent | Deliberate limit |
| --- | --- | --- |
| Model catalog and inference | [Models and Chat](workflows/model-and-training.md) discover and run installed models. | No AWS model catalog, service scaling, or Converse/Invoke compatibility. |
| Knowledge Bases | [Knowledge Base](workflows/knowledge-base.md) and [Retrieval Lab](workflows/retrieval-lab.md) ingest local sources and return versioned citations. | Local files and inbox only, not S3 or managed connectors. |
| Prompt Management | [Prompt Lab](workflows/prompt-lab.md) versions templates, runs pinned trials, and supports approval and rollback. | Version IDs and lifecycle are local. |
| Model evaluation | [Evaluation Studio](workflows/evaluations.md) runs paired comparisons with frozen inputs and explicit labels. | No managed human evaluation or hosted judge. |
| Model customization and import | [Model Lab](workflows/model-and-training.md) trains small profiles, exports model weights, and serves approved causal checkpoints with merged or separate adapters. | No managed training or arbitrary model imports. |
| Guardrails | [Governance Studio](workflows/governance.md) previews, compares, and applies versioned input and output rules. | Local detectors do not have feature or accuracy parity with managed policies. |
| Invocation monitoring | [Operations](workflows/operations.md) links runs, compares traces, and exports measured spans. | No CloudWatch publishing or AWS audit integration. |

[Cache Lab](workflows/cache-lab.md) reuses eligible completed answers. Bedrock prompt caching instead reuses model input context; the two features are not equivalent. Bedrock Agents and Flows are outside the ten implemented workflows.