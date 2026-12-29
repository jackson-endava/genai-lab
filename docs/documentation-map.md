# Documentation Map

[Phase READMEs](../PHASES.md) belong to the phase implementer. Update the relevant phase guide and workflow whenever code, API, UI, configuration, or schemas change. Update the [system workflow index](../WORKFLOWS.md) and [architecture](architecture.md) for cross-workflow changes, and record verification in [implementation status](../IMPLEMENTATION_STATUS.md).

| Document | Primary question |
| --- | --- |
| [README](../README.md) | What can I do with the lab, what runs where, and how do I start it? |
| [Specification](../LOCAL_AGENTIC_AI_LAB.md) | What is in scope, and what requirements must the lab meet? |
| [Phases](../PHASES.md) and [workflows](../WORKFLOWS.md) | Which lesson comes next, or which guide describes the task at hand? |
| [Architecture](architecture.md) and [implementation status](../IMPLEMENTATION_STATUS.md) | Which component owns a responsibility, and what behavior has been verified? |
| [Lab guides](http://127.0.0.1:5173/api/guides/README.md) | Where can I read the guides and open their links in new browser tabs? |

| Workflow | Ownership | Update when |
| --- | --- | --- |
| [Infrastructure](workflows/infrastructure.md) | 01; Ubuntu scripts and infra | Tools, versions, Compose, model setup, or health probes change. |
| [Chat and Traces](workflows/chat-and-traces.md) | 02; web, API, inference, observability | Provider precedence, streaming, or trace contracts change. |
| [Knowledge Base](workflows/knowledge-base.md) | 03-04; documents, worker, API and web | Inbox rules, job or artifact contracts, parsing, version activation, deletion, reindexing, or retries change. |
| [Retrieval Lab](workflows/retrieval-lab.md) | 04; retrieval, API and web | Chunking, embedding, rank comparison, reranking, or citation provenance changes. |
| [Prompt Lab](workflows/prompt-lab.md) | 05-06; prompts, inference, API, and web | Version schema, approval and rollback, comparisons, trial and render tracing, or evaluation handoff changes. |
| [Evaluation Studio](workflows/evaluations.md) | 06; evaluation, worker, inference, API, and web | Datasets, frozen inputs, scoring, triggers, progress, retries, or reports change. |
| [Cache Lab](workflows/cache-lab.md) | 07; caching, inference, API, and web | Keys, eligibility, privacy, TTL, lineage, invalidation, audit, or trace changes. |
| [Model and Training Lab](workflows/model-and-training.md) | 02, 04, 08; inference, retrieval, training, worker, API and web | Model inventory, local load state, datasets, training recipes, or artifact comparisons change. |
| [Governance Studio](workflows/governance.md) | 09; governance, API, inference, caching, evaluation, and web | Detectors, versions, comparisons, activation, enforcement or policy trace fields change. |
| [Operations](workflows/operations.md) | 10; observability, inference, API, web, and infra | Replay, exports, worker readiness, or cross-workflow joins change. |

For new pages, add a workflow, a row here, a link from its owning phase, and a link in UI help. Each guide covers trigger, stages and decisions, version effects, invalidation, failure or retry, and links to implementation. Document planned UI routes and commands as planned, not as successful demos.

The workbench's Help button opens the rendered workflow. Relative links still work in GitHub and editor previews, where the viewer controls tab behavior. The raw workflow text remains available at `/api/help/{guide}`.

## Decisions and Fixtures

The [incremental monorepo](adr/0001-incremental-monorepo.md) decision applies across phases. Domain decisions cover [document jobs](adr/0002-document-jobs-local-artifacts.md), [retrieval](adr/0003-versioned-local-retrieval.md), [prompts](adr/0004-versioned-prompt-registry.md), [evaluations](adr/0005-local-evaluation-comparisons.md), [cache](adr/0006-scoped-semantic-cache.md), [training](adr/0008-offline-training.md), [guardrails](adr/0009-versioned-guardrails.md), and [operations](adr/0010-local-operation-lineage.md). Use these for rationale; use the phase and workflow guides for current procedures.

[The Bedrock study note](../examples/bedrock-study-note.md), [Cache Lab fixture](../examples/cache-bedrock-activities.md), and [Model Lab synthetic PII sample](../training/datasets/pii-detection-v1.json) are application inputs. Reuse an unmodified copy when a walkthrough or dataset depends on its bytes. The live API schema is generated from code rather than maintained as a separate document.