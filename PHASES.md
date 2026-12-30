# Phases

Start with [Phase 01](phases/01-local-infrastructure/README.md) and work through the guides in order. Each phase introduces a new GenAI concept in the same application. The **Requires** column tells you what should already work before you start. A status of `verified` refers to the scoped local walkthrough, not every available model or setup. See the [verification evidence](IMPLEMENTATION_STATUS.md#evidence) for what was run and what was not.

Run commands from the directory containing the [Makefile](Makefile) and keep machine-specific settings in its root `.env`. Keep the same data stores and artifact directories unless a walkthrough calls for a disposable lab. Use the phase guide for prerequisites and an expected result, and the [workflow index](WORKFLOWS.md) to look up a task later.

The first `make migrate` creates the [shared PostgreSQL baseline](README.md#postgresql-baseline) for all ten phases. The phase order is the learning order, not a series of separate databases or SQL upgrades.

The workbench ships all phases together, so it may show controls you have not configured yet. In each guide, follow setup first, run the walkthrough, and compare the result with the exit check. **Limits and Defaults** explains constraints; **Use in Chat and Traces** connects the feature to a real request where applicable. **Next** points to the feature that builds on it.

Already running the lab? Use [Workflows](WORKFLOWS.md#common-paths) to find a task or the [read-only Operations walkthrough](phases/10-unified-observability/README.md#use-in-chat-and-traces) to inspect saved results. Use a disposable lab for examples that change active versions, delete data, or simulate a failure.

| Phase | Requires | Status | Exit evidence |
| --- | --- | --- | --- |
| [01 Local Infrastructure](phases/01-local-infrastructure/README.md) | Ubuntu | `verified` | Fresh setup passed bootstrap, database and model health checks, and restart persistence. |
| [02 Local Inference and UI](phases/02-local-inference-and-ui/README.md) | 01 | `verified` | The local API streamed and saved a real Ollama response, reported model availability and load state, and saved model-derived or explicit output budgets. Missing configuration fails clearly. |
| [03 Document Sync](phases/03-document-sync/README.md) | 02 | `verified` | A real worker parsed uploads and inbox edits, retained the active version on failure, and persisted retry and deletion history. A saved upload also completed with the on-demand worker. |
| [04 Advanced RAG](phases/04-advanced-rag/README.md) | 03 | `verified` | A pulled Ollama chat tag directly reranked indexed passages. Document Chat generated explanations from one passage with exact citation offsets; replacement, deletion, and purge excluded stale versions. |
| [05 Prompt Lifecycle](phases/05-prompt-lifecycle/README.md) | 04 | `verified` | Local checks covered prompt comparison, pinned traces, promotion, rollback, and RAG with the System prompt alone. |
| [06 Evaluations](phases/06-evaluations/README.md) | 05 | `verified` | The worker ran automatic and manual Ollama comparisons, pinned dataset defaults, and froze RAG evidence for all-document and one-document scopes without promotion. |
| [07 Semantic Cache](phases/07-semantic-cache/README.md) | 06 | `verified` | Exact and semantic hits skipped inference. An indexed upload generated a cited answer and returned it unchanged on scoped lookup and repeat. |
| [08 Fine-Tuning](phases/08-fine-tuning/README.md) | 07 | `verified` | Bundled and checked public causal text bases trained on CPU. Model Lab previews mapped JSON, runs one job at a time, and scores validation and test separately. An approved version generated a Chat reply with its artifact digest in the trace. |
| [09 Guardrails](phases/09-guardrails/README.md) | 08 | `verified` | Local checks covered policy comparison and promotion, Redis invalidation, blocked retrieval and inference, redacted Ollama output, and saved Chat policy spans. |
| [10 Unified Observability](phases/10-unified-observability/README.md) | 09 | `verified` | Fresh local service volumes run the integrated workbench and preserve exact version lineage across replay and restart. |

For maintainers, keep changes in phase order. Each guide links its implementation and workflow; record new verification and its limits before closing a phase gate.