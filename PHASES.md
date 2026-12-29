# Phases

Start with [Phase 01](phases/01-local-infrastructure/README.md) and work through the guides in order. Each phase explains a new GenAI concept and builds on the same local setup. A status of `verified` requires running the real local walkthrough and recording its results. Do not advance while the previous phase has an open gate. See [verification evidence](IMPLEMENTATION_STATUS.md).

Run the commands from the same project root and keep configuration in its root `.env`. Use a phase guide to learn the feature and see an expected result or the [workflow index](WORKFLOWS.md) to look up a particular action later. Optional components are enabled only by the phases that need them.

The workbench ships all phases together, so it may show controls you have not configured or learned yet. Each walkthrough covers the feature introduced in that phase. Check **Limits and Defaults** in each guide for settings that affect the exercise. Follow **Use in Chat and Traces** where applicable, and use **Next** for connections that come later.

| Phase | Requires | Status | Exit evidence |
| --- | --- | --- | --- |
| [01 Local Infrastructure](phases/01-local-infrastructure/README.md) | Ubuntu | `verified` | Fresh setup passed bootstrap, database and model health checks, and restart persistence. |
| [02 Local Inference and UI](phases/02-local-inference-and-ui/README.md) | 01 | `verified` | The local API streamed and saved a real Ollama response, reported model availability and load state, and saved model-derived or explicit output budgets. Missing configuration fails clearly. |
| [03 Document Sync](phases/03-document-sync/README.md) | 02 | `verified` | A real worker parsed uploads and inbox edits, retained the active version on failure, and persisted retry and deletion history. A saved upload also completed with the on-demand worker. |
| [04 Advanced RAG](phases/04-advanced-rag/README.md) | 03 | `verified` | A pulled Ollama chat tag directly reranked indexed passages. Document Chat generated explanations from one passage with exact citation offsets; replacement, deletion, and purge excluded stale versions. |
| [05 Prompt Lifecycle](phases/05-prompt-lifecycle/README.md) | 04 | `verified` | Local checks covered prompt comparison, pinned traces, promotion, rollback, and RAG with the System prompt alone. |
| [06 Evaluations](phases/06-evaluations/README.md) | 05 | `verified` | The worker ran automatic and manual Ollama comparisons, pinned dataset defaults, and froze RAG evidence for all-document and one-document scopes without promotion. |
| [07 Semantic Cache](phases/07-semantic-cache/README.md) | 06 | `verified` | Exact and semantic hits skipped inference. The formerly unapproved document generated a cited answer, then returned it unchanged on scoped lookup and repeat. |
| [08 Fine-Tuning](phases/08-fine-tuning/README.md) | 07 | `verified` | Bundled and checked public causal text bases trained on CPU. Model Lab accepts mapped datasets, runs one job at a time, and scores validation and test separately. An approved version generated a Chat reply with its artifact digest in the trace. |
| [09 Guardrails](phases/09-guardrails/README.md) | 08 | `verified` | Local checks covered policy comparison and promotion, Redis invalidation, blocked retrieval and inference, redacted Ollama output, and saved Chat policy spans. |
| [10 Unified Observability](phases/10-unified-observability/README.md) | 09 | `verified` | Fresh local service volumes run the integrated workbench and preserve exact version lineage across replay and restart. |

Planning docs and empty directories are not implementation. Each phase guide names the code owner, workflow, and planned verification before implementation begins.