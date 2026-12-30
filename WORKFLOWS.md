# Workflows

Use the [README quick start](README.md#quick-start) to launch the lab, then use these task guides from the same workbench. Each page links to its workflow in UI Help. For the order in which the features build on each other, see [Phases](PHASES.md). For dependencies and ownership, see [Architecture](docs/architecture.md) and [the documentation map](docs/documentation-map.md).

| Guide | First Phase | Flow |
| --- | --- | --- |
| [Infrastructure](docs/workflows/infrastructure.md) | 01 | Start the local stores, check Ollama inventory, and prepare the [PostgreSQL baseline](README.md#postgresql-baseline) before starting the API in Phase 02 |
| [Chat & Traces](docs/workflows/chat-and-traces.md) | 02 | Select a generator, stream a model-only reply, and inspect the saved trace |
| [Knowledge Base](docs/workflows/knowledge-base.md) | 03 | Queue uploads, syncs, and deletes; process saved jobs on demand or watch the inbox with a standalone worker |
| [Retrieval Lab](docs/workflows/retrieval-lab.md) | 04 | Filter active versions, compare dense/BM25/RRF with direct Ollama reranking, and inspect chunks and parent evidence |
| [Prompt Lab](docs/workflows/prompt-lab.md) | 05 | Save versions, diff and preview, run local chat or document-scoped trials, approve, promote or roll back; record comparison requests |
| [Evaluation Studio](docs/workflows/evaluations.md) | 06 | Choose a dataset version, compare prompts, distinguish regressions from execution errors, and export results |
| [Cache Lab](docs/workflows/cache-lab.md) | 07 | Warm eligible answers, inspect hits in Chat and Traces, and compare scope, expiry, invalidation, and audit results |
| [Model and Training Lab](docs/workflows/model-and-training.md) | 02, 08 | Choose a text base, preview and map JSON or use the synthetic PII example, train, review validation and test, and use approved models in Chat and evaluations |
| [Governance Studio](docs/workflows/governance.md) | 09 | Draft and preview local detectors, set literal redaction replacements, approve activation, and inspect decisions for governed Chat, which is on by default |
| [Operations](docs/workflows/operations.md) | 10 | Open and compare saved runs, filter by document, export sanitized traces, or deliberately replay an eligible Chat run |

## Common Paths

- **Answer from a source:** Upload and run the job in [Knowledge Base](docs/workflows/knowledge-base.md), verify its active index in [Retrieval Lab](docs/workflows/retrieval-lab.md), then use **Use documents** in [Chat & Traces](docs/workflows/chat-and-traces.md).
- **Change instructions:** Create a candidate in [Prompt Lab](docs/workflows/prompt-lab.md), review the comparison in [Evaluation Studio](docs/workflows/evaluations.md), then approve and promote explicitly in Prompt Lab.
- **Serve a trained version:** Train and approve in [Model Lab](docs/workflows/model-and-training.md#training), then choose the version in [Models](docs/workflows/model-and-training.md#local-models) for Chat or an evaluation.
- **Inspect without making changes:** Use **Lookup only** in [Cache Lab](docs/workflows/cache-lab.md) to check reuse without generating. In [Governance Studio](docs/workflows/governance.md), use **Decision preview** or open a saved run without activating a policy. In [Operations](docs/workflows/operations.md#read-and-compare), open a run to inspect its stages, recorded versions, and related runs without replaying it.
- **Recover a stopped service:** Start with [Infrastructure](docs/workflows/infrastructure.md) for store and provider readiness, then use the affected workflow guide. A ready service does not mean every feature is configured; for example, healthy Redis alone does not enable answer caching.

In governed Chat, input policy runs before cache lookup, scoped retrieval, and generation. On a document request without a cache hit, Chat selects one passage and validates the model's cited explanation before displaying it. A valid cache hit skips retrieval and generation but still runs applicable access and output checks. Chat with governance off skips policy checks and can use a separate cache; document requests still validate citations. Trace events capture executed, skipped, retried, and failed stages.