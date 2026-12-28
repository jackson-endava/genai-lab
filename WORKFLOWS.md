# Workflows

Use the [README quick start](README.md#quick-start) to launch the lab, then use these task guides from the same workbench. Each page links to its workflow in UI Help. For the order in which the features build on each other, see [Phases](PHASES.md). For dependencies and ownership, see [Architecture](docs/architecture.md) and [the documentation map](docs/documentation-map.md).

| Guide | First Phase | Flow |
| --- | --- | --- |
| [Infrastructure](docs/workflows/infrastructure.md) | 01 | Check prerequisites, provision, start, validate service/model health |
| [Chat and Traces](docs/workflows/chat-and-traces.md) | 02 | Select a generator, stream a model-only reply, and inspect the saved trace; later phase guides explain additional Chat controls |
| [Knowledge Base](docs/workflows/knowledge-base.md) | 03 | Queue uploads, syncs, and deletes; process saved jobs on demand or watch the inbox with a standalone worker |
| [Retrieval Lab](docs/workflows/retrieval-lab.md) | 04 | Filter active versions, compare dense/BM25/RRF with direct Ollama reranking, and inspect chunks and parent evidence |
| [Prompt Lab](docs/workflows/prompt-lab.md) | 05 | Save versions, diff and preview, run local chat or document-scoped trials, approve, promote or roll back; record comparison requests |
| [Evaluation Studio](docs/workflows/evaluations.md) | 06 | Version datasets, compare System and RAG/User prompts with the selected model, inspect scores, retry, and export |
| [Cache Lab](docs/workflows/cache-lab.md) | 07 | Warm eligible answers, inspect hits in Chat and Traces, and compare scope, expiry, invalidation, and audit results |
| [Model and Training Lab](docs/workflows/model-and-training.md) | 02, 08 | Train a bundled or checked public base, rename registered artifacts, export base/LoRA/trained weights, and select approved causal variants for Chat and evaluations |
| [Governance Studio](docs/workflows/governance.md) | 09 | Draft and preview local detectors, set literal redaction replacements, approve activation, and inspect decisions for governed Chat, which is on by default |
| [Operations](docs/workflows/operations.md) | 10 | Follow version lineage, compare and replay governed local Chat, export sanitized traces, or reset local lab data with confirmation |

**Choose a path:** To answer from a source, follow Knowledge Base, Retrieval Lab, then Chat and Traces. To change instructions, follow Prompt Lab, Evaluation Studio, and the explicit promotion action back in Prompt Lab. To serve a trained model, open Models after approving it in Model Lab, then use the selected generator in Chat or a comparison. Open Operations to follow the saved results across views.

In governed Chat, input policy runs before cache lookup, scoped retrieval, and generation. On a document request without a cache hit, Chat selects one passage and validates the model's cited explanation before displaying it. A valid cache hit skips retrieval and generation but still runs applicable access and output checks. Chat with governance off skips policy checks and can use a separate cache; document requests still validate citations. Trace events capture executed, skipped, retried, and failed stages.