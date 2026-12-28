# ADR 0003: Versioned Local Retrieval

**Status:** Accepted in [Phase 04](../../phases/04-advanced-rag/README.md).

**Context:** The workbench needs comparable chunk layouts and local ranking without exposing documents to remote inference or returning stale content after a file changes.

**Decision:** PostgreSQL owns chunk lineage and the active document pointer. The worker stages and counts Qdrant vectors before committing the source version and index metadata. Search accepts only indexes compatible with the active version, chunker, Ollama model digest, and dimensions. Reindexing fills compatible indexes without changing the source version. Updating or deleting the source retires its previous versions from search, then removes their vectors. Historical artifacts remain accessible until a separately confirmed permanent purge.

**Decision:** Use an installed Ollama embedding tag such as `all-minilm:22m` for dense candidates. Let Ollama choose GPU placement with CPU fallback. The API and worker share the embedding identity. Grounded chat generates a structured answer from bounded excerpts, including full supported label-and-value blocks. The API binds references to current source offsets and checks evidence overlap, number tokens, and structured lists. It abstains or returns a labeled excerpt if generation cannot be validated. Traces hold lineage and timings, not document text.

**Decision:** [Select rerankers from Ollama's installed tags](../workflows/retrieval-lab.md#select-an-ollama-reranker), not a separate ONNX cache or an arbitrary server URL. Qwen3 text rerankers use native Ollama token probabilities; rank-pooling models reuse the readable Ollama GGUF in a private llama.cpp child process. Load and Unload share the Models interface. The API and worker record the installed tag digest and scoring protocol version, validate scores, and do not silently switch backends.

**Decision:** Permanent purge requires distinct typed consent. The worker commits the removal of document and index metadata, pauses the inbox watcher, and records scoped vector and artifact cleanup in the same transaction. The saved plan includes registered indexes and recorded staging IDs for interrupted writes. A failed cleanup resumes the original plan; it never takes a fresh snapshot of later uploads. The worker keeps referenced blobs and does not erase the inbox or drop shared stores.

**Consequences:** Compare reranking to RRF or disable it without changing the index. Changing the embedding model can require reindexing active sources. Citation validation preserves provenance, but content checks are conservative heuristics, not semantic proof. A small generator can fall back to an exact excerpt or abstain for a valid question.

**Current use:** [Retrieval Lab](../workflows/retrieval-lab.md) compares ranks without generating a chat answer. Use [Knowledge Base](../workflows/knowledge-base.md) to reindex unchanged documents for the configured embedding model. Grounded Chat accepts approved local causal variants from [Phase 08](../../phases/08-fine-tuning/README.md) as well as Ollama, with the same active-source and citation checks.