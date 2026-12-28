# ADR 0005: Local Evaluation Comparisons

**Status:** Accepted in [Phase 06](../../phases/06-evaluations/README.md).

The shared worker's on-demand drain mode also claims comparison requests and resumes saved evaluation runs under the same lease and checkpoint rules. See [ADR 0002](0002-document-jobs-local-artifacts.md) for worker ownership.

**Context:** Learners need a real comparison after saving a candidate, using the same evidence and model settings without activating the candidate or sending their library to a remote service.

**Decision:** The existing local worker consumes the Phase 05 prompt outbox into a PostgreSQL evaluation queue, uniquely keyed by event ID. It runs immutable dataset and prompt versions through the shared local inference path, pins model and retrieval lineage and decoding settings, and supplies the same retrieval result to both arms. An unspecified output budget is resolved from the generator before freezing, never mid-comparison. A pair is checkpointed atomically and an interrupted worker resumes from the next unsaved pair. Retry keeps a frozen snapshot and reports mismatches explicitly. Approval stays in the prompt registry.

**Decision:** Use labeled cases and deterministic checks first, not an uncalibrated judge. Seed the reproducible Chat and hash-pinned RAG fixtures as defaults. Allow one immutable dataset version per route as the automatic default, pinned in the same PostgreSQL transaction as the prompt event. A custom RAG dataset uses all compatible indexes or one document; a manual run can override the saved scope. Manual RAG comparisons can pin additional per-arm System versions, without replacing the built-in grounding rules. Reports store rank, provenance, and redacted prompt construction, but omit outputs from custom documents and do not duplicate document passages.

**Consequences:** Comparisons report actual outputs, case regressions, errors, run lineage, and tradeoffs instead of invented metrics. The user controls dataset size; larger jobs may compete for CPU with chat. Local sampling output is not guaranteed identical. Later phases add evaluations for their own routes and invalidations rather than simulate them now.

**Current use:** [Evaluation Studio](../workflows/evaluations.md) compares either an installed Ollama model or an approved trained causal variant for both arms. Compare against a scoped dataset to pin the document evidence you mean to evaluate. Use the report to review, then make an explicit approval or promotion decision in Prompt Lab. A retry preserves the frozen configuration; changed inputs call for a new comparison.