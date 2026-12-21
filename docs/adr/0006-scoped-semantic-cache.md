# ADR 0006: Scoped Semantic Cache

**Status:** Accepted in [Phase 07](../../phases/07-semantic-cache/README.md).

**Context:** Learners need to see genuine reuse on their indexed documents without treating similarity as answer correctness or assuming that every answer is safe to retain.

**Decision:** Keep model-only (`chat:local`) and RAG caches separate. Cache Lab requires explicit model-only or single-document selection; unfiltered RAG uses `rag:all`. A database-instance and namespace fingerprint binds model, rendered prompt versions, decoding, and any retrieval, permission, and source lineage to Redis exact keys. Governed local Chat defaults to independent cached turns. A completed eligible model-only reply can be reused for the identical question without a recognized question frame. Semantic matches still need the question-frame gate and a content-free Qdrant collection per embedding identity. The local grounded cache policy replaces the public source-hash allowlist: all active compatible indexes are candidates, but only generated answers that pass citation, policy, and sensitivity checks are written. System-only RAG tracks the System prompt without tracking the unused Document prompt. The new policy uses distinct lineage; old entries are not reused. Ordinary traces do not store answer or evidence text.

**Decision:** Version document pointers, relevant prompt activation, and default layout in PostgreSQL transactions. Invalidate by revision rather than synchronizing deletes across Redis and Qdrant. Redis expiry bounds answer retention; stale points cannot authorize reuse without a current Redis entry and matching active lineage. Cache failures miss rather than changing the normal generation path.

**Decision:** Confirmed per-entry removal deletes the Redis response first and cleans the corresponding Qdrant candidate. Removing an invalidation from the UI hides only its history record, preserving both the monotonic revision and idempotent replay.

**Consequences:** Recognized paraphrases can skip inference, but broader rewording is intentionally a miss. The cache reports real scoped outcomes and offers labeled false-hit measurement. [Phase 09](../../phases/09-guardrails/README.md) binds entries to the active policy revision. The cache has no multi-user sharing or general intent classifier.

**Apply this decision:** Use [Cache Lab](../workflows/cache-lab.md) to generate an eligible reply, then look it up with the same model, prompt, scope, and budget. Compare a repeat, a supported paraphrase, and a question with a changed qualifier. When you need to retire earlier answers, invalidate the narrowest applicable scope; hiding a history row does not undo that invalidation.