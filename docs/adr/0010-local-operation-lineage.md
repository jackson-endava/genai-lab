# ADR 0010: Local Run Lineage and Chat Replay

**Status:** Accepted in [Phase 10](../../phases/10-unified-observability/README.md).

**Context:** The workbench needs a shared way to compare workflows and trace which version a run used, without cloning domain histories, collecting private text, or repeating side effects.

**Decision:** Read the existing PostgreSQL run and event stores through a bounded Operations projection. Record the originating document run with its cache invalidation transaction, and join evaluation and cached indexes by their registered ownership. Bind worker readiness to a fresh heartbeat from the current lock holder. Export only allowlisted metadata; produce OTLP spans only when their starts and ends were measured. Keep the collector separate and optional.

For eligible local Chat only, atomically store a private keyed verifier of ordered messages. A confirmed idempotent replay checks re-entered messages and the recorded prompt, model digest, device, sampling, active policy revision, and retrieval lineage. It runs the existing guards and local inference, skips cache, and links the new run to the original. A provider failure exercise affects that request alone.

**Consequences:** No raw messages or answers are added to trace storage. Old runs without a verifier cannot replay; older invalidations without a recorded origin remain unlinked. Changed or retired dependencies stop replay rather than silently substitute a version. Replay is not guaranteed to reproduce an answer byte for byte and does not repeat document, policy, prompt, or training mutations.

**Reset decision:** Require typed confirmation and a single idle API, and take PostgreSQL worker/migration leases before destructive work. Rebuild only allowlisted lab schema objects using the existing migrations, not the database. Delete Redis keys by cache instance, vector points by recorded ownership, and managed files by artifact references. Preserve inbox originals and pause watching until a manual scan. External deletions are retryable, but cannot commit or roll back with PostgreSQL.

**Apply this decision:** In [Operations](../workflows/operations.md), follow the exact index and version IDs from a source change to its evaluation and related Chat runs. Replay only an eligible, governed Chat with its original input. If the pinned source is no longer active, use a fresh Chat run rather than retrying the same replay.