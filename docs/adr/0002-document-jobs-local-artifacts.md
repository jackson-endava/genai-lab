# ADR 0002: Document Jobs and Local Artifacts

**Status:** Accepted for [Phase 03](../../phases/03-document-sync/README.md).

**Context:** Document parsing and folder reconciliation outlive an HTTP request. A failed parse must not overwrite the previous active document, and job status must survive restarting the app.

**Decision:** Keep the ordered queue, version history, and active pointers in PostgreSQL. Reuse the Phase 02 run and event tables with a separate document run type. A single worker holds a database advisory lock and processes queued work in order. It records stage events as work happens and commits pointer changes with their events. On restart, it closes incomplete spans and resumes the job with hash checks against committed state.

**Files and trust:** Store original bytes and parsed text by SHA-256 under the private local artifact directory, not in event payloads. Treat file contents and names as untrusted. Folder scans read only supported regular files directly under the configured inbox. PDFs use PyMuPDF (AGPL or commercial licensing); text and Markdown are decoded as UTF-8. No document text is executed or passed to a model in this phase.

**Decision:** The API checks for saved pending work and starts the fixed native worker in drain mode when no worker holds the lease. Managed workers do not watch the inbox or outlive the API. `WORKFLOW_WORKER_MODE=manual` retains standalone ownership, and `make worker` supports continuous inbox scans.

**Consequences:** No extra queue infrastructure is needed, but one worker limits throughput. Retain PostgreSQL and the artifact directory together; the registry can point to missing files if only one is restored. Tombstones preserve artifacts and history. The initial workflow only parses files; [Phase 04](../../phases/04-advanced-rag/README.md) adds versioned indexes and a separate, explicitly confirmed permanent purge.

**Apply this decision:** An upload creates a saved job, not an immediately searchable source. Wait for activation in [Knowledge Base](../workflows/knowledge-base.md), inspect the failed stage if it does not switch, and keep the existing version until a new one succeeds. Retry an upload only when the original saved bytes are still correct; submit corrected bytes as a new upload otherwise.