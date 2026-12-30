# Operations

**[Phase 10](../../phases/10-unified-observability/README.md). Trigger:** Open [Operations](http://127.0.0.1:5173/operations) to inspect recent workflows, or follow a run link from Chat, Knowledge Base, Evaluation, Cache, Governance, or Model Lab. Setup and the complete local walkthrough are in the phase guide.

## Read and Compare

Filter the latest 50 runs by **Workflow** and optionally by document, or paste a run ID and choose **Open run**. **Clear document filter** removes the document scope from both the view and its URL. The timeline shows up to 200 recent events, preserves success, skip, and failure status, and links retry and replay runs to their originals. Document runs show previous and replacement versions, active indexes, and invalidations recorded in the same transaction. Evaluation links use its frozen index-to-version map; cache hit links use the answer's origin run. A document filter follows recorded references, not timestamp proximity. Old invalidations without a recorded origin are not attributed retroactively.

Use **Compare with** to compare two runs of the same kind, or open a replay's source to see differences in recorded fields and stages. Select **No comparison** to clear the second run. Export sanitized JSON or CSV from the view. OTLP JSON includes only spans with recorded starts and ends, so some workflows have none. No exporter adds message text, answer text, retrieved passages, or replay verification data. Use **Open workflow** for the owning studio's full report. **Service health** opens Infrastructure. Operations reports worker readiness, API process CPU time, and peak resident memory (RSS) on Linux, not whole-host or GPU telemetry. Missing measurements are unavailable, not zero.

**Read skips in order:** Start with input policy, then provider and cache. An input hold prevents downstream work; a cache hit skips generation and links to the original run; empty retrieval evidence can produce abstention without generation. A failed stage has a recorded reason. If a citation or evaluation points to an old version, follow its recorded index and document IDs rather than assuming it used the current source.

## Replay and Failures

Replay is available for a newly recorded, successful local Chat with verifiable input and pinned model, prompt, and policy. Cache hits, prompt trials, older unverifiable runs, and earlier replays are excluded. Enter the original input in the same order, choose the replay mode, and explicitly confirm. The API checks a private verifier rather than storing the original messages with the trace. It verifies the recorded local model build, prompt, current policy revision, and, for grounded runs, the active indexes and ranked evidence before inference. It refuses to substitute versions or reuse a cache answer. The current input and output policy checks still run.

A replay creates a separate linked run; duplicate requests with the same UUID `Idempotency-Key` return the same run. Its stream includes metadata, not answer text. **Simulate provider unavailable** records a request-scoped failure and downstream skips without disrupting the provider. Changed or missing dependencies are reported separately. If a recorded source version was replaced or retired, replay reports `replay_evidence_changed`; start a new Chat run to use current sources. Chat runs with governance off are not eligible. Replay never repeats writes such as document sync, prompt activation, or training. Use the retry or compare actions in the owning studio for those workflows.

## Reset Lab Data

**Danger zone > Reset lab data** permanently removes the current lab's run history, uploaded and indexed content, cache entries, trained weights and checkpoints, datasets, and custom prompts and policies. Bundled prompt, dataset, and permissive policy defaults are restored. Inbox originals, downloaded models, the environment, and unrelated database, Redis, and Qdrant data are not removed. Automatic inbox import stays paused until a manual scan resumes it.

This lab-wide reset uses the same [schema and seed migrations](../../README.md#postgresql-baseline) as a fresh setup, then clears the managed files and search data it found in the prior registry. Recreating PostgreSQL alone does not perform that cleanup.

Stop `make worker` and any training worker, close other lab tabs, and use only one API process for this database. Confirm by typing `DELETE ALL`. The API refuses reset while an active request or worker lease is present. `POST /api/operations/reset` accepts `{"confirmation":"DELETE ALL"}`. If reset fails after cleanup begins, keep the workers stopped, restore service availability, and retry. External store and file deletion cannot be rolled back across services.

## Optional Collector

From the project root, start the loopback OpenTelemetry Collector only when needed. Its default port is `4318` (override via `OTLP_HTTP_PORT` before startup). Substitute a saved run UUID in `RUN_ID` when using this example:

```bash
docker compose --project-directory . -f infra/compose/compose.yaml --profile observability up -d otel-collector
curl -fsS "http://127.0.0.1:8000/api/operations/runs/$RUN_ID/otlp" |
	curl -fsS -H 'Content-Type: application/json' --data-binary @- http://127.0.0.1:4318/v1/traces
docker compose --project-directory . -f infra/compose/compose.yaml logs otel-collector
```

The [collector configuration](../../infra/config/otel-collector.yaml) receives HTTP traces and reports them through its local debug exporter. There is no automatic forwarding or external account. Stop it with the same Compose command and `stop otel-collector` in place of `logs otel-collector`. The OTLP payload was verified locally; collector ingestion was not exercised in the core gate.

**API:** `GET /api/operations/runs`, `GET /api/operations/runs/{run_id}`, `GET /api/operations/runs/{run_id}/otlp`, `GET /api/operations/status`, and `POST /api/runs/{run_id}/replay`. The last requires `messages`, `confirm: true`, and a UUID `Idempotency-Key`; `fault: "provider_unavailable"` is optional. [Observability](../../packages/observability/) owns these contracts, [inference](../../packages/inference/) owns execution, and the [web view](../../apps/web/src/operations.tsx) renders the timeline and comparison.