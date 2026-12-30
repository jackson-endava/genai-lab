# Phase 03: Document Sync

**Goal:** Turn uploads and local folder changes into versioned documents you can inspect. **Status:** Verified locally; see [implementation evidence](../../IMPLEMENTATION_STATUS.md).

PostgreSQL stores the registry, active version pointers, job queue, and trace events. Local storage holds originals and extracted text by content hash. A separate worker parses documents and records each decision, so an upload doesn't make the API wait for parsing. No additional model is needed.

## Install and Configure

Complete [Phase 02](../02-local-inference-and-ui/README.md). Run every command from the project root (the directory with the [Makefile](../../Makefile)). Keep the databases and model settings from the previous phases. Before starting or restarting the API and worker, edit the **root `.env`** if you want to override these defaults from the [template](../../.env.example):

```dotenv
DOCUMENT_DATA_DIR=.local/documents
DOCUMENT_WATCH_DIR=.local/inbox
DOCUMENT_SCAN_INTERVAL_SECONDS=60
```

Relative paths start at the project root. Use separate directories for the inbox and artifacts and keep API and worker settings identical. The worker creates the inbox on its first scan; create it earlier if you want to drop files in before startup. Set the interval to `0` for manual scans only. Use one stable inbox per database: changing it can tombstone sources that are absent from the new inbox.

## Start the Workbench

1. Run `make install-api` to install the pinned PyMuPDF parser. Run `make up` and wait for readiness, then `make migrate` to apply any pending scripts. The [baseline](../../infra/migrations/0001_baseline.sql) already includes the document registry and job tables. Run `make install-web` if the web dependencies aren't installed.
2. Run `make api` and `make web` in separate terminals, then open [Knowledge Base](http://127.0.0.1:5173/knowledge-base). The API starts a short-lived worker when saved jobs are pending and no worker holds the database lease. Run `make worker` in a third terminal for continuous inbox watching. Set `WORKFLOW_WORKER_MODE=manual` in the root `.env` before starting the API if only the standalone worker should pick up jobs. If you override `API_PORT`, use the same value for `make api` and `make web`.

After a temporary PostgreSQL disconnect, the worker retries with backoff and reacquires its database lock. If it exits, the API can start another worker to resume saved document jobs unless manual mode is configured. If no worker can start, check `make health`, `make migrate`, and the API or standalone worker terminal. A failed job records where processing stopped; retry after correcting the reported problem.

## Limits and Defaults

- **File limits:** Choose a nonempty PDF, TXT, or Markdown file up to 10 MiB. The parser allows up to 200 pages per PDF and one million extracted characters per file. Use a PDF with selectable text or run OCR outside the lab first. The parser does not perform OCR.
- **Inbox scope:** The scanner checks at most 256 direct entries and does not descend into subdirectories or follow symlinks. Continuous scanning requires the standalone worker; the on-demand worker handles saved jobs, not folder watching.
- **Parsing is not indexing.** With no embedding model configured, a successful job makes text and versions available in Knowledge Base, not evidence in Chat. Build the active version's index in [Phase 04](../04-advanced-rag/README.md#local-walkthrough).

## Choose a Source Action

| Action | Use it when | What changes |
| --- | --- | --- |
| **Upload**, then **Run** | You want to register a file explicitly instead of watching a folder. | One job registers the original and extracted text. Upload changed bytes under the same name to replace that upload's active version. |
| **Scan inbox**, then **Run** | Files were added, changed, or moved out of the configured inbox. | One job reconciles folder sources without touching browser uploads. The standalone worker can also scan on an interval. |
| **Delete source**, then **Run** | You want to remove a source from normal use without losing its history. | The active pointer is cleared. The original file is not deleted. Turn on **Include deleted** to inspect history. |
| **Retry job**, then **Run** | The action failed and you have corrected the underlying condition. | A linked run is created. An upload retry reuses saved bytes; to fix bad bytes, submit a corrected upload instead. |
| Source details and **Run trace** | You need to inspect versions, the original file, extracted text, or a failure. | Read-only inspection links each file version to the job that processed it. |

## Upload, Update, or Delete

1. **Add:** Click **Upload** and choose the [Bedrock study note](../../examples/bedrock-study-note.md) or another supported file. Check its name under **Pending action**, then click **Run**. Choosing a file doesn't send it yet. In **Recent jobs**, follow the queued or running job until it succeeds. Then select the source and check **Extracted text**. Use **Clear pending action** to discard a staged selection before running.
2. **Update:** Edit your local copy, choose it with **Upload** under the same filename, and click **Run**. Changed content produces a new version with the same document ID. Unchanged bytes skip parsing and create no version.
3. **Delete:** Select a disposable source, click **Delete source** (the trash icon), confirm, and click **Run**. The job clears the active version but keeps the history. Turn on **Include deleted** to see it again. The app never removes the local file. Keep a study note active for Phase 04.

## Scan the Inbox

**Scan inbox** checks only `DOCUMENT_WATCH_DIR`, which defaults to `.local/inbox` next to the root Makefile. It manages folder sources, not browser uploads. To follow the changes one at a time, set `DOCUMENT_SCAN_INTERVAL_SECONDS=0` in the root `.env` and restart the worker. Otherwise, the default 60-second check can pick up changes before you run a manual scan.

1. **Add:** Put `notes.md` in `.local/inbox` (create the folder if needed). Click **Scan inbox**, then **Run**. Expect a new **Inbox** source.
2. **Update:** Edit that file in place, keeping its filename. Click **Scan inbox**, then **Run**. Expect a new active version under the same document ID.
3. **Delete:** Move the file out of the inbox or remove it yourself. Click **Scan inbox**, then **Run**. Expect a succeeded **Tombstone** stage; the source no longer appears unless **Include deleted** is on, and its history remains intact.

## Inspect and Verify

- **Run trace** follows the job selected in **Recent jobs**. Choose **Graph** or **Table**, then select a stage to inspect its status, timing, SHA-256, parser, and before/after version links when available. If a folder scan runs the same stage for multiple files, use **Stage occurrence** to inspect each one. Open a source to download the original or view extracted text.
- To see rollback, use a disposable copy of a text-bearing PDF in the inbox. Scan it, replace only the copy with plain text under the same `.pdf` name, then scan again. **Parse** fails and **Activate version** is skipped; the prior version stays active. Restore the valid copy, select **Retry job**, and click **Run**. The new job links to the original. For a failed upload, upload corrected bytes under the same name; retrying uses the original saved bytes.
- Run `make check-docs` and `make build-web` for the docs and web build. To stop, use `Ctrl+C` in the API, worker, and web terminals, then `make down`. Keep the PostgreSQL volume and artifact directory to retain the registry and its files.

**API and code:** `POST /api/documents/upload` queues bytes, `POST /api/documents/sync` queues a scan, and `GET /api/documents/sync-runs/{run_id}/events` follows job progress. For exact request fields and idempotency requirements, see [Knowledge Base workflow](../../docs/workflows/knowledge-base.md) and [OpenAPI UI](http://127.0.0.1:8000/docs). Owners: [API routes](../../apps/api/documents.py), [worker](../../packages/documents/worker.py), and [web view](../../apps/web/src/knowledge.tsx). See the [storage and job decision](../../docs/adr/0002-document-jobs-local-artifacts.md) for rollback and history.

**Next:** [Phase 04](../04-advanced-rag/README.md) can index these same active document versions without another upload.

## Coding

**Tools used:** FastAPI, PostgreSQL and psycopg, PyMuPDF, SHA-256, the local filesystem, and React/TypeScript.

- **Queue a change:** The [document API](../../apps/api/documents.py) accepts uploads and source actions. The [document store](../../packages/documents/store.py) uses the document tables in the [baseline schema](../../infra/migrations/0001_baseline.sql) to deduplicate submissions by idempotency key and track versions and their jobs.
- **Process and activate:** The [document worker](../../packages/documents/worker.py) claims jobs and reconciles the inbox. [File handling and parsing](../../packages/documents/files.py) bound reads, extract text, and store artifacts by content hash. Unchanged content skips parsing, and failed processing leaves the prior version active.
- **Inspect the result:** The [Knowledge Base view](../../apps/web/src/knowledge.tsx) follows job events and links each source to its saved versions and artifacts.