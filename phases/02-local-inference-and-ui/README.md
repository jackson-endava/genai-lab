# Phase 02: Local Inference and UI

**Goal:** Send a real model request, watch the reply stream, and inspect its persisted execution trace. **Status:** Verified with local Ollama; see [implementation evidence](../../IMPLEMENTATION_STATUS.md).

## Install and Configure

Complete [Phase 01](../01-local-infrastructure/README.md) first. Run the commands below from the project root (the directory with the [Makefile](../../Makefile)). Activate your Linux Node.js version in each terminal if you use a version manager.

1. Run `make bootstrap` if the **root `.env`** does not exist. Keep the existing `POSTGRES_PASSWORD`. Use the [template](../../.env.example) as a reference; don't edit it for your machine or commit `.env`.
2. With Ollama running, use `ollama list` and choose an installed tag. Edit the root `.env` before starting the API. For example, if the Phase 01 starter is installed:

	```dotenv
	MODEL_PROVIDER=auto
	LOCAL_MODEL_BASE_URL=http://localhost:11434
	LOCAL_MODEL_NAME=qwen2.5:0.5b
	```

	Leave `MODEL_API_*` blank for local use. To opt in to an OpenAI-compatible provider, set `MODEL_PROVIDER=api` and fill `MODEL_API_BASE_URL` (include the API prefix, typically `/v1`), `MODEL_API_NAME`, and `MODEL_API_KEY`. In `auto`, complete local settings take priority; an unavailable selected provider is reported without fallback. Restart the API after changing `.env`.
3. Run `make install-api install-web` to install the Python and npm dependencies. Run `make up` and wait for readiness, then run `make migrate`. It applies the [PostgreSQL baseline](../../README.md#postgresql-baseline) for all phases, including Chat traces. It is safe to rerun `make migrate` on the same migration history.

## Limits and Defaults

- **Temperature:** The sampling panel uses the selected generator's limits and default when reported. Otherwise the lab uses a range of `0-2` and a default of `0.3` unless the model reports a different default. Clear an edit to restore the automatic value. [Use cache](../07-semantic-cache/README.md#limits-and-defaults) locks temperature to `0`; turn it off for this walkthrough when comparing temperatures.
- **Max tokens:** Use the model's output limit when available. For Ollama this can include a positive `num_predict`; when no separate limit is available, use the reported context size. Chat falls back to `256` if no usable budget is reported. A context window also holds the input, and thinking models can use tokens before returning visible text, so the displayed budget is not a guaranteed reply length.
- **Request size:** Chat accepts up to 24 messages, with 4,000 characters per message and 16,000 total. A long request within those app limits can still exceed the selected model's context. If generation fails, check beside the reply and in the failed trace stage for the reported cause.

## Run and Inspect

This exercise uses model-only Chat. Leave **Use documents** and **Use cache** off, and keep the other controls at their defaults. The workbench shows later controls and trace stages, but no custom prompts, indexed documents, or training worker are needed here.

1. In two terminals at the project root, run `make api` and `make web`, respectively. Open [Chat](http://127.0.0.1:5173/chat). The [Infrastructure view](http://127.0.0.1:5173/operations/infrastructure) reports readiness for the API, databases, and selected provider. See the [infrastructure workflow](../../docs/workflows/infrastructure.md) for what each check does.
2. Open [Models](http://127.0.0.1:5173/models), choose the **Active chat model**, and optionally load it. Expect installed chat tags and their load state, placement, and quantization when Ollama reports them. Return to Chat, check the displayed tag, and send `Explain local inference in one sentence.` The **Sampling settings** button opens **Temperature** and **Max tokens**. The provider stays fixed for the API process. See the [Models workflow](../../docs/workflows/model-and-training.md#local-models).
3. While the reply streams, select **Request**, **Provider**, or **Generation** in **Graph** or **Table**. Send a second message with **Table** selected and verify the stages now belong to the new run. Copy the run ID from **Request** or **Run configuration**. Use **Open saved trace** in the **Run trace** header and paste the ID. **New chat** clears the local conversation, draft, and open trace without deleting the saved run or changing the selected model. A saved trace is not a conversation transcript.
4. Stop the API and web processes with `Ctrl+C`, then run `make down` to stop the stores and keep their volumes. This does not stop Ollama.

## Controls and Results

| Use | Why it matters | What to look for |
| --- | --- | --- |
| **Models** > **Active chat model** | Selects a generator for the workbench, not an embedding tag or a new provider. | Confirm the selected tag in Chat and in the saved **Provider** span. |
| **Load** / **Unload** for Ollama | Warms the selected model or releases its runtime memory. Neither changes the configured default or deletes weights. | Refresh Models to see what Ollama reports. A later request can load an unloaded tag. |
| **Temperature** / **Max tokens** | Adjusts sampling variability and the generation budget. Both fields show the selected model's range and default. Clear an edit to use the automatic value again; turn off **Use cache** to edit temperature. | Switch generators in Models and reopen the Chat sampling settings to compare their ranges. Inspect the effective settings, token usage, and stop reason in **Generation**. |
| **Graph**, **Table**, and run ID | Show the same live stages or reopen saved metadata after the reply. | The trace keeps settings, IDs, and measured stages, not the conversation text. |

## Local Verification and Notes

- With the stack running locally, `curl -fsS http://127.0.0.1:8000/api/health` should return `"ready":true`. To see what the browser receives while an Ollama reply streams, call the API directly:

	```bash
	curl -fsSN http://127.0.0.1:8000/api/chat \
		-H 'Content-Type: application/json' \
		-d '{"messages":[{"role":"user","content":"Explain local inference in one sentence."}],"temperature":0}'
	```

	Look for `delta` events containing text and a `done` event with the run ID. From Chat, open that saved trace to see the resolved budget. Repeat with `temperature` set to `0.7` if the selected model supports it, or pass `max_tokens` explicitly to compare the saved settings.
- With a non-thinking model such as the starter `qwen2.5:0.5b`, set **Max tokens** to `16` and ask for a long story. If the provider reports that it hit a token limit, the **Generation** span will say so. That reason is saved with the span; providers that do not report a recognized finish reason leave it blank.
- If a port is busy, use the same `API_PORT` for both Make targets and override `WEB_PORT` for the web process, for example `make api API_PORT=8001` and `make web API_PORT=8001 WEB_PORT=5174`. Open the URL Vite prints instead of the default `5173` URL. If the web page opens but the API does not respond, check that `make api` is still running and try `/api/health` on its port. If trace storage is unready, check PostgreSQL and rerun `make migrate`. If the model is missing, verify the exact tag with `ollama list` or check the API model settings. The Phase 01 CLI `make health` checks Ollama; the Phase 02 Infrastructure screen checks whichever provider is selected.
- **Code and API:** [FastAPI routes](../../apps/api/main.py), [workbench](../../apps/web/src/workbench.tsx), [inference adapters](../../packages/inference/runtime.py), and [trace store](../../packages/observability/store.py). The API is documented at [OpenAPI UI](http://127.0.0.1:8000/docs); key endpoints are `GET /api/health`, `GET /api/models`, `POST /api/chat`, and `GET /api/runs/{run_id}/events`. See the [chat workflow](../../docs/workflows/chat-and-traces.md).

**Limits:** The optional API adapter has not been verified with a real remote account.

**Next:** [Phase 03](../03-document-sync/README.md) reuses the app and trace storage for document jobs. [Phase 04](../04-advanced-rag/README.md) adds evidence and citations to Chat; [Phase 05](../05-prompt-lifecycle/README.md) introduces its prompt controls.

## Coding

**Tools used:** FastAPI, Pydantic, HTTPX, Ollama, PostgreSQL, React, TypeScript, Vite, and server-sent events (SSE).

- **Select and call a provider:** [Provider configuration](../../packages/inference/config.py) validates the selected mode. [Model runtime](../../packages/inference/runtime.py) reads Ollama's inventory and streams from Ollama or an explicitly configured OpenAI-compatible endpoint through a common interface.
- **Stream and save:** The [Chat endpoint](../../apps/api/main.py) sends reply chunks and trace updates through the [SSE response helpers](../../apps/api/http.py). The [baseline schema](../../infra/migrations/0001_baseline.sql) and [trace store](../../packages/observability/store.py) persist run settings and span metadata, not the conversation.
- **Render the run:** The [Chat workbench](../../apps/web/src/workbench.tsx) consumes the stream. The [trace view](../../apps/web/src/trace.tsx) renders the same stages as a graph or table and can reopen saved runs.