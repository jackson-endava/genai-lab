# Infrastructure

**[Phase 01](../../phases/01-local-infrastructure/README.md). Trigger:** A learner sets up, starts, or checks the local services through the CLI.

**Stages:** `make bootstrap` checks prerequisite versions and creates local configuration once. The learner installs missing tools and selects an installed Ollama tag. `make up` starts [Compose services](../../infra/compose/compose.yaml) and waits for their probes. `make health` reads actual Compose status and checks Ollama's model inventory. `make down` removes the containers but retains their volumes.

From [Phase 02](../../phases/02-local-inference-and-ui/README.md), `/operations/infrastructure` reads `GET /api/health` to show the API, PostgreSQL trace schema, Qdrant, Redis, and the configured model provider. Use `make migrate` before starting the API; the Phase 01 CLI continues to check Ollama independently.

**Which check to use:** Run `make health` from the project root if the stores or installed Ollama tag may be unavailable. In **Infrastructure**, use **Refresh status** for schema, selected-provider, and configured optional checks. **Status unavailable** means the UI could not read the endpoint; **Not ready** means the endpoint returned a failing dependency. If both checks pass but Chat fails, open the **Provider** or **Generation** span in [Chat and Traces](chat-and-traces.md). An installed tag is not proof that it can generate the requested reply.

**State and decisions:** The first start initializes the database volumes; repeats reuse them. Ollama is managed separately. Installed commands alone do not prove readiness. Health checks do not change versions or invalidate cache entries.

**Failures and retry:** Rerun `make bootstrap` after installing a missing tool. For a database schema issue, run `make migrate` against the same settings as the API. For a missing local tag, check `ollama list` and the root `.env`. For a busy port, choose another loopback port and use it in all dependent processes. Do not remove volumes just to fix authentication. The [setup scripts](../../scripts/ubuntu/) own the CLI; the [Phase 01 walkthrough](../../phases/01-local-infrastructure/README.md#configure-and-run) shows how to restart while preserving data.