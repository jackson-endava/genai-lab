# Phase 01: Local Infrastructure

**Goal:** Start and verify the lab's local services before building the app. **Status:** Verified; see [verification evidence](../../IMPLEMENTATION_STATUS.md).

**Services/models:** [Compose](../../infra/compose/compose.yaml) pins PostgreSQL for metadata, Qdrant for vectors, and Redis for caching. Ollama runs separately and serves an explicitly selected local model. `qwen2.5:0.5b` is a verified starter tag for the availability check, not a tool-calling recommendation.

**Entry points:** The [root Make targets](../../Makefile) call [bootstrap](../../scripts/ubuntu/bootstrap.py) and [health](../../scripts/ubuntu/health.py). See the [infrastructure workflow](../../docs/workflows/infrastructure.md). This phase uses the CLI; it does not need the API or web app running.

## What Runs Where

| Component | Purpose | What to check |
| --- | --- | --- |
| PostgreSQL | Persists jobs, versions, and traces across process restarts. | The Compose health probe can connect to the configured database. |
| Qdrant | Stores vectors for the retrieval and semantic cache lessons. | Its readiness endpoint responds; there need not be any collections yet. |
| Redis | Stores expiring answer-cache entries later in the lab. | Its `PING` check passes; there need not be any entries yet. |
| Native Ollama | Serves the models selected by the app. It is not managed by Compose. | `ollama list` shows the exact installed tag. |

## Install Prerequisites

Use Ubuntu and install only what you do not already have. Use the Ubuntu packages for the `libatomic1` runtime library, GNU Make, and Python 3.10+ with virtual environment support:

```bash
sudo apt update
sudo apt install -y libatomic1
sudo apt install make
sudo apt install python3 python3-venv
```

- Install [Node.js](https://nodejs.org/en/download) 22.12 or newer for Linux, with npm. Both `node` and `npm` must be on the Ubuntu shell's `PATH`. If you installed Node with `nvm`, load it with `. "${NVM_DIR:-$HOME/.nvm}/nvm.sh"`, then run `nvm use 22.12.0` (or your installed version) in the same terminal before running Make. `node -p 'process.platform'` should print `linux`, and `npm --version` should print a version.
- Install [Docker Engine](https://docs.docker.com/engine/install/ubuntu/) 28 or newer and the [Docker Compose plugin](https://docs.docker.com/compose/install/linux/) 2.20 or newer. Start Docker. For a standard Docker Engine install, if your Ubuntu user cannot run Docker without `sudo`, run:

	```bash
	sudo groupadd -f docker
	sudo usermod -aG docker "$USER"
	newgrp docker
	```

	The `docker` group grants root-level privileges. Run `docker info` and the Make commands from the new shell. You do not need to install PostgreSQL, Qdrant, or Redis on the host.
- Install [Ollama for Linux](https://docs.ollama.com/linux). Internet access is needed for initial tool, image, and model downloads, but no paid account is required.

## Limits and Defaults

- **Readiness is not inference.** `make health` checks the stores and whether Ollama lists the exact configured tag. It does not load the model, send a prompt, or check a remote provider. Compose does not start or stop native Ollama.
- **An existing setup is preserved.** `make bootstrap` does not fill or replace values in an existing `.env`. PostgreSQL initializes its database and login only on an empty volume, so changing credentials in `.env` does not update an existing login.
- **Use free loopback ports.** If a store port is busy, set `POSTGRES_PORT`, `QDRANT_PORT`, or `REDIS_PORT` in the root `.env` before running `make up`.

## Configure and Run

1. In the directory containing the [Makefile](../../Makefile), run `make bootstrap`. It checks prerequisites without installing packages and creates an ignored `.env` in that directory with a random local database password when needed. Resolve any reported prerequisites and rerun.
2. Start `ollama serve` in a separate terminal if Ollama is not already running. Run `ollama list` and choose an installed tag. If you need the starter model, run `ollama pull qwen2.5:0.5b`, then run `ollama list` again to confirm the exact tag.
3. Before starting the databases, edit the **project-root `.env`**. Keep the generated `POSTGRES_PASSWORD`. If you brought an existing `.env`, check it against the [template](../../.env.example) and set a private random password if it is missing. For the starter model on Ollama's default port, set:

	```dotenv
	LOCAL_MODEL_NAME=qwen2.5:0.5b
	LOCAL_MODEL_BASE_URL=http://localhost:11434
	```

	For another model, copy its exact tag from `ollama list`. For a custom Ollama port, use its actual loopback HTTP URL without an `/api` or `/v1` suffix. Leave remote API, embedding model, and reranker model names blank for this phase. Exported shell variables with the same names override `.env`. Do not commit `.env`.
4. Run `make up` to pull the pinned images if needed, start the stores, and wait for their readiness probes. Run `make health`: expect `OK` for PostgreSQL, Qdrant, Redis, and the configured Ollama tag. A `NOT READY` line identifies the failing dependency and makes the command exit nonzero. The store and model checks can run while Node.js or the Python venv tooling is still pending, but Phase 01 requires a successful bootstrap to finish.
5. On a lab you can safely stop, run `make down`, then `make up` and `make health` again. The same Compose project reuses its named volumes; readiness should return without recreating the stored data. Use just `make health` to check a running lab without stopping anything.
6. When finished, run `make down` to stop the stores and keep their volumes. This does not stop native Ollama.

Use `make bootstrap` after installing prerequisites, `make up` to start or restore the stores, and `make health` to diagnose them without changing anything. Use `make down` for a normal stop, not to reset the lab.

## Troubleshooting

- **Docker is unreachable:** Run `docker info` from the same Ubuntu shell as Make. In WSL, use either Docker Engine in Ubuntu or Docker Desktop with integration enabled for your distribution. You do not need both.
- **The stores are healthy but Ollama is not ready:** Check that both `LOCAL_MODEL_NAME` and `LOCAL_MODEL_BASE_URL` are set in the root `.env`, Ollama is running, and the exact tag appears in `ollama list`. Then rerun `make health`.
- **PostgreSQL reports an authentication error:** Use the credentials for the existing volume. Editing `.env` does not change an initialized login, and `make down` does not remove the volume. Keep `.env` private.
- **The workbench URL does not open yet:** This phase does not start the API or web server. Continue to [Phase 02 setup](../02-local-inference-and-ui/README.md#install-and-configure). Once those processes are running, **Operations > Infrastructure > Refresh status** checks the application's view of its dependencies. **Status unavailable** means the UI could not read the health endpoint, which is different from a dependency reporting **Not ready**.

## Exit Checklist

- [x] Implement the prerequisite checks, idempotent configuration, and start/health/stop commands.
- [x] Verify real store readiness and persistence, and that Ollama reports the installed tag and rejects an absent tag.
- [x] Run the local commands directly and inspect the startup, health, and restart results.
- [x] Run the full sequence from a fresh workspace on Ubuntu with prerequisites installed, no existing `.env`, and empty volumes. Record the result in [implementation status](../../IMPLEMENTATION_STATUS.md).

**Next:** [Phase 02](../02-local-inference-and-ui/README.md#run-and-inspect) uses these stores and the installed chat model to serve Chat and the Infrastructure screen. [Phase 04](../04-advanced-rag/README.md#set-up) adds an Ollama embedding tag (`all-minilm:22m`) and optional reranking. Neither is needed for `make health`.

## Coding

**Tools used:** GNU Make, Python, Docker Compose, PostgreSQL, Qdrant, Redis, and native Ollama.

- **Bootstrap:** The [Make targets](../../Makefile) call the [Python bootstrap script](../../scripts/ubuntu/bootstrap.py) to check prerequisite versions and create the root `.env` from the [template](../../.env.example) only when it is missing.
- **Service lifecycle:** The [Compose configuration](../../infra/compose/compose.yaml) defines the core services, loopback ports, health probes, and named volumes. `make up` waits for readiness; `make down` leaves the volumes in place.
- **Health:** The [health script](../../scripts/ubuntu/health.py) reads the Compose service statuses and checks the configured tag against Ollama's model inventory. It exits nonzero when a required dependency is unready; it does not run a model prompt.