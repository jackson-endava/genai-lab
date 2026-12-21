import asyncio
import os
import sys
from time import monotonic
from uuid import UUID, uuid4

import psycopg

from packages.core.settings import load_environment, number
from packages.observability.contracts import Problem
from packages.observability.store import TraceStore
from packages.training.artifacts import artifact_root
from packages.training.contracts import Backend, EnableTraining, HubCheckInput, JobInput, Recipe, TrainingError
from packages.training.store import TrainingStore


async def serve(store: TrainingStore, settings: dict[str, str], worker_id: UUID) -> int:
    async with await store.traces.connect() as control:
        await control.set_autocommit(True)
        locked = await (await control.execute("SELECT pg_try_advisory_lock(72459042) AS locked")).fetchone()
        if not locked["locked"]:
            print("A training worker is already running for this database.", file=sys.stderr)
            return 1
        try:
            from packages.training.engine import dependencies, load_base, resolve_device, torch
            from packages.training.worker import TrainingWorker

            device = resolve_device(settings.get("TRAINING_DEVICE") or "auto")
            torch.set_num_threads(number(settings, "TRAINING_THREADS", 1, 64))
            root = artifact_root(settings)
            root.mkdir(mode=0o700, parents=True, exist_ok=True)
            if not os.access(root, os.W_OK | os.X_OK):
                raise TrainingError("training_storage", "The local training artifact directory is not writable.")
            requested = settings.get("GENAI_TRAINING_BOOT")
            boot = EnableTraining.model_validate_json(requested) if requested else EnableTraining(kind="classifier", base_model_id="bert-tiny")
            recipe = Recipe.resolve(JobInput(**boot.model_dump()))
            resident = load_base(recipe, device).eval()
            backend = Backend(ready=True, device=next(resident.parameters()).device.type, libraries=dependencies(),
                              loaded_base_model=recipe.base_model_id, worker_id=worker_id)
        except TrainingError as error:
            await store.beat(Backend(ready=False, problem=Problem(code=error.code, message=str(error))))
            print(str(error), file=sys.stderr)
            return 1
        except (ImportError, OSError, RuntimeError, ValueError):
            message = "Check the isolated training dependencies, TRAINING_THREADS, and TRAINING_DATA_DIR."
            await store.beat(Backend(ready=False, problem=Problem(code="training_backend", message=message)))
            print(message, file=sys.stderr)
            return 1
        await TrainingWorker(store, backend, root, settings).run(control)
    return 1


def configure_hub(settings: dict[str, str]) -> None:
    offline = "0" if settings.get("TRAINING_HF_DOWNLOADS", "1") == "1" else "1"
    os.environ.update(HF_HUB_OFFLINE=offline, TRANSFORMERS_OFFLINE=offline, TOKENIZERS_PARALLELISM="false",
                      HF_HUB_DISABLE_TELEMETRY="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1", HF_HUB_DISABLE_XET="1")


def check_hub() -> int:
    settings = load_environment()
    configure_hub(settings)
    try:
        from packages.training.hub import check_compatibility

        body = HubCheckInput.model_validate_json(sys.stdin.buffer.read(4096))
        print(check_compatibility(body, settings).model_dump_json())
        return 0
    except TrainingError as error:
        print(Problem(code=error.code, message=str(error)).model_dump_json())
        return 2 if error.status == 422 else 1
    except (ImportError, OSError, RuntimeError, ValueError):
        print(Problem(code="hub_check_failed", message="The isolated training environment could not check this model.").model_dump_json())
        return 1


async def run() -> int:
    settings = load_environment()
    configure_hub(settings)
    try:
        store = TrainingStore(TraceStore(settings))
        selected_worker = settings.get("GENAI_TRAINING_WORKER_ID")
        worker_id = UUID(selected_worker) if selected_worker else uuid4()
        retries = 0
        while True:
            started = monotonic()
            try:
                return await serve(store, settings, worker_id)
            except psycopg.OperationalError as error:
                state = error.sqlstate or ""
                if state and not (state.startswith("08") or state in {"57P01", "57P02", "57P03"}):
                    raise
                if monotonic() - started >= 20:
                    retries = 0
                if retries >= 5:
                    raise
                delay = min(2 ** retries, 8)
                retries += 1
                print(f"Training worker lost its PostgreSQL connection. Reconnecting in {delay}s ({retries}/5).",
                      file=sys.stderr, flush=True)
                await asyncio.sleep(delay)
    except psycopg.Error as error:
        print(f"Training worker stopped ({type(error).__name__}). Check PostgreSQL and run make migrate.", file=sys.stderr)
    except (OSError, ValueError):
        print("Training worker stopped. Check PostgreSQL and run make migrate.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(check_hub() if sys.argv[1:] == ["--check-hub"] else asyncio.run(run()))
    except KeyboardInterrupt:
        print("Training worker stopped.")