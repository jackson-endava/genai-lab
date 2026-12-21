import asyncio
import os
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID, uuid4

from anyio import CancelScope

from packages.core.chat import ChatRequest
from packages.core.settings import ROOT, number
from packages.observability.contracts import Problem
from packages.training.artifacts import archive_weights, artifact_root, verify_artifact
from packages.training.contracts import (DEFAULT_MODELS, TRAINED_MODEL_PREFIX, AdapterCompletion, AdapterGeneration, Artifact, Backend,
                                         ArtifactExport, EnableTraining, HubCheckInput, HubCompatibility, Job, JobInput, Recipe, TrainingError, hub_max_mib)
from packages.training.store import TRAINING_QUEUE_LOCK, TrainingStore


ENVIRONMENT_HINT = "Run make install-training. If you use a custom environment, set TRAINING_VENV before starting make api."


class TrainingRuntime:
    def __init__(self, store: TrainingStore, settings: Mapping[str, str]):
        self.store = store
        self.settings = settings
        self.root = artifact_root(settings)
        self.process: asyncio.subprocess.Process | None = None
        self.worker_id: UUID | None = None
        self.lock = asyncio.Lock()
        self.hub_check_lock = asyncio.Lock()
        self.export_lock = asyncio.Lock()

    def training_python(self) -> Path | None:
        python = ROOT / Path(self.settings.get("TRAINING_VENV") or ".venv-training").expanduser() / "bin/python"
        return python if python.is_file() and os.access(python, os.X_OK) else None

    def require_python(self) -> Path:
        python = self.training_python()
        if python is None:
            raise TrainingError("training_environment", ENVIRONMENT_HINT)
        return python

    async def run_model(self, arguments: list[str], payload: str, operation: str, timeout: int) -> bytes:
        python = self.require_python()
        try:
            process = await asyncio.create_subprocess_exec(
                str(python), "-m", "apps.worker.generate", *arguments, cwd=ROOT, env={"PATH": os.defpath, "PYTHONNOUSERSITE": "1"},
                stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
            )
        except OSError:
            raise TrainingError("training_environment", "Could not start the configured isolated training environment.") from None
        try:
            result, _ = await asyncio.wait_for(process.communicate(payload.encode()), timeout=timeout)
            if process.returncode != 0:
                raise TrainingError("trained_model_failed", f"The local model could not {operation}. Check its files and the training environment.")
            return result
        except asyncio.TimeoutError:
            raise TrainingError("trained_model_timeout", f"The local model could not {operation} within {timeout} seconds.") from None
        finally:
            if process.returncode is None:
                with CancelScope(shield=True):
                    try:
                        process.kill()
                    except ProcessLookupError:
                        pass
                    await process.wait()

    async def export_weights(self, artifact_id: UUID, variant: ArtifactExport, workspace: Path) -> Path:
        if self.export_lock.locked():
            raise TrainingError("artifact_export_busy", "Wait for the current model export to finish.", 409)
        async with self.export_lock, await self.store.traces.connect() as connection:
            artifact = await self.store.artifact(artifact_id, connection, lock=True)
            if variant == "adapter" and artifact.kind != "adapter":
                raise TrainingError("artifact_not_adapter", "This version does not have LoRA weights.", 422)
            source = await asyncio.to_thread(verify_artifact, self.root, artifact)
            weights = source / ("base" if variant == "base" else "candidate")
            if variant == "trained" and artifact.kind == "adapter":
                weights = workspace / "merged"
                await self.run_model([str(source), str(weights)], artifact.recipe.model_dump_json(), "merge the adapter", 180)
            target = workspace / "model.zip"
            with CancelScope(shield=True):
                await asyncio.to_thread(archive_weights, source, weights, target, artifact, variant)
            return target

    async def resolve_chat_model(self, name: str) -> Artifact:
        try:
            artifact_id = UUID(name.removeprefix(TRAINED_MODEL_PREFIX).removesuffix(":merged"))
        except ValueError:
            raise TrainingError("unknown_artifact", "Choose an approved local model version from Models.", 422) from None
        self.require_python()
        async with await self.store.traces.connect() as connection:
            artifact = await self.store.chat_artifact(artifact_id, connection)
            if name not in {artifact.chat_model_name, artifact.merged_model_name}:
                raise TrainingError("unknown_artifact", "Choose an approved local model version from Models.", 422)
            await asyncio.to_thread(verify_artifact, self.root, artifact)
        return artifact

    async def generate(self, artifact_id: UUID, digest: str | None, request: ChatRequest, *, merged: bool,
                       system: str | None, sources: dict[int, str], seed: int | None) -> AdapterCompletion:
        async with await self.store.traces.connect() as connection:
            current = await self.store.chat_artifact(artifact_id, connection)
            if current.digest != digest:
                raise TrainingError("artifact_changed", "The model digest changed after selection.", 409)
            try:
                settings = AdapterGeneration(recipe=current.recipe, merged=merged, prompt=request.messages[-1].content, system=system,
                                             sources=sources, seed=seed, max_tokens=request.max_tokens, temperature=request.temperature,
                                             threads=number(self.settings, "TRAINING_THREADS", 1, 64))
            except ValueError:
                raise TrainingError("adapter_settings", "Check TRAINING_THREADS and the trained model's input settings.", 422) from None
            directory = await asyncio.to_thread(verify_artifact, self.root, current)
            result = await self.run_model([str(directory)], settings.model_dump_json(), "generate an answer", 90)
            try:
                return AdapterCompletion.model_validate_json(result)
            except ValueError:
                raise TrainingError("adapter_response", "The local trained model did not return a valid result.") from None

    def state(self, backend: Backend) -> tuple[Backend, bool, bool]:
        running = self.process is not None and self.process.returncode is None
        starting = running and not backend.ready
        managed = running and (starting or backend.worker_id == self.worker_id)
        if not backend.ready and not starting and (backend.problem is None or backend.problem.code == "training_worker_offline"):
            if self.training_python() is None:
                backend = backend.model_copy(update={"problem": Problem(code="training_environment", message=ENVIRONMENT_HINT)})
            elif self.process is not None and self.process.returncode not in {None, 0}:
                backend = backend.model_copy(update={"problem": Problem(
                    code="training_worker_exit", message="The worker exited. Check the API terminal and isolated training environment.",
                )})
        return backend, starting, managed

    async def check_hub(self, body: HubCheckInput) -> HubCompatibility:
        maximum = hub_max_mib(self.settings)
        if not maximum:
            raise TrainingError("hub_downloads_disabled", "Public Hub access is disabled in local configuration.", 422)
        python = self.require_python()
        if self.hub_check_lock.locked():
            raise TrainingError("hub_check_busy", "Wait for the current model check to finish.", 409)
        async with self.hub_check_lock:
            try:
                process = await asyncio.create_subprocess_exec(
                    str(python), "-m", "apps.worker.training", "--check-hub", cwd=ROOT, stdin=asyncio.subprocess.PIPE,
                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.DEVNULL,
                    env={"PATH": os.defpath, "HOME": str(Path.home()), "NETRC": os.devnull, "PYTHONNOUSERSITE": "1",
                         "HF_HUB_DISABLE_PROGRESS_BARS": "1", "TRAINING_HF_DOWNLOADS": "1", "TRAINING_HF_MAX_MIB": str(maximum)},
                )
            except OSError:
                raise TrainingError("training_environment", "Could not start the configured isolated training environment.") from None
            try:
                result, _ = await asyncio.wait_for(process.communicate(body.model_dump_json().encode()), timeout=60)
                if process.returncode == 0:
                    return HubCompatibility.model_validate_json(result)
                issue = Problem.model_validate_json(result)
                raise TrainingError(issue.code, issue.message, 422 if process.returncode == 2 else 503)
            except asyncio.TimeoutError:
                raise TrainingError("hub_check_timeout", "The model check did not finish. Check HTTPS access and retry.") from None
            except ValueError:
                raise TrainingError("hub_check_failed", "The isolated training environment did not return a valid model check.") from None
            finally:
                if process.returncode is None:
                    with CancelScope(shield=True):
                        try:
                            process.kill()
                        except ProcessLookupError:
                            pass
                        await process.wait()

    async def queue(self, key: UUID, *, body: JobInput | None = None, dataset_bytes: bytes | None = None,
                    retry_of: UUID | None = None, artifact_id: UUID | None = None) -> Job:
        if body is not None and body.huggingface_model and not hub_max_mib(self.settings):
            raise TrainingError("hub_downloads_disabled", "Public Hub access is disabled in local configuration.", 422)
        if not (await self.store.backend()).ready:
            self.require_python()
        job = await self.store.enqueue(key, body=body, dataset_bytes=dataset_bytes, retry_of=retry_of, artifact_id=artifact_id)
        if job.status in {"queued", "running"}:
            recipe = job.config_snapshot.recipe
            await self.enable(EnableTraining(kind=recipe.kind, base_model_id=recipe.base_model_id or DEFAULT_MODELS[recipe.kind]))
        return job

    async def enable(self, body: EnableTraining) -> None:
        Recipe.resolve(JobInput(kind=body.kind, base_model_id=body.base_model_id))
        async with self.lock:
            if (self.process is not None and self.process.returncode is None) or (await self.store.backend()).ready:
                return
            python = self.require_python()
            worker_id = uuid4()
            try:
                self.process = await asyncio.create_subprocess_exec(
                    str(python), "-m", "apps.worker.training", cwd=ROOT, stdin=asyncio.subprocess.DEVNULL,
                    env=os.environ | dict(self.settings) | {"GENAI_TRAINING_BOOT": body.model_dump_json(), "GENAI_TRAINING_WORKER_ID": str(worker_id)},
                )
            except OSError:
                raise TrainingError("training_environment", "Could not start the configured isolated training environment.") from None
            self.worker_id = worker_id

    async def stop(self) -> None:
        async with self.lock, await self.store.traces.connect() as database:
            if self.process is None or self.process.returncode is not None:
                raise TrainingError("training_not_managed", "Only a worker started in Model Lab can be stopped here.", 409)
            await database.execute(TRAINING_QUEUE_LOCK)
            pending = await (await database.execute(
                "SELECT 1 FROM lab_training_jobs JOIN lab_runs USING (run_id) WHERE status = 'running' LIMIT 1",
            )).fetchone()
            if pending:
                raise TrainingError("training_jobs_pending", "Wait for queued and running training jobs to finish before stopping the worker.", 409)
            await self.close_worker()

    async def close(self) -> None:
        async with self.lock:
            await self.close_worker()

    async def close_worker(self) -> None:
        process, self.process = self.process, None
        self.worker_id = None
        if process is not None and process.returncode is None:
            try:
                process.terminate()
                await asyncio.wait_for(process.wait(), 8)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
            except ProcessLookupError:
                await process.wait()