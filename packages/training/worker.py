import asyncio
from collections.abc import Mapping
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter
from uuid import uuid4

import psycopg

from packages.observability.contracts import Problem, SpanStatus
from packages.training.artifacts import tree_digest, verify_artifact
from packages.training.contracts import Artifact, Backend, Job, JobSpan, LossPoint, Recipe, Stage, TrainingError
from packages.training.datasets import DatasetError, dataset_directory, dataset_file, parse_dataset
from packages.training.engine import compare, fit, validate_hub_settings
from packages.training.hub import inspect_checkpoint
from packages.training.imports import open_dataset
from packages.training.store import TrainingStore, now


class JobTrace:
    def __init__(self, store: TrainingStore, job: Job):
        self.store = store
        self.job = job
        self.ids = {"request": uuid4()}
        self.starts: dict[Stage, float] = {}
        self.active: Stage = "request"

    def span(self, stage: Stage, status: SpanStatus, *, progress: LossPoint | None = None,
             problem: Problem | None = None) -> JobSpan:
        if status == "running" and progress is None:
            self.active = stage
            self.starts[stage] = perf_counter()
        start = self.starts.get(stage)
        return JobSpan(run_id=self.job.run_id, trace_id=self.job.trace_id, request_id=self.job.request_id,
                       span_id=self.ids.setdefault(stage, uuid4()), parent_span_id=None if stage == "request" else self.ids["request"],
                       stage=stage, status=status, timestamp=now(), problem=problem, progress=progress,
                       duration_ms=(perf_counter() - start) * 1000 if start is not None else None)

    async def record(self, stage: Stage, status: SpanStatus, **fields) -> None:
        await self.store.traces.append_span(self.span(stage, status, **fields))


class TrainingWorker:
    def __init__(self, store: TrainingStore, backend: Backend, root: Path, settings: Mapping[str, str]):
        self.store = store
        self.backend = backend
        self.root = root
        self.settings = settings

    async def heartbeat(self) -> None:
        while True:
            await self.store.beat(self.backend)
            await asyncio.sleep(4)

    async def run(self, control: psycopg.AsyncConnection) -> None:
        await self.store.recover()
        await self.store.beat(self.backend)
        print(f"Training worker ready on {self.backend.device}.", flush=True)
        heartbeat = asyncio.create_task(self.heartbeat())
        try:
            while True:
                if heartbeat.done():
                    await heartbeat
                claimed = await self.store.claim(self.backend, control)
                if claimed is None:
                    await asyncio.sleep(1)
                    continue
                await self.process(*claimed)
        finally:
            heartbeat.cancel()
            await asyncio.gather(heartbeat, return_exceptions=True)

    async def train(self, dataset, recipe: Recipe, device, output: Path, trace: JobTrace) -> tuple[int, int, Recipe]:
        await trace.record("base", "running")
        loop = asyncio.get_running_loop()

        def record(point: LossPoint | None):
            future = asyncio.run_coroutine_threadsafe(record_progress(point), loop)
            future.result(timeout=12)

        async def record_progress(point: LossPoint | None):
            if point is None:
                await trace.record("base", "succeeded")
                await trace.record("train", "running")
            else:
                await trace.record("train" if point.series == "candidate" else "base", "running", progress=point)

        if recipe.huggingface_model:
            checkpoint = await asyncio.to_thread(inspect_checkpoint, recipe, self.settings)
            recipe = recipe.model_copy(update={"huggingface_revision": checkpoint.revision})
            await self.store.pin_recipe(trace.job.run_id, recipe)
            with TemporaryDirectory(prefix=".hub-", dir=self.root) as temporary:
                weights = Path(temporary)
                await asyncio.to_thread(checkpoint.download_config, weights)
                await asyncio.to_thread(validate_hub_settings, recipe, weights)
                await asyncio.to_thread(checkpoint.download, weights)
                counts = await asyncio.to_thread(fit, dataset, recipe, device, output, record, lambda: record(None), weights)
        else:
            counts = await asyncio.to_thread(fit, dataset, recipe, device, output, record, lambda: record(None))
        await trace.record("train", "succeeded")
        return *counts, recipe

    async def process(self, job: Job, raw: bytes | None) -> None:
        trace = JobTrace(self.store, job)
        snapshot = job.config_snapshot
        recipe = snapshot.recipe
        device = self.backend.device
        artifact = None
        registration = None
        workspace = None
        uploaded = None
        await trace.record("request", "running")
        try:
            await trace.record("validate", "running")
            if snapshot.operation == "train" and not recipe.text_generation:
                raise TrainingError("incompatible_base_model", "This old recipe cannot be retrained. Select a causal text model for a new job.", 422)
            if snapshot.dataset_import is not None:
                directory = dataset_directory(self.root)
                directory.mkdir(mode=0o700, exist_ok=True)
                workspace = TemporaryDirectory(prefix=".rows-", dir=directory)
                if raw is None:
                    source = dataset_file(self.root, snapshot.dataset.digest)
                    if not source.is_file():
                        raise DatasetError("The pinned upload is missing. Check the training directory or upload the dataset again.")
                else:
                    source = Path(workspace.name) / "bundled.json"
                    await asyncio.to_thread(source.write_bytes, raw)
                uploaded = await asyncio.to_thread(open_dataset, source, Path(workspace.name) / "rows.sqlite",
                                                   snapshot.dataset, snapshot.dataset_import, snapshot.dataset_split)
                dataset, summary = uploaded, uploaded.summary
            elif raw is not None:
                dataset, summary = await asyncio.to_thread(parse_dataset, raw, recipe.kind, recipe.profile.modality)
            else:
                raise DatasetError("The pinned training dataset is missing.")
            if uploaded is not None and not snapshot.dataset.train_examples:
                await self.store.pin_dataset(job.run_id, summary)
            elif summary != snapshot.dataset:
                raise TrainingError("dataset_changed", "The job's dataset bytes do not match its pinned version.")
            if device is None:
                raise TrainingError("training_device", "The configured training backend is unavailable.")
            if snapshot.source_artifact_id:
                artifact_source = await self.store.artifact(snapshot.source_artifact_id)
                if artifact_source.dataset != summary or artifact_source.recipe != snapshot.recipe:
                    raise TrainingError("artifact_lineage", "The registered model does not match the pinned dataset or recipe.")
                output = await asyncio.to_thread(verify_artifact, self.root, artifact_source)
            else:
                output = self.root / f".pending-{job.run_id}"
            await trace.record("validate", "succeeded")
            if snapshot.operation == "train":
                trainable, total, recipe = await self.train(dataset, recipe, device, output, trace)
            else:
                await trace.record("base", "skipped")
                await trace.record("train", "skipped")
            await trace.record("compare", "running")
            report = await asyncio.to_thread(compare, dataset, recipe, device, output)
            await trace.record("compare", "succeeded")
            if snapshot.operation == "train":
                await trace.record("register", "running")
                artifact_id = uuid4()
                artifact = Artifact(artifact_id=artifact_id, training_run_id=job.run_id, kind=summary.kind, version=1,
                                    dataset=summary, recipe=recipe, digest=await asyncio.to_thread(tree_digest, output),
                                    base_digest=await asyncio.to_thread(tree_digest, output / "base"),
                                    trainable_parameters=trainable, total_parameters=total)
                output.rename(self.root / str(artifact_id))
                registration = trace.span("register", "succeeded")
            else:
                await trace.record("register", "skipped")
        except TrainingError as error:
            await self.fail(trace, Problem(code=error.code, message=str(error)))
        except DatasetError as error:
            await self.fail(trace, Problem(code="invalid_training_dataset", message=str(error)))
        except psycopg.Error:
            raise
        except (ImportError, OSError, RuntimeError, ValueError, TimeoutError):
            await self.fail(trace, Problem(code="training_failed", message="This stage failed. Check the local backend, artifact storage, and recipe settings."))
        else:
            await self.store.finish(trace.span("request", "succeeded"), report, artifact, registration)
            print(f"Training {job.run_id}: succeeded.", flush=True)
        finally:
            if uploaded is not None:
                uploaded.close()
            if workspace is not None:
                await asyncio.to_thread(workspace.cleanup)

    async def fail(self, trace: JobTrace, problem: Problem) -> None:
        if trace.active != "request":
            await trace.record(trace.active, "failed", problem=problem)
        await self.store.finish(trace.span("request", "failed", problem=problem))
        print(f"Training {trace.job.run_id}: {problem.code}.", flush=True)