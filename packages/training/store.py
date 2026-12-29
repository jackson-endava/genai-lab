from asyncio import to_thread
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

from psycopg import AsyncConnection
from psycopg.errors import LockNotAvailable
from psycopg.types.json import Jsonb

from packages.observability.contracts import Problem
from packages.observability.store import TraceStore
from packages.training.artifacts import remove_artifact, verify_artifact
from packages.training.contracts import Artifact, Backend, Comparison, ComparisonSummary, Job, JobDetail, JobEvent, JobInput, JobSpan, ModelCard, Recipe, Snapshot, TrainingError
from packages.training.datasets import DatasetSplit, DatasetSummary, DatasetUpload, read_text_example


JOBS = "SELECT r.*, j.claimed_at, j.comparison, j.problem FROM lab_training_jobs j JOIN lab_runs r USING (run_id) "
ARTIFACT_FIELDS = "a.payload, a.approved_at, a.deleted_at, a.imported_at"
ARTIFACTS = f"SELECT {ARTIFACT_FIELDS} FROM lab_training_artifacts a "
TRAINING_QUEUE_LOCK = "SELECT pg_advisory_xact_lock(72459043)"


def now() -> datetime:
    return datetime.now(timezone.utc)


def public_job(row: dict) -> Job:
    return Job.model_validate(row | {"status": "queued" if row["status"] == "running" and row["claimed_at"] is None else row["status"]})


def public_artifact(row: dict | None) -> Artifact:
    if row is None:
        raise TrainingError("unknown_artifact", "This training artifact was not found or was deleted.", 404)
    return Artifact.model_validate(row["payload"] | {field: row[field] for field in ("approved_at", "deleted_at", "imported_at")})


def json_payload(model) -> Jsonb:
    return Jsonb(model.model_dump(mode="json"))


class TrainingStore:
    def __init__(self, traces: TraceStore):
        self.traces = traces

    async def pending(self, connection=None) -> bool:
        if connection is None:
            async with await self.traces.connect() as session:
                return await self.pending(session)
        row = await (await connection.execute(
            "SELECT 1 FROM lab_training_jobs JOIN lab_runs USING (run_id) WHERE status = 'running' LIMIT 1",
        )).fetchone()
        return row is not None

    async def backend(self, connection=None) -> Backend:
        if connection is None:
            async with await self.traces.connect() as session:
                return await self.backend(session)
        row = await (await connection.execute(
            "SELECT backend FROM lab_training_worker WHERE backend->>'ready' = 'false' OR ("
            "updated_at > clock_timestamp() - interval '20 seconds' AND EXISTS (SELECT 1 FROM pg_locks "
            "WHERE locktype = 'advisory' AND classid = 0 AND objid = 72459042 AND objsubid = 1 AND granted "
            "AND database = (SELECT oid FROM pg_database WHERE datname = current_database())))",
        )).fetchone()
        if row is not None:
            return Backend.model_validate(row["backend"])
        return Backend(ready=False, problem=Problem(code="training_worker_offline", message="No training worker is ready. Enable Model Lab or run make training-worker."))

    async def beat(self, backend: Backend) -> None:
        async with await self.traces.connect() as connection:
            await connection.execute(
                "INSERT INTO lab_training_worker (updated_at, backend) VALUES (clock_timestamp(), %s) "
                "ON CONFLICT (singleton) DO UPDATE SET updated_at = excluded.updated_at, backend = excluded.backend",
                (json_payload(backend),),
            )

    async def enqueue(self, key: UUID, *, body: JobInput | None = None, artifact_id: UUID | None = None,
                      retry_of: UUID | None = None, upload: DatasetUpload | None = None) -> Job:
        action = (body.model_dump(mode="json", exclude_none=True) if body is not None else
                  {"artifact_id": str(artifact_id)} if artifact_id is not None else {"retry_of": str(retry_of)})
        if upload is not None:
            action["dataset_digest"] = upload.digest
            action["dataset_mapping"] = upload.mapping.digest
        async with await self.traces.connect() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(72459041, hashtext(%s))", (str(key),))
            existing = await (await connection.execute(JOBS + "WHERE j.request_key = %s", (key,))).fetchone()
            if existing is not None:
                saved = await (await connection.execute("SELECT input FROM lab_training_jobs WHERE run_id = %s", (existing["run_id"],))).fetchone()
                if {name: value for name, value in saved["input"].items() if value is not None} != action:
                    raise TrainingError("idempotency_conflict", "This key was already used for another training request.", 409)
                return public_job(existing)
            await connection.execute(TRAINING_QUEUE_LOCK)
            if await self.pending(connection):
                raise TrainingError("training_busy", "Wait for the current Model Lab job to finish before starting another.", 409)
            if body is not None:
                recipe = Recipe.resolve(body)
                if recipe.huggingface_model and not recipe.huggingface_revision:
                    raise TrainingError("hub_check_required", "Check the Hugging Face model and submit its confirmed revision before training.", 422)
                plan = body.split or DatasetSplit()
                if upload is not None:
                    upload.source.replace(upload.destination)
                    mapping = upload.mapping
                    summary = DatasetSummary(name="uploaded-dataset", version=1, kind=body.kind, modality=recipe.profile.modality,
                                             license=mapping.license or "Not specified", provenance="Local upload",
                                             digest=upload.digest, upload_bytes=upload.size, mapping_digest=mapping.digest, split_digest=plan.digest,
                                             base_examples=0, train_examples=0, validation_examples=0)
                    raw = None
                else:
                    if plan.mode == "provided":
                        raise TrainingError("invalid_training_dataset", "Use percentages with the bundled PII example or upload a dataset with named splits.", 422)
                    try:
                        summary, mapping, raw = read_text_example(plan)
                    except (OSError, ValueError):
                        raise TrainingError("invalid_training_dataset", "The bundled text example is invalid or unavailable.", 422) from None
                snapshot = Snapshot(operation="train", dataset=summary, recipe=recipe, dataset_import=mapping, dataset_split=plan)
            else:
                prior_id = retry_of
                if artifact_id is not None:
                    prior_id = (await self.artifact(artifact_id, connection)).training_run_id
                prior = await (await connection.execute(
                    "SELECT r.config_snapshot, r.status, j.dataset_bytes FROM lab_training_jobs j "
                    "JOIN lab_runs r USING (run_id) WHERE r.run_id = %s", (prior_id,),
                )).fetchone()
                if prior is None:
                    raise TrainingError("unknown_training_job", "This training job was not found.", 404)
                if retry_of is not None and prior["status"] != "failed":
                    raise TrainingError("job_not_failed", "Only failed training jobs can be retried.", 409)
                snapshot = Snapshot.model_validate(prior["config_snapshot"]).model_copy(update={
                    "device": None, "libraries": {}, "retry_of": retry_of,
                    **({"operation": "compare", "source_artifact_id": artifact_id} if artifact_id else {}),
                })
                if snapshot.operation == "train" and not snapshot.recipe.text_generation:
                    raise TrainingError("incompatible_base_model", "This old recipe cannot be retrained. Select a causal text model for a new job.", 422)
                if retry_of is not None and snapshot.source_artifact_id is not None:
                    await self.artifact(snapshot.source_artifact_id, connection)
                raw = prior["dataset_bytes"]
            job = Job(run_id=uuid4(), trace_id=uuid4(), request_id=uuid4(), started_at=now(), config_snapshot=snapshot)
            await connection.execute(
                "INSERT INTO lab_runs (run_id, trace_id, request_id, kind, status, config_snapshot, started_at) "
                "VALUES (%s, %s, %s, 'training', 'running', %s, %s)",
                (job.run_id, job.trace_id, job.request_id, json_payload(snapshot), job.started_at),
            )
            await connection.execute(
                "INSERT INTO lab_training_jobs (run_id, request_key, input, dataset_bytes) VALUES (%s, %s, %s, %s)",
                (job.run_id, key, Jsonb(action), raw),
            )
        return job

    async def jobs(self) -> list[Job]:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(JOBS + "ORDER BY j.position DESC LIMIT 100")).fetchall()
        return [public_job(row) for row in rows]

    async def job(self, run_id: UUID) -> Job:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(JOBS + "WHERE r.run_id = %s", (run_id,))).fetchone()
        if row is None:
            raise TrainingError("unknown_training_job", "This training job was not found.", 404)
        return public_job(row)

    async def detail(self, run_id: UUID) -> JobDetail:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(JOBS + "WHERE r.run_id = %s", (run_id,))).fetchone()
            if row is None:
                raise TrainingError("unknown_training_job", "This training job was not found.", 404)
            artifact = await (await connection.execute(
                ARTIFACTS + "WHERE a.training_run_id = %s", (run_id,),
            )).fetchone()
        events = await self.events(run_id)
        return JobDetail(run=public_job(row), events=events, artifact=public_artifact(artifact) if artifact else None,
                         comparison=Comparison.model_validate(row["comparison"]) if row["comparison"] else None)

    async def events(self, run_id: UUID, after: int = 0) -> list[JobEvent]:
        return [JobEvent.model_validate(row["payload"] | {"sequence": row["sequence"]})
                for row in await self.traces.event_records(run_id, after)]

    async def artifacts(self) -> list[Artifact]:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(ARTIFACTS + "WHERE a.deleted_at IS NULL ORDER BY a.kind, a.version DESC")).fetchall()
        return [public_artifact(row) for row in rows]

    async def approved_chat_artifacts(self) -> list[Artifact]:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(
                ARTIFACTS + "WHERE a.kind = 'adapter' AND a.approved_at IS NOT NULL AND a.deleted_at IS NULL ORDER BY a.version DESC",
            )).fetchall()
        return [artifact for row in rows if (artifact := public_artifact(row)).chat_compatible]

    async def artifact(self, artifact_id: UUID, connection: AsyncConnection | None = None, *, lock: bool = False) -> Artifact:
        if connection is None:
            async with await self.traces.connect() as session:
                return await self.artifact(artifact_id, session, lock=lock)
        row = await (await connection.execute(
            ARTIFACTS + "WHERE a.artifact_id = %s AND a.deleted_at IS NULL" + (" FOR SHARE" if lock else ""), (artifact_id,),
        )).fetchone()
        return public_artifact(row)

    async def model_card(self, artifact_id: UUID) -> ModelCard:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                f"SELECT {ARTIFACT_FIELDS}, r.ended_at, r.config_snapshot, j.comparison FROM lab_training_artifacts a "
                "JOIN lab_training_jobs j ON j.run_id = a.training_run_id JOIN lab_runs r USING (run_id) "
                "WHERE a.artifact_id = %s", (artifact_id,),
            )).fetchone()
        artifact = public_artifact(row)
        snapshot = Snapshot.model_validate(row["config_snapshot"])
        return ModelCard(artifact=artifact, trained_at=row["ended_at"],
                         device=snapshot.device, libraries=snapshot.libraries,
                         comparison=ComparisonSummary.model_validate(row["comparison"]) if row["comparison"] else None)

    async def rename_artifact(self, artifact_id: UUID, display_name: str) -> Artifact:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                "UPDATE lab_training_artifacts SET payload = jsonb_set(payload, '{display_name}', to_jsonb(%s::text)) "
                "WHERE artifact_id = %s AND deleted_at IS NULL RETURNING payload, approved_at, deleted_at, imported_at",
                (display_name, artifact_id),
            )).fetchone()
            return public_artifact(row)

    async def approve_artifact(self, artifact_id: UUID, root: Path) -> Artifact:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                ARTIFACTS + "WHERE a.artifact_id = %s AND a.deleted_at IS NULL FOR UPDATE", (artifact_id,),
            )).fetchone()
            artifact = public_artifact(row)
            await to_thread(verify_artifact, root, artifact)
            approved = await (await connection.execute(
                "UPDATE lab_training_artifacts SET approved_at = coalesce(approved_at, clock_timestamp()) "
                "WHERE artifact_id = %s RETURNING approved_at", (artifact_id,),
            )).fetchone()
            return artifact.model_copy(update=approved)

    async def chat_artifact(self, artifact_id: UUID, connection: AsyncConnection, *, for_update: bool = False) -> Artifact:
        row = await (await connection.execute(
            ARTIFACTS + "WHERE a.artifact_id = %s AND a.deleted_at IS NULL " + ("FOR UPDATE" if for_update else "FOR SHARE"),
            (artifact_id,),
        )).fetchone()
        artifact = public_artifact(row)
        if not artifact.chat_compatible:
            raise TrainingError("artifact_not_chat_model", "Only text LoRA artifacts generate Chat replies.", 422)
        if artifact.approved_at is None:
            raise TrainingError("artifact_not_approved", "Approve this model version in Model Lab first.", 409)
        return artifact

    async def import_artifact(self, artifact_id: UUID, root: Path) -> Artifact:
        async with await self.traces.connect() as connection:
            artifact = await self.chat_artifact(artifact_id, connection, for_update=True)
            await to_thread(verify_artifact, root, artifact)
            imported = await (await connection.execute(
                "UPDATE lab_training_artifacts SET imported_at = coalesce(imported_at, clock_timestamp()) "
                "WHERE artifact_id = %s RETURNING imported_at", (artifact_id,),
            )).fetchone()
            return artifact.model_copy(update=imported)

    async def delete_artifact(self, artifact_id: UUID, root: Path) -> None:
        async with await self.traces.connect() as connection:
            await connection.execute(TRAINING_QUEUE_LOCK)
            try:
                row = await (await connection.execute(
                    ARTIFACTS + "WHERE a.artifact_id = %s FOR UPDATE NOWAIT", (artifact_id,),
                )).fetchone()
            except LockNotAvailable:
                raise TrainingError("artifact_in_use", "This model is in use. Try again after the run finishes.", 409) from None
            if public_artifact(row).deleted_at is not None:
                return
            pending = await (await connection.execute(
                JOBS + "WHERE r.status = 'running' AND r.config_snapshot->>'source_artifact_id' = %s LIMIT 1", (str(artifact_id),),
            )).fetchone()
            if pending is not None:
                raise TrainingError("artifact_in_use", "Wait for the queued or running comparison before deleting this model.", 409)
            await to_thread(remove_artifact, root / str(artifact_id))
            await connection.execute("UPDATE lab_training_artifacts SET deleted_at = clock_timestamp() WHERE artifact_id = %s", (artifact_id,))

    async def claim(self, backend: Backend, connection: AsyncConnection) -> tuple[Job, bytes | None] | None:
        async with connection.transaction():
            row = await (await connection.execute(JOBS +
                "WHERE r.status = 'running' AND j.claimed_at IS NULL ORDER BY j.position LIMIT 1 FOR UPDATE OF j SKIP LOCKED",
            )).fetchone()
            if row is None:
                return None
            job = public_job(row)
            snapshot = job.config_snapshot.model_copy(update={"device": backend.device, "libraries": backend.libraries})
            claimed = await (await connection.execute(
                "UPDATE lab_training_jobs SET claimed_at = clock_timestamp() WHERE run_id = %s RETURNING dataset_bytes", (job.run_id,),
            )).fetchone()
            await connection.execute("UPDATE lab_runs SET config_snapshot = %s WHERE run_id = %s", (json_payload(snapshot), job.run_id))
            return job.model_copy(update={"status": "running", "config_snapshot": snapshot}), claimed["dataset_bytes"]

    async def recover(self) -> None:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(JOBS + "WHERE r.status = 'running' AND j.claimed_at IS NOT NULL")).fetchall()
        problem = Problem(code="training_interrupted", message="The training worker stopped. Retry from the pinned inputs; no partial model was registered.")
        for row in rows:
            job = public_job(row)
            events = await self.events(job.run_id)
            latest = {event.span_id: event for event in events}
            for event in latest.values():
                if event.status == "running" and event.stage != "request":
                    await self.traces.append_span(event.model_copy(update={"timestamp": now(), "status": "cancelled", "problem": problem}))
            root = next((event.span_id for event in events if event.stage == "request"), uuid4())
            await self.finish(JobSpan(run_id=job.run_id, trace_id=job.trace_id, request_id=job.request_id, span_id=root,
                                      stage="request", status="failed", timestamp=now(), problem=problem))

    async def pin_dataset(self, run_id: UUID, summary: DatasetSummary) -> None:
        async with await self.traces.connect() as connection:
            await connection.execute("UPDATE lab_runs SET config_snapshot = jsonb_set(config_snapshot, '{dataset}', %s) WHERE run_id = %s",
                                     (json_payload(summary), run_id))

    async def pin_recipe(self, run_id: UUID, recipe: Recipe) -> None:
        async with await self.traces.connect() as connection:
            await connection.execute("UPDATE lab_runs SET config_snapshot = jsonb_set(config_snapshot, '{recipe}', %s) WHERE run_id = %s",
                                     (json_payload(recipe), run_id))

    async def finish(self, span: JobSpan, comparison: Comparison | None = None, artifact: Artifact | None = None,
                     registration: JobSpan | None = None) -> None:
        async with await self.traces.connect() as connection:
            if artifact is not None:
                row = await (await connection.execute(
                    "SELECT coalesce(max(version), 0) + 1 AS version FROM lab_training_artifacts WHERE kind = %s", (artifact.kind,),
                )).fetchone()
                artifact = artifact.model_copy(update={"version": row["version"]})
                await connection.execute(
                    "INSERT INTO lab_training_artifacts (artifact_id, training_run_id, kind, version, payload) VALUES (%s, %s, %s, %s, %s)",
                    (artifact.artifact_id, artifact.training_run_id, artifact.kind, artifact.version, json_payload(artifact)),
                )
            for event in (registration, span):
                if event is not None:
                    await connection.execute("INSERT INTO lab_trace_events (run_id, payload) VALUES (%s, %s)",
                                             (event.run_id, json_payload(event)))
            await connection.execute("UPDATE lab_training_jobs SET comparison = %s, problem = %s WHERE run_id = %s",
                                     (json_payload(comparison) if comparison else None, json_payload(span.problem) if span.problem else None, span.run_id))
            await connection.execute("UPDATE lab_runs SET status = %s, ended_at = %s WHERE run_id = %s",
                                     (span.status, span.timestamp, span.run_id))