import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter
from uuid import UUID, uuid4

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from packages.documents.contracts import (
    JOB_INPUT, Document, DocumentEvent, DocumentHistory, DocumentJob, DocumentSnapshot, DocumentSpan,
    FlushInput, JobInput, PurgeCleanup, Source, StepMetadata, Trigger, UploadInput, Version,
)
from packages.documents.files import MAX_BYTES, MAX_PAGES, MAX_TEXT, DocumentError, DocumentFiles, parser_version
from packages.observability.store import TraceStore
from packages.retrieval.contracts import ChunkMode, ModelIdentity
from packages.retrieval.index import IndexPlan
from packages.retrieval.runtime import collection_for
from packages.retrieval.store import write_indexes


JOBS = (
    "SELECT r.*, j.operation, j.input, j.retry_of, j.processing_at FROM lab_document_jobs AS j "
    "JOIN lab_runs AS r USING (run_id) "
)
ARTIFACT_LOCK = "SELECT pg_advisory_xact_lock(72459015, 1)"


def now() -> datetime:
    return datetime.now(timezone.utc)


def public_job(row) -> DocumentJob:
    status = "queued" if row["status"] == "running" and row["processing_at"] is None else row["status"]
    return DocumentJob.model_validate(row | {"status": status})


class DocumentStore:
    def __init__(self, traces: TraceStore, worker_connection: AsyncConnection | None = None):
        self.traces = traces
        self.worker_connection = worker_connection

    @asynccontextmanager
    async def transaction(self) -> AsyncIterator[AsyncConnection]:
        if self.worker_connection is None:
            async with await self.traces.connect() as connection:
                yield connection
        else:
            async with self.worker_connection.transaction():
                yield self.worker_connection

    @staticmethod
    async def write_event(connection: AsyncConnection, span: DocumentSpan) -> None:
        await connection.execute(
            "INSERT INTO lab_trace_events (run_id, payload) VALUES (%s, %s)",
            (span.run_id, Jsonb(span.model_dump(mode="json"))),
        )

    async def append(self, span: DocumentSpan) -> None:
        async with self.transaction() as connection:
            await self.write_event(connection, span)

    @staticmethod
    async def cache_origin(connection: AsyncConnection, run_id: UUID) -> None:
        await connection.execute("SELECT set_config('genai.workflow_run_id', %s, true)", (str(run_id),))

    async def enqueue(
        self, payload: JobInput, key: UUID, trigger: Trigger = "manual", retry_of: UUID | None = None,
        *, stage_artifact: Callable[[], str] | None = None,
    ) -> DocumentJob:
        request = payload.model_dump(mode="json", exclude_none=True)
        async with self.transaction() as connection:
            if isinstance(payload, UploadInput):
                await connection.execute(ARTIFACT_LOCK)
            await connection.execute("SELECT pg_advisory_xact_lock(72459014, hashtext(%s))", (str(key),))
            existing = await (await connection.execute(JOBS + "WHERE j.idempotency_key = %s", (key,))).fetchone()
            if existing is not None:
                job = public_job(existing)
                if existing["input"] != request or job.retry_of != retry_of or job.config_snapshot.trigger != trigger:
                    raise DocumentError("idempotency_conflict", "This key was already used for a different action.", 409)
                return job
            if stage_artifact is not None:
                await asyncio.to_thread(stage_artifact)
            job = DocumentJob(
                run_id=uuid4(), trace_id=uuid4(), request_id=uuid4(), started_at=now(), operation=payload.operation,
                status="queued", processing_at=None, retry_of=retry_of,
                config_snapshot=DocumentSnapshot(
                    trigger=trigger, parsers={"text": parser_version("file.txt"), "pdf": parser_version("file.pdf")},
                    max_file_bytes=MAX_BYTES, max_pdf_pages=MAX_PAGES, max_text_characters=MAX_TEXT,
                ),
            )
            await connection.execute(
                "INSERT INTO lab_runs (run_id, trace_id, request_id, kind, status, config_snapshot, started_at) "
                "VALUES (%s, %s, %s, 'document_sync', 'running', %s, %s)",
                (job.run_id, job.trace_id, job.request_id, Jsonb(job.config_snapshot.model_dump()), job.started_at),
            )
            await connection.execute(
                "INSERT INTO lab_document_jobs (run_id, operation, idempotency_key, input, retry_of) "
                "VALUES (%s, %s, %s, %s, %s)", (job.run_id, job.operation, key, Jsonb(request), retry_of),
            )
            await self.write_event(connection, DocumentSpan(
                run_id=job.run_id, trace_id=job.trace_id, request_id=job.request_id, span_id=uuid4(),
                stage="queue", status="succeeded", timestamp=job.started_at,
                metadata=StepMetadata(source="upload", sha256=payload.sha256, size_bytes=payload.size_bytes)
                if isinstance(payload, UploadInput) else None,
            ))
            return job

    async def job(self, run_id: UUID) -> DocumentJob:
        async with self.transaction() as connection:
            row = await (await connection.execute(JOBS + "WHERE j.run_id = %s", (run_id,))).fetchone()
        if row is None:
            raise DocumentError("unknown_job", "This document job was not found.", 404)
        return public_job(row)

    async def jobs(self) -> list[DocumentJob]:
        async with self.transaction() as connection:
            rows = await (await connection.execute(JOBS + "ORDER BY j.position DESC LIMIT 50")).fetchall()
        return [public_job(row) for row in rows]

    async def retry(self, run_id: UUID, key: UUID) -> DocumentJob:
        async with self.transaction() as connection:
            row = await (await connection.execute(JOBS + "WHERE j.run_id = %s", (run_id,))).fetchone()
        if row is None:
            raise DocumentError("unknown_job", "This document job was not found.", 404)
        if row["status"] != "failed":
            raise DocumentError("job_not_failed", "Only a failed job can be retried.", 409)
        payload = JOB_INPUT.validate_python(row["input"])
        if isinstance(payload, FlushInput):
            if not payload.permanent:
                raise DocumentError("purge_confirmation", "Confirm a new flush with DELETE ALL to permanently delete documents.", 409)
            payload = payload.model_copy(update={"resume_from": payload.resume_from or run_id})
        return await self.enqueue(payload, key, "retry", run_id)

    async def events(self, run_id: UUID, after: int) -> list[DocumentEvent]:
        async with self.transaction() as connection:
            rows = await (await connection.execute(
                "SELECT sequence, payload FROM lab_trace_events WHERE run_id = %s AND sequence > %s ORDER BY sequence",
                (run_id, after),
            )).fetchall()
        return [DocumentEvent.model_validate(row["payload"] | {"sequence": row["sequence"]}) for row in rows]

    async def claim(self) -> tuple[DocumentJob, JobInput, DocumentSpan] | None:
        async with self.transaction() as connection:
            row = await (await connection.execute(JOBS +
                "WHERE r.status = 'running' ORDER BY j.position LIMIT 1 FOR UPDATE OF j"
            )).fetchone()
            if row is None:
                return None
            restarted = row["processing_at"] is not None
            processing_at = now()
            job = public_job(row | {"processing_at": processing_at})
            if restarted:
                prior = await (await connection.execute(
                    "SELECT DISTINCT ON (payload->>'span_id') payload FROM lab_trace_events "
                    "WHERE run_id = %s ORDER BY payload->>'span_id', sequence DESC", (job.run_id,),
                )).fetchall()
                for entry in prior:
                    span = DocumentSpan.model_validate(entry["payload"])
                    if span.status == "running":
                        await self.write_event(connection, span.model_copy(update={
                            "status": "cancelled", "timestamp": processing_at,
                            "reason": "The worker stopped before this stage completed.",
                        }))
            workflow = DocumentSpan(
                run_id=job.run_id, trace_id=job.trace_id, request_id=job.request_id, span_id=uuid4(),
                stage="workflow", status="running", timestamp=processing_at,
                reason="Resuming after a worker interruption." if restarted else None,
            )
            await connection.execute(
                "UPDATE lab_document_jobs SET processing_at = %s WHERE run_id = %s", (processing_at, job.run_id),
            )
            await self.write_event(connection, workflow)
            return job, JOB_INPUT.validate_python(row["input"]), workflow

    async def finish(self, span: DocumentSpan) -> None:
        async with self.transaction() as connection:
            await connection.execute(
                "UPDATE lab_runs SET status = %s, ended_at = %s WHERE run_id = %s",
                (span.status, span.timestamp, span.run_id),
            )
            await self.write_event(connection, span)

    async def documents(self, include_deleted: bool) -> list[Document]:
        async with self.transaction() as connection:
            rows = await (await connection.execute(
                "SELECT * FROM lab_documents WHERE scope = 'local' AND (%s OR state <> 'deleted') "
                "ORDER BY updated_at DESC, document_id", (include_deleted,),
            )).fetchall()
        return [Document.model_validate(row) for row in rows]

    async def folder_documents(self) -> list[Document]:
        async with self.transaction() as connection:
            rows = await (await connection.execute(
                "SELECT * FROM lab_documents WHERE scope = 'local' AND source = 'folder' "
                "AND (state <> 'deleted' OR deletion_reason = 'requested') ORDER BY name",
            )).fetchall()
        return [Document.model_validate(row) for row in rows]

    async def document(self, document_id: UUID) -> Document:
        async with self.transaction() as connection:
            row = await (await connection.execute(
                "SELECT * FROM lab_documents WHERE scope = 'local' AND document_id = %s", (document_id,),
            )).fetchone()
        if row is None:
            raise DocumentError("unknown_document", "This document was not found.", 404)
        return Document.model_validate(row)

    async def history(self, document_id: UUID) -> DocumentHistory:
        async with self.transaction() as connection:
            row = await (await connection.execute(
                "SELECT to_jsonb(d) AS document, coalesce(jsonb_agg(to_jsonb(v) ORDER BY v.version DESC) "
                "FILTER (WHERE v.version_id IS NOT NULL), '[]'::jsonb) AS versions FROM lab_documents AS d "
                "LEFT JOIN lab_document_versions AS v USING (document_id) "
                "WHERE d.scope = 'local' AND d.document_id = %s GROUP BY d.document_id", (document_id,),
            )).fetchone()
        if row is None:
            raise DocumentError("unknown_document", "This document was not found.", 404)
        return DocumentHistory.model_validate(row)

    async def version(self, document_id: UUID, version_id: UUID) -> Version:
        async with self.transaction() as connection:
            row = await (await connection.execute(
                "SELECT v.* FROM lab_document_versions AS v JOIN lab_documents AS d USING (document_id) "
                "WHERE d.scope = 'local' AND v.document_id = %s AND v.version_id = %s", (document_id, version_id),
            )).fetchone()
        if row is None:
            raise DocumentError("unknown_version", "This document version was not found.", 404)
        return Version.model_validate(row)

    async def source(self, source: Source, name: str) -> tuple[Document | None, Version | None, Version | None]:
        async with self.transaction() as connection:
            row = await (await connection.execute(
                "SELECT * FROM lab_documents WHERE scope = 'local' AND source = %s AND name = %s", (source, name),
            )).fetchone()
            if row is None:
                return None, None, None
            document = Document.model_validate(row)
            cursor = await connection.execute(
                "SELECT * FROM lab_document_versions WHERE document_id = %s ORDER BY version DESC LIMIT 1",
                (document.document_id,),
            )
            latest = Version.model_validate(await cursor.fetchone())
            active = latest
            if document.active_version_id is None:
                active = None
            elif document.active_version_id != latest.version_id:
                cursor = await connection.execute(
                    "SELECT * FROM lab_document_versions WHERE version_id = %s", (document.active_version_id,),
                )
                active = Version.model_validate(await cursor.fetchone())
            return document, latest, active

    async def save_version(
        self, source: Source, name: str, existing: Document | None, version: Version, events: list[DocumentSpan],
        indexes: tuple[IndexPlan, ...] = (),
    ) -> None:
        started = perf_counter()
        async with self.transaction() as connection:
            if existing is None:
                await connection.execute(
                    "INSERT INTO lab_documents (document_id, source, name, state) VALUES (%s, %s, %s, 'failed')",
                    (version.document_id, source, name),
                )
            fields = version.model_dump(exclude={"problem"}) | {
                "problem": Jsonb(version.problem.model_dump()) if version.problem else None,
            }
            await connection.execute(
                "INSERT INTO lab_document_versions (version_id, document_id, version, sha256, size_bytes, parser_version, "
                "state, text_sha256, text_characters, page_count, problem, created_at) "
                "VALUES (%(version_id)s, %(document_id)s, %(version)s, %(sha256)s, %(size_bytes)s, %(parser_version)s, "
                "%(state)s, %(text_sha256)s, %(text_characters)s, %(page_count)s, %(problem)s, %(created_at)s)", fields,
            )
            if version.state == "parsed":
                await write_indexes(connection, indexes)
                if events:
                    await self.cache_origin(connection, events[0].run_id)
                await connection.execute(
                    "UPDATE lab_documents SET state = 'ready', active_version_id = %s, deletion_reason = NULL, "
                    "updated_at = clock_timestamp() WHERE document_id = %s", (version.version_id, version.document_id),
                )
            else:
                await connection.execute(
                    "UPDATE lab_documents SET updated_at = clock_timestamp() WHERE document_id = %s", (version.document_id,),
                )
            for event in events:
                if event.stage == "activate" and event.status == "succeeded":
                    event = event.model_copy(update={"timestamp": now(), "duration_ms": (perf_counter() - started) * 1000})
                await self.write_event(connection, event)

    async def activate_indexes(self, document: Document, indexes: list[IndexPlan], event: DocumentSpan) -> None:
        started = perf_counter()
        async with self.transaction() as connection:
            row = await (await connection.execute(
                "SELECT active_version_id FROM lab_documents WHERE document_id = %s AND scope = 'local' FOR UPDATE",
                (document.document_id,),
            )).fetchone()
            if row is None or row["active_version_id"] != document.active_version_id:
                raise DocumentError("sources_changed", "The source changed while reindexing. Retry the job.", 409)
            await write_indexes(connection, indexes)
            await self.write_event(connection, event.model_copy(update={
                "timestamp": now(), "duration_ms": (perf_counter() - started) * 1000,
            }))

    async def tombstone(self, document: Document, reason: str, event: DocumentSpan) -> None:
        started = perf_counter()
        async with self.transaction() as connection:
            await self.cache_origin(connection, event.run_id)
            await connection.execute(
                "UPDATE lab_documents SET state = 'deleted', active_version_id = NULL, deletion_reason = %s, "
                "updated_at = clock_timestamp() WHERE document_id = %s", (reason, document.document_id),
            )
            await self.write_event(connection, event.model_copy(update={
                "timestamp": now(), "duration_ms": (perf_counter() - started) * 1000,
            }))

    async def activate_chunk_mode(self, mode: ChunkMode, event: DocumentSpan) -> None:
        async with self.transaction() as connection:
            await self.cache_origin(connection, event.run_id)
            await connection.execute("UPDATE lab_knowledge_settings SET chunk_mode = %s WHERE scope = 'local'", (mode,))
            await self.write_event(connection, event)

    async def inbox_paused(self) -> bool:
        async with self.transaction() as connection:
            row = await (await connection.execute(
                "SELECT inbox_paused FROM lab_knowledge_settings WHERE scope = 'local'",
            )).fetchone()
        return row["inbox_paused"]

    async def resume_inbox(self) -> None:
        async with self.transaction() as connection:
            await connection.execute("UPDATE lab_knowledge_settings SET inbox_paused = false WHERE scope = 'local'")

    async def prepare_purge(self, files: DocumentFiles, event: DocumentSpan, resume_from: UUID | None) -> PurgeCleanup | None:
        started = perf_counter()
        run_id = resume_from or event.run_id
        async with self.transaction() as connection:
            entry = await (await connection.execute(
                "SELECT cleanup FROM lab_document_purges WHERE run_id = %s", (run_id,),
            )).fetchone()
            if entry is not None:
                await self.write_event(connection, event.model_copy(update={
                    "status": "skipped", "reason": "Registry already cleared; resume only the recorded cleanup.",
                }))
                return PurgeCleanup.model_validate(entry["cleanup"]) if entry["cleanup"] is not None else None
            if resume_from is not None:
                raise DocumentError("purge_not_prepared", "No cleanup was recorded. Confirm a new flush to clear the library.", 409)

            await connection.execute(ARTIFACT_LOCK)
            registered = await (await connection.execute(
                "SELECT i.collection, i.index_id FROM lab_retrieval_indexes i JOIN lab_documents d USING (document_id) "
                "WHERE d.scope = 'local'",
            )).fetchall()
            indexes = {(row["collection"], row["index_id"]) for row in registered}
            staged = await (await connection.execute(
                "SELECT DISTINCT e.payload->'metadata' AS metadata FROM lab_trace_events e "
                "JOIN lab_document_jobs j USING (run_id) "
                "WHERE e.payload->>'stage' = 'embed' AND e.payload->>'status' = 'succeeded' "
                "AND jsonb_typeof(e.payload->'metadata'->'index_ids') = 'array' "
                "AND j.position > COALESCE((SELECT max(previous.position) FROM lab_document_purges p "
                "JOIN lab_document_jobs previous USING (run_id) WHERE p.cleanup IS NULL), 0)",
            )).fetchall()
            for entry in staged:
                model = StepMetadata.model_validate(entry["metadata"])
                if model.embedding_model and model.embedding_digest and model.vector_dimension:
                    collection = collection_for(ModelIdentity(name=model.embedding_model, digest=model.embedding_digest), model.vector_dimension)
                    indexes.update((collection, index_id) for index_id in model.index_ids or [])
            artifacts = await asyncio.to_thread(files.artifact_keys)
            await self.cache_origin(connection, event.run_id)
            await connection.execute(
                "UPDATE lab_documents SET state = 'deleted', active_version_id = NULL, deletion_reason = 'requested', "
                "updated_at = clock_timestamp() WHERE scope = 'local' AND active_version_id IS NOT NULL",
            )
            await connection.execute(
                "DELETE FROM lab_retrieval_indexes i USING lab_documents d WHERE i.document_id = d.document_id AND d.scope = 'local'",
            )
            await connection.execute(
                "DELETE FROM lab_document_versions v USING lab_documents d WHERE v.document_id = d.document_id AND d.scope = 'local'",
            )
            removed = await connection.execute("DELETE FROM lab_documents WHERE scope = 'local'")
            cleanup = PurgeCleanup(indexes=sorted(indexes), artifacts=artifacts, documents=removed.rowcount)
            await connection.execute("INSERT INTO lab_document_purges (run_id, cleanup) VALUES (%s, %s)",
                                     (run_id, Jsonb(cleanup.model_dump(mode="json"))))
            await connection.execute("UPDATE lab_knowledge_settings SET inbox_paused = true WHERE scope = 'local'")
            await self.write_event(connection, event.model_copy(update={
                "timestamp": now(), "duration_ms": (perf_counter() - started) * 1000,
                "counts": {"deleted": removed.rowcount},
            }))
            return cleanup

    async def complete_purge(self, run_id: UUID, cleanup: PurgeCleanup, files: DocumentFiles) -> int:
        async with self.transaction() as connection:
            await connection.execute(ARTIFACT_LOCK)
            retained = await (await connection.execute(
                "SELECT sha256 FROM lab_document_versions UNION SELECT text_sha256 FROM lab_document_versions "
                "UNION SELECT j.input->>'sha256' FROM lab_document_jobs j JOIN lab_runs r USING (run_id) "
                "WHERE j.operation = 'upload' AND r.status = 'running'",
            )).fetchall()
            discarded = set(cleanup.artifacts) - {row["sha256"] for row in retained}
            await asyncio.to_thread(files.discard_artifacts, discarded)
            await connection.execute("UPDATE lab_document_purges SET cleanup = NULL WHERE run_id = %s", (run_id,))
            return len(discarded)