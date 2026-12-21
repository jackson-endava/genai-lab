import asyncio
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from inspect import isawaitable
from time import monotonic, perf_counter
from uuid import UUID, uuid4, uuid5

from packages.documents.contracts import (
    DeleteInput, Document, DocumentSpan, FlushInput, Outcome, RechunkInput, ReindexInput, ScanInput, Source, Stage,
    StepMetadata, UploadInput, Version,
)
from packages.documents.files import DocumentError, DocumentFiles, ParsedText, digest, file_suffix, parse_document, parser_version
from packages.documents.store import DocumentStore, now
from packages.observability.contracts import Problem, SpanStatus
from packages.retrieval.contracts import ChunkMode
from packages.retrieval.index import IndexPlan, prepare
from packages.retrieval.runtime import RetrievalRuntime
from packages.retrieval.store import IndexStore


def problem(error: DocumentError) -> Problem:
    return Problem(code=error.code, message=str(error))


def event(parent: DocumentSpan, stage: Stage, status: SpanStatus, **details) -> DocumentSpan:
    return DocumentSpan(
        run_id=parent.run_id, trace_id=parent.trace_id, request_id=parent.request_id,
        parent_span_id=parent.span_id, span_id=uuid4(), stage=stage, status=status, timestamp=now(), **details,
    )


def index_details(metadata: StepMetadata, plans: list[IndexPlan]) -> StepMetadata:
    return metadata.model_copy(update={
        "index_ids": [plan.index_id for plan in plans], "indexed_chunks": sum(len(plan.vectors) for plan in plans),
        "embedding_model": plans[0].embedding.name, "embedding_digest": plans[0].embedding.digest,
        "vector_dimension": plans[0].dimension,
    })


@dataclass(frozen=True)
class Step:
    span: DocumentSpan
    started: float

    def end(self, status: SpanStatus, **details) -> DocumentSpan:
        return self.span.model_copy(update={
            "status": status, "timestamp": now(), "duration_ms": (perf_counter() - self.started) * 1000, **details,
        })


class DocumentWorker:
    def __init__(self, store: DocumentStore, files: DocumentFiles, retrieval: RetrievalRuntime | None = None):
        self.store = store
        self.files = files
        self.retrieval = retrieval
        self.indexes = IndexStore(store.traces, files)

    async def begin(self, parent: DocumentSpan, stage: Stage, **details) -> Step:
        step = Step(event(parent, stage, "running", **details), perf_counter())
        await self.store.append(step.span)
        return step

    async def build_indexes(self, parent: DocumentSpan, document_id: UUID, version_id: UUID, name: str,
                            parsed: ParsedText, lineage: dict) -> list[IndexPlan]:
        if self.retrieval is None or not self.retrieval.model:
            raise DocumentError("embedding_configuration", "Set EMBEDDING_MODEL_NAME and restart the document worker.", 503)

        async def observe(stage: Stage, action, *args):
            step = await self.begin(parent, stage, **lineage)
            try:
                result = action(*args)
                if isawaitable(result):
                    result = await result
            except DocumentError as error:
                await self.store.append(step.end("failed", outcome="failed", problem=problem(error)))
                raise
            fields = {"metadata": index_details(lineage["metadata"], result)} if stage == "embed" else {}
            await self.store.append(step.end("succeeded", **fields))
            return result

        return await prepare(self.retrieval, document_id, version_id, name, parsed, observe)

    async def prune_indexes(self, parent: DocumentSpan, document_id: UUID) -> None:
        if self.retrieval is None or not (obsolete := await self.indexes.obsolete(document_id)):
            return
        step = await self.begin(parent, "index_cleanup", document_id=document_id)
        try:
            for collection, index_id in obsolete:
                await self.retrieval.remove(collection, index_id)
        except DocumentError as error:
            await self.store.append(step.end("failed", problem=problem(error), reason="Inactive indexes are already excluded from searches."))
        else:
            await self.store.append(step.end("succeeded"))

    async def ingest(
        self, parent: DocumentSpan, source: Source, name: str, read: Callable[[], bytes], retry: bool,
    ) -> Outcome:
        detect = await self.begin(parent, "detect", metadata=StepMetadata(source=source))
        document, latest, active = await self.store.source(source, name)
        before = active.version_id if active else None
        lineage = {
            "document_id": document.document_id if document else None, "before_version_id": before,
            "after_version_id": before, "metadata": StepMetadata(source=source, previous_sha256=active.sha256 if active else None),
        }
        try:
            data = read()
            content_hash = digest(data)
            parser = parser_version(name)
        except DocumentError as error:
            await self.store.append(detect.end("failed", outcome="failed", problem=problem(error), **lineage))
            await self.store.append(event(parent, "parse", "skipped", reason="Source reading did not succeed.", **lineage))
            await self.store.append(event(parent, "activate", "skipped", reason="No new parsed version is available.", **lineage))
            return "failed"

        metadata = StepMetadata(source=source, sha256=content_hash, previous_sha256=active.sha256 if active else None,
                                size_bytes=len(data), parser_version=parser)
        lineage["metadata"] = metadata
        unchanged = active is not None and (active.sha256, active.parser_version) == (content_hash, parser)
        suppressed = (source == "folder" and document is not None and document.deletion_reason == "requested"
                      and latest is not None and latest.sha256 == content_hash)
        if unchanged or suppressed:
            reason = "The same bytes and parser are already active." if unchanged else "The unchanged source is tombstoned."
            await self.store.append(detect.end("succeeded", outcome="unchanged", reason=reason, **lineage))
            await self.store.append(event(parent, "parse", "skipped", reason=reason, **lineage))
            await self.store.append(event(parent, "activate", "skipped", reason=reason, **lineage))
            await self.prune_indexes(parent, document.document_id)
            return "unchanged"

        await self.store.append(detect.end("succeeded", **lineage))
        if (not retry and latest is not None and latest.state == "failed"
                and (latest.sha256, latest.parser_version) == (content_hash, parser)):
            await self.store.append(event(parent, "parse", "failed", outcome="failed", problem=latest.problem,
                                          reason="These bytes failed previously; correct the source or explicitly retry.",
                                          attempted_version_id=latest.version_id, **lineage))
            await self.store.append(event(parent, "activate", "skipped", reason="No new parsed version is available.", **lineage))
            return "failed"

        parse = await self.begin(parent, "parse", **lineage)
        fields = dict(
            document_id=document.document_id if document else uuid4(),
            version_id=uuid5(parent.run_id, f"{source}/{name}/{content_hash}/{parser}"),
            version=latest.version + 1 if latest else 1, sha256=content_hash, size_bytes=len(data),
            parser_version=parser, created_at=now(),
        )
        try:
            if source == "folder":
                self.files.put(data)
            parsed = parse_document(name, data)
            text_hash = self.files.put(parsed.text.encode("utf-8"))
        except DocumentError as error:
            failure = problem(error)
            activation = event(parent, "activate", "skipped", reason="No new parsed version is available.", **lineage)
            if error.code == "artifact_storage":
                await self.store.append(parse.end("failed", outcome="failed", problem=failure))
                await self.store.append(activation)
            else:
                version = Version(state="failed", problem=failure, **fields)
                await self.store.save_version(source, name, document, version, [
                    parse.end("failed", document_id=version.document_id, attempted_version_id=version.version_id,
                              outcome="failed", problem=failure),
                    activation.model_copy(update={"document_id": version.document_id}),
                ])
            return "failed"

        version = Version(state="parsed", text_sha256=text_hash, text_characters=len(parsed.text),
                          page_count=parsed.page_count, **fields)
        extracted = metadata.model_copy(update={"page_count": version.page_count, "text_characters": version.text_characters})
        outcome = "inserted" if latest is None else "updated"
        parse_done = parse.end("succeeded", metadata=extracted)
        plans = []
        if self.retrieval is not None and self.retrieval.model:
            await self.store.append(parse_done)
            try:
                plans = await self.build_indexes(parent, version.document_id, version.version_id, name, parsed,
                                                 lineage | {"metadata": extracted})
                extracted = index_details(extracted, plans)
            except DocumentError:
                await self.store.append(event(parent, "activate", "skipped", reason="Index preparation failed; the prior version is unchanged.",
                                              **lineage))
                return "failed"
        events = [] if plans else [parse_done.model_copy(update={"document_id": version.document_id, "attempted_version_id": version.version_id})]
        events.append(
            event(parent, "activate", "succeeded", document_id=version.document_id, before_version_id=before,
                  after_version_id=version.version_id, attempted_version_id=version.version_id, outcome=outcome, metadata=extracted)
        )
        await self.store.save_version(source, name, document, version, events, tuple(plans))
        if document:
            await self.prune_indexes(parent, document.document_id)
        return outcome

    async def reindex(self, parent: DocumentSpan, document_id: UUID) -> Outcome:
        document = await self.store.document(document_id)
        if document.active_version_id is None:
            raise DocumentError("inactive_document", "Only a source with an active parsed version can be reindexed.", 409)
        version = await self.store.version(document_id, document.active_version_id)
        metadata = StepMetadata(source=document.source, sha256=version.sha256, size_bytes=version.size_bytes,
                                parser_version=version.parser_version, page_count=version.page_count,
                                text_characters=version.text_characters)
        lineage = dict(document_id=document_id, before_version_id=version.version_id, after_version_id=version.version_id,
                       metadata=metadata)
        step = await self.begin(parent, "parse", **lineage)
        try:
            parsed = parse_document(document.name, self.files.get(version.sha256))
            if digest(parsed.text.encode()) != version.text_sha256:
                raise DocumentError("parser_changed", "Extraction no longer matches the saved version. Submit the file again using the current parser.", 409)
        except DocumentError as error:
            await self.store.append(step.end("failed", problem=problem(error)))
            raise
        await self.store.append(step.end("succeeded", reason="The original artifact matches the saved extraction."))
        try:
            plans = await self.build_indexes(parent, document_id, version.version_id, document.name, parsed, lineage)
        except DocumentError:
            await self.store.append(event(parent, "activate", "skipped", reason="Index preparation failed; the current version is unchanged.", **lineage))
            raise
        await self.store.activate_indexes(document, plans, event(
            parent, "activate", "succeeded", reason="Index versions are ready; the document version is unchanged.",
            **(lineage | {"metadata": index_details(metadata, plans)}),
        ))
        await self.prune_indexes(parent, document_id)
        return "unchanged"

    async def rechunk(self, parent: DocumentSpan, mode: ChunkMode) -> Counter[Outcome]:
        if self.retrieval is None or not self.retrieval.model:
            raise DocumentError("embedding_configuration", "Set EMBEDDING_MODEL_NAME and restart the document worker.", 503)
        model = await self.retrieval.identify()
        counts: Counter[Outcome] = Counter()
        for document in await self.store.documents(False):
            if document.active_version_id is not None:
                counts[await self.reindex(parent, document.document_id)] += 1
        if await self.retrieval.identify() != model:
            raise DocumentError("embedding_changed", "The embedding model changed during rechunking. Retry with a stable model tag.", 409)
        await self.store.activate_chunk_mode(mode, event(
            parent, "activate", "succeeded", reason=f"Default chunk strategy changed to {mode} after rebuilding active sources.",
        ))
        return counts

    async def flush(self, parent: DocumentSpan, action: FlushInput) -> Counter[Outcome]:
        if not action.permanent:
            raise DocumentError("purge_confirmation", "Confirm a new flush with DELETE ALL to permanently delete documents.", 409)
        counts: Counter[Outcome] = Counter()
        cleanup_plan = await self.store.prepare_purge(self.files, event(
            parent, "tombstone", "succeeded", reason="Deleted Knowledge Base registry, versions, and index metadata; paused inbox watching.",
        ), action.resume_from)
        cleanup = await self.begin(parent, "index_cleanup")
        if cleanup_plan is None:
            await self.store.append(cleanup.end("skipped", reason="The recorded purge already finished."))
            return counts
        counts["deleted"] = cleanup_plan.documents
        try:
            if cleanup_plan.indexes and self.retrieval is None:
                raise DocumentError("qdrant_configuration", "Start the document worker with the local Qdrant configuration.", 503)
            for collection, index_id in cleanup_plan.indexes:
                await self.retrieval.remove(collection, index_id)
                await self.retrieval.verify(collection, index_id, 0, missing=True)
            discarded = await self.store.complete_purge(action.resume_from or parent.run_id, cleanup_plan, self.files)
        except DocumentError as error:
            await self.store.append(cleanup.end("failed", problem=problem(error)))
            raise
        await self.store.append(cleanup.end("succeeded", reason=f"Cleared {len(cleanup_plan.indexes)} vector indexes and {discarded} unreferenced artifacts."))
        return counts

    async def remove(self, parent: DocumentSpan, document: Document, reason: str) -> Outcome:
        already_deleted = document.state == "deleted"
        metadata = StepMetadata(source=document.source)
        if already_deleted and reason == "requested":
            await self.store.append(event(parent, "tombstone", "skipped", document_id=document.document_id, metadata=metadata,
                                          outcome="unchanged", reason="The document is already tombstoned."))
            await self.prune_indexes(parent, document.document_id)
            return "unchanged"
        outcome = "unchanged" if already_deleted else "deleted"
        await self.store.tombstone(document, reason, event(
            parent, "tombstone", "succeeded", document_id=document.document_id, outcome=outcome,
            before_version_id=document.active_version_id, metadata=metadata,
            reason="The source is no longer in the inbox." if reason == "missing" else "Deletion was requested.",
        ))
        await self.prune_indexes(parent, document.document_id)
        return outcome

    async def scan(self, parent: DocumentSpan, retry: bool) -> Counter[Outcome]:
        metadata = StepMetadata(source="folder")
        scan = await self.begin(parent, "scan", metadata=metadata)
        counts: Counter[Outcome] = Counter()
        try:
            with self.files.folder() as inbox:
                await self.store.append(scan.end("succeeded", metadata=StepMetadata(source="folder", inbox_entries=len(inbox.entries))))
                for name in sorted(inbox.entries):
                    try:
                        file_suffix(name)
                    except DocumentError:
                        counts["ignored"] += 1
                        continue
                    outcome = await self.ingest(parent, "folder", name, lambda: inbox.read(name), retry)
                    counts[outcome] += 1

                reconcile = await self.begin(parent, "reconcile", metadata=metadata)
                try:
                    for document in await self.store.folder_documents():
                        if inbox.missing(document.name):
                            counts[await self.remove(reconcile.span, document, "missing")] += 1
                except DocumentError as error:
                    await self.store.append(reconcile.end("failed", problem=problem(error)))
                    counts["failed"] += 1
                else:
                    await self.store.append(reconcile.end("succeeded"))
        except DocumentError as error:
            await self.store.append(scan.end("failed", problem=problem(error)))
            counts["failed"] += 1
        return counts

    async def process_next(self) -> bool:
        claimed = await self.store.claim()
        if claimed is None:
            return False
        job, action, span = claimed
        workflow = Step(span, perf_counter())
        counts: Counter[Outcome] = Counter()
        failure = None
        try:
            retry = job.config_snapshot.trigger == "retry"
            if isinstance(action, UploadInput):
                outcome = await self.ingest(span, "upload", action.name, lambda: self.files.get(action.sha256), retry)
                counts[outcome] += 1
            elif isinstance(action, DeleteInput):
                counts[await self.remove(span, await self.store.document(action.document_id), "requested")] += 1
            elif isinstance(action, ReindexInput):
                counts[await self.reindex(span, action.document_id)] += 1
            elif isinstance(action, RechunkInput):
                counts = await self.rechunk(span, action.mode)
            elif isinstance(action, FlushInput):
                counts = await self.flush(span, action)
            elif job.config_snapshot.trigger == "watch" and await self.store.inbox_paused():
                await self.store.append(event(span, "scan", "skipped", reason="Inbox watching is paused after a flush. Run a manual scan to resume."))
            else:
                counts = await self.scan(span, retry)
                if job.config_snapshot.trigger != "watch" and not counts["failed"]:
                    await self.store.resume_inbox()
        except DocumentError as error:
            counts["failed"] += 1
            failure = problem(error)

        status = "failed" if counts["failed"] else "succeeded"
        if counts["failed"] and failure is None:
            failure = Problem(code="document_job_failed", message="One or more stages failed; inspect the saved events.")
        await self.store.finish(workflow.end(status, counts=dict(counts), problem=failure))
        print(f"Document job {job.run_id}: {status}.", flush=True)
        return True

    async def run(self, interval: int, *, drain: bool = False) -> None:
        last_signature = None
        next_scan = monotonic() + interval
        while True:
            if interval and monotonic() >= next_scan:
                next_scan = monotonic() + interval
                try:
                    with self.files.folder() as inbox:
                        signature = inbox.signature()
                except DocumentError as error:
                    signature = (error.code,)
                if signature != last_signature:
                    await self.store.enqueue(ScanInput(), uuid4(), "watch")
                    last_signature = signature
            if not await self.process_next():
                if drain:
                    return
                await asyncio.sleep(0.5)