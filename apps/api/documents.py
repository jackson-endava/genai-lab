import asyncio
from dataclasses import dataclass
from typing import Annotated, Literal
from urllib.parse import quote
from uuid import UUID

import psycopg
from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict
from starlette.requests import ClientDisconnect

from apps.api.http import event_frame, event_stream, local_origin
from apps.api.retrieval import require_retrieval
from packages.documents.contracts import (
    DeleteInput, Document, DocumentHistory, DocumentJob, FlushInput, RechunkInput, ReindexInput, ScanInput, UploadInput,
)
from packages.documents.files import MAX_BYTES, DocumentError, DocumentFiles, digest, file_suffix
from packages.documents.store import DocumentStore
from packages.observability.contracts import Problem
from packages.retrieval.contracts import ChunkMode


@dataclass(frozen=True)
class DocumentServices:
    store: DocumentStore
    files: DocumentFiles


class RechunkAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: ChunkMode
    confirm: Literal[True]


class FlushAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation: Literal["DELETE ALL"]


def require_documents(request: Request) -> DocumentServices:
    services = request.app.state.lab
    if services.documents is None:
        raise DocumentError("document_settings", services.document_error or services.store_error, 503)
    return services.documents


Library = Annotated[DocumentServices, Depends(require_documents)]
ActionKey = Annotated[UUID, Header(alias="Idempotency-Key")]
Cursor = Annotated[int, Header(ge=0, le=2**63 - 1)]
ARTIFACT_HEADERS = {"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
router = APIRouter(prefix="/api/documents", tags=["documents"])


@router.get("", response_model=list[Document])
async def list_documents(library: Library, include_deleted: bool = False):
    return await library.store.documents(include_deleted)


@router.post(
    "/upload", status_code=202, response_model=DocumentJob, dependencies=[Depends(local_origin)],
    openapi_extra={"requestBody": {"required": True, "content": {
        "application/octet-stream": {"schema": {"type": "string", "format": "binary"}},
    }}},
)
async def upload(
    request: Request, library: Library, idempotency_key: ActionKey,
    filename: Annotated[str, Query(min_length=1, max_length=255)],
):
    file_suffix(filename)
    media_type = request.headers.get("content-type", "").split(";", 1)[0].strip().lower()
    if media_type != "application/octet-stream":
        raise DocumentError("upload_type", "Send the file bytes as application/octet-stream.", 415)
    data = bytearray()
    try:
        async for part in request.stream():
            if len(data) + len(part) > MAX_BYTES:
                raise DocumentError("file_limit", "Each file is limited to 10 MiB.", 413)
            data.extend(part)
    except ClientDisconnect:
        raise DocumentError("upload_interrupted", "Upload interrupted; submit the file again.") from None
    content = bytes(data)
    return await library.store.enqueue(
        UploadInput(name=filename, sha256=digest(content), size_bytes=len(content)), idempotency_key,
        stage_artifact=lambda: library.files.put(content),
    )


@router.post("/sync", status_code=202, response_model=DocumentJob, dependencies=[Depends(local_origin)])
async def sync_folder(library: Library, idempotency_key: ActionKey):
    return await library.store.enqueue(ScanInput(), idempotency_key)


@router.post("/rechunk", status_code=202, response_model=DocumentJob,
             dependencies=[Depends(local_origin), Depends(require_retrieval)])
async def rechunk(body: RechunkAction, library: Library, idempotency_key: ActionKey):
    return await library.store.enqueue(RechunkInput(mode=body.mode), idempotency_key)


@router.post("/flush", status_code=202, response_model=DocumentJob, dependencies=[Depends(local_origin)])
async def flush(_: FlushAction, library: Library, idempotency_key: ActionKey):
    return await library.store.enqueue(FlushInput(permanent=True), idempotency_key)


@router.get("/sync-runs", response_model=list[DocumentJob])
async def list_jobs(library: Library):
    return await library.store.jobs()


@router.get("/sync-runs/{run_id}", response_model=DocumentJob)
async def get_job(run_id: UUID, library: Library):
    return await library.store.job(run_id)


@router.post("/sync-runs/{run_id}/retry", status_code=202, response_model=DocumentJob, dependencies=[Depends(local_origin)])
async def retry_job(run_id: UUID, library: Library, idempotency_key: ActionKey):
    return await library.store.retry(run_id, idempotency_key)


@router.get("/sync-runs/{run_id}/events", response_class=StreamingResponse)
async def job_events(run_id: UUID, library: Library, last_event_id: Cursor = 0):
    await library.store.job(run_id)

    async def frames():
        cursor = last_event_id
        try:
            while True:
                job = await library.store.job(run_id)
                for event in await library.store.events(run_id, cursor):
                    cursor = event.sequence
                    yield event_frame("span", event)
                if job.status not in {"queued", "running"}:
                    return
                yield ": waiting for document events\n\n"
                await asyncio.sleep(0.5)
        except psycopg.Error:
            yield event_frame("problem", Problem(code="document_store", message="The document store is unavailable."))

    return event_stream(frames())


@router.delete("/{document_id}", status_code=202, response_model=DocumentJob, dependencies=[Depends(local_origin)])
async def delete_document(document_id: UUID, library: Library, idempotency_key: ActionKey):
    await library.store.document(document_id)
    return await library.store.enqueue(DeleteInput(document_id=document_id), idempotency_key)


@router.post(
    "/{document_id}/reindex", status_code=202, response_model=DocumentJob,
    dependencies=[Depends(local_origin), Depends(require_retrieval)],
)
async def reindex_document(document_id: UUID, library: Library, idempotency_key: ActionKey):
    document = await library.store.document(document_id)
    if document.active_version_id is None:
        raise DocumentError("document_not_active", "Only a source with an active parsed version can be reindexed.", 409)
    return await library.store.enqueue(ReindexInput(document_id=document_id), idempotency_key)


@router.get("/{document_id}/versions", response_model=DocumentHistory)
async def history(document_id: UUID, library: Library):
    return await library.store.history(document_id)


@router.get("/{document_id}/versions/{version_id}/artifact", response_class=Response)
async def artifact(document_id: UUID, version_id: UUID, library: Library, kind: Literal["raw", "text"] = "text"):
    version = await library.store.version(document_id, version_id)
    if kind == "text":
        if version.text_sha256 is None:
            raise DocumentError("text_unavailable", "This version has no extracted text.", 404)
        data = await asyncio.to_thread(library.files.get, version.text_sha256)
        return PlainTextResponse(data, headers=ARTIFACT_HEADERS)
    document = await library.store.document(document_id)
    data = await asyncio.to_thread(library.files.get, version.sha256)
    return Response(data, media_type="application/octet-stream", headers=ARTIFACT_HEADERS | {
        "Content-Disposition": f"attachment; filename*=UTF-8''{quote(document.name, safe='')}",
    })