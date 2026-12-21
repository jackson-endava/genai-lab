from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, Field, TypeAdapter

from packages.observability.contracts import Problem, RunIdentity, SpanIdentity
from packages.retrieval.contracts import ChunkMode


Source = Literal["upload", "folder"]
Operation = Literal["upload", "scan", "delete", "reindex", "rechunk", "flush"]
Trigger = Literal["manual", "watch", "retry"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
Stage = Literal["queue", "workflow", "scan", "detect", "parse", "chunk", "embed", "stage_index", "verify_index",
                "activate", "reconcile", "tombstone", "index_cleanup"]
Outcome = Literal["inserted", "updated", "unchanged", "deleted", "ignored", "failed"]
Digest = Annotated[str, Field(pattern=r"^[0-9a-f]{64}$")]


class UploadInput(BaseModel):
    operation: Literal["upload"] = "upload"
    name: str
    sha256: Digest
    size_bytes: int = Field(ge=0)


class ScanInput(BaseModel):
    operation: Literal["scan"] = "scan"


class DeleteInput(BaseModel):
    operation: Literal["delete"] = "delete"
    document_id: UUID


class ReindexInput(BaseModel):
    operation: Literal["reindex"] = "reindex"
    document_id: UUID


class RechunkInput(BaseModel):
    operation: Literal["rechunk"] = "rechunk"
    mode: ChunkMode


class FlushInput(BaseModel):
    operation: Literal["flush"] = "flush"
    permanent: bool = False
    resume_from: UUID | None = None


JobInput = Annotated[UploadInput | ScanInput | DeleteInput | ReindexInput | RechunkInput | FlushInput,
                     Field(discriminator="operation")]
JOB_INPUT = TypeAdapter(JobInput)


class PurgeCleanup(BaseModel):
    indexes: list[tuple[str, UUID]]
    artifacts: list[Digest]
    documents: int


class DocumentSnapshot(BaseModel):
    trigger: Trigger
    parsers: dict[str, str]
    max_file_bytes: int
    max_pdf_pages: int
    max_text_characters: int


class DocumentJob(RunIdentity):
    kind: Literal["document_sync"] = "document_sync"
    operation: Operation
    status: JobStatus
    config_snapshot: DocumentSnapshot
    processing_at: datetime | None
    retry_of: UUID | None


class StepMetadata(BaseModel):
    source: Source
    sha256: Digest | None = None
    previous_sha256: Digest | None = None
    size_bytes: int | None = Field(default=None, ge=0)
    parser_version: str | None = None
    page_count: int | None = Field(default=None, gt=0)
    text_characters: int | None = Field(default=None, gt=0)
    inbox_entries: int | None = Field(default=None, ge=0)
    index_ids: list[UUID] | None = None
    indexed_chunks: int | None = None
    embedding_model: str | None = None
    embedding_digest: str | None = None
    vector_dimension: int | None = None


class DocumentSpan(SpanIdentity):
    stage: Stage
    document_id: UUID | None = None
    before_version_id: UUID | None = None
    after_version_id: UUID | None = None
    attempted_version_id: UUID | None = None
    outcome: Outcome | None = None
    counts: dict[Outcome, int] | None = None
    metadata: StepMetadata | None = None


class DocumentEvent(DocumentSpan):
    sequence: int


class Document(BaseModel):
    schema_version: Literal[1] = 1
    document_id: UUID
    scope: Literal["local"]
    source: Source
    name: str
    state: Literal["ready", "failed", "deleted"]
    active_version_id: UUID | None
    deletion_reason: Literal["requested", "missing"] | None
    created_at: datetime
    updated_at: datetime


class Version(BaseModel):
    schema_version: Literal[1] = 1
    document_id: UUID
    version_id: UUID
    version: int
    sha256: Digest
    size_bytes: int
    parser_version: str
    state: Literal["parsed", "failed"]
    text_sha256: Digest | None = None
    text_characters: int | None = None
    page_count: int | None = None
    problem: Problem | None = None
    created_at: datetime


class DocumentHistory(BaseModel):
    document: Document
    versions: list[Version]