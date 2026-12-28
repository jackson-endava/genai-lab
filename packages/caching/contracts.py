from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StringConstraints

from packages.core.chat import OutputTokens
from packages.prompts.contracts import ModelTag
from packages.retrieval.contracts import Citation, ModelIdentity, SearchOptions


Namespace = Annotated[str, StringConstraints(
    pattern=r"^(?:chat:local|rag:(?:all|source:(?:upload|folder)|document:[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}))$",
)]
Digest = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Verdict = Literal["exact_hit", "semantic_hit", "miss", "bypassed"]
PromptVersions = tuple[UUID | None, UUID | None]


class CacheError(Exception):
    def __init__(self, code: str, message: str, status: int = 503):
        super().__init__(message)
        self.code = code
        self.status = status


class Lineage(BaseModel):
    schema_version: Literal[1] = 1
    scope: Literal["local"] = "local"
    instance_id: UUID
    access: Literal["local-active-documents-v1", "local-model-v1"] = "local-active-documents-v1"
    context: Literal["single-turn"] = "single-turn"
    policy: Literal["phase-07-public-grounded-v1", "phase-07-public-grounded-v2", "phase-07-local-grounded-v1", "phase-07-model-answer-v1"] = "phase-07-public-grounded-v2"
    route: Literal["document-selection", "chat"] = "document-selection"
    namespace: Namespace
    prompt_version_id: UUID | None
    system_prompt_version_id: UUID | None = None
    model: ModelIdentity
    model_device: Literal["auto", "cpu", "cuda"]
    temperature: float
    max_tokens: int
    retrieval: SearchOptions | None = None
    embedding: ModelIdentity | None = None
    embedding_device: Literal["auto", "cpu"] | None = None
    reranker: ModelIdentity | None = None
    indexes: dict[UUID, UUID] = Field(default_factory=dict)
    approved_index_ids: list[UUID] = Field(default_factory=list)
    revisions: dict[str, int]
    grounding_version: str | None = None
    retrieval_version: str | None = None
    equivalence_version: str


class CacheEvidence(BaseModel):
    citation: Citation
    quote_hash: Digest
    field: bool = False


class EntryInfo(BaseModel):
    entry_id: UUID
    exact_key: Digest
    namespace: Namespace
    origin_run_id: UUID
    lineage: Lineage
    created_at: datetime
    expires_at: datetime
    generation_ms: float = Field(ge=0)


class Entry(EntryInfo):
    answer: str = Field(min_length=1, max_length=4000)
    evidence: list[CacheEvidence] = Field(default_factory=list, max_length=4)
    frame: tuple[str, Digest] | None = None

    def info(self) -> EntryInfo:
        return EntryInfo.model_validate(self.model_dump(include=set(EntryInfo.model_fields)))


class CandidateCheck(BaseModel):
    entry_id: UUID
    similarity: float | None = None
    verdict: str
    mismatches: list[str] = Field(default_factory=list)
    remaining_seconds: int | None = None


class Decision(BaseModel):
    schema_version: Literal[1] = 1
    verdict: Verdict
    reason: str
    namespace: Namespace | None = None
    exact_key: Digest | None = None
    candidates: list[CandidateCheck] = Field(default_factory=list)
    entry: EntryInfo | None = None


class ProbeResult(Decision):
    answer: str | None = None
    citations: list[Citation] = Field(default_factory=list)


class Invalidation(BaseModel):
    schema_version: Literal[1] = 1
    sequence: int
    namespace: str
    revision: int
    reason: str
    occurred_at: datetime
    origin_run_id: UUID | None = None


class ConfirmRemoval(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: Literal[True]


class EntryRemoval(BaseModel):
    schema_version: Literal[1] = 1
    entry_id: UUID
    semantic_cleanup_complete: bool


class Invalidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    namespace: Namespace
    confirm: Literal[True]


class ProbeRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1200)
    model: ModelTag | None = None
    max_tokens: OutputTokens | None = None
    retrieval: SearchOptions | None = None


class LabeledProbe(ProbeRequest):
    expected_reuse: StrictBool


class AuditInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    cases: list[LabeledProbe] = Field(min_length=1, max_length=4)


class AuditCase(BaseModel):
    expected_reuse: bool
    reused: bool
    correct: bool
    decision: Decision


class CacheAudit(BaseModel):
    schema_version: Literal[1] = 1
    cases: list[AuditCase]
    hits: int
    false_hits: int
    false_hit_rate: float | None


class CachedTrace(BaseModel):
    run_id: UUID
    timestamp: datetime
    duration_ms: float | None
    decision: Decision


class CacheStats(BaseModel):
    schema_version: Literal[1] = 1
    enabled: bool
    ttl_seconds: int
    minimum_similarity: float
    capacity: int
    saved_generation_ms: float = Field(ge=0)
    exact_hits: int
    semantic_hits: int
    misses: int
    bypasses: int
    entries: list[EntryInfo]
    invalidations: list[Invalidation]
    recent: list[CachedTrace]
    error: str | None = None