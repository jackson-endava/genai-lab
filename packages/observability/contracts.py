from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field

from packages.caching.contracts import Decision, Invalidation
from packages.core.chat import Message, Usage
from packages.governance.contracts import PolicyDecision, PolicyStamp
from packages.inference.config import Provider
from packages.prompts.contracts import PromptUse
from packages.retrieval.contracts import GroundedResult, RetrievalEvidence, SearchOptions


RunStatus = Literal["running", "succeeded", "failed", "cancelled"]
WorkflowKind = Literal["chat", "document_sync", "evaluation", "training"]
WorkflowStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
ReplayFault = Literal["provider_unavailable"]
SpanStatus = Literal["running", "succeeded", "failed", "cancelled", "skipped"]
Stage = Literal["request", "input_policy", "provider", "cache", "retrieval", "prompt", "generation", "grounding", "output_policy"]


class Problem(BaseModel):
    code: str
    message: str


class ReplayError(Exception):
    def __init__(self, code: str, message: str, status: int = 409):
        super().__init__(message)
        self.code = code
        self.status = status


class ReplayInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: Literal[True]
    messages: list[Message] = Field(min_length=1, max_length=24)
    fault: ReplayFault | None = None


class Snapshot(BaseModel):
    provider: Provider
    model: str
    model_version: str | None = None
    temperature: float | None
    max_tokens: int | None
    device: Literal["auto", "cpu", "cuda"]
    retrieval: SearchOptions | None = None
    prompt_version: str | None = None
    prompt: PromptUse | None = None
    system_prompt: PromptUse | None = None
    grounding_version: str | None = None
    seed: int | None = None
    cache_requested: bool = False
    policy: PolicyStamp | None = None
    replay_of: UUID | None = None
    replay_fault: ReplayFault | None = None

    @property
    def replay_supported(self) -> bool:
        primary = self.prompt or (self.system_prompt if self.retrieval is not None else None)
        return (self.provider == "local" and self.replay_of is None and bool(self.model_version and self.policy)
            and self.max_tokens is not None and self.temperature is not None
            and primary is not None and primary.source != "trial"
                and (self.system_prompt is None or self.system_prompt.source != "trial"))


class RunIdentity(BaseModel):
    schema_version: Literal[1] = 1
    tenant_or_scope_id: Literal["local"] = "local"
    run_id: UUID
    trace_id: UUID
    request_id: UUID
    started_at: datetime
    ended_at: datetime | None = None


class Run(RunIdentity):
    kind: Literal["chat"] = "chat"
    status: RunStatus = "running"
    config_snapshot: Snapshot


class ChatRunSummary(BaseModel):
    schema_version: Literal[1] = 1
    run_id: UUID
    started_at: datetime
    status: RunStatus


class WorkflowRun(BaseModel):
    schema_version: Literal[1] = 1
    run_id: UUID
    trace_id: UUID | None
    kind: WorkflowKind
    status: WorkflowStatus
    recorded_at: datetime
    ended_at: datetime | None


TraceFields = dict[str, str | int | float | list[str]]


class WorkflowEvent(BaseModel):
    sequence: int
    stage: str
    status: SpanStatus
    timestamp: datetime
    span_id: UUID | None = None
    parent_span_id: UUID | None = None
    duration_ms: float | None = None
    problem_code: str | None = None
    fields: TraceFields = {}


class WorkflowDetail(BaseModel):
    schema_version: Literal[1] = 1
    run: WorkflowRun
    fields: TraceFields
    document_ids: list[UUID]
    events: list[WorkflowEvent]
    older_events: bool = False
    invalidations: list[Invalidation]
    retry_of: UUID | None = None
    replay_of: UUID | None = None
    replay_available: bool = False


class WorkerHeartbeat(BaseModel):
    ready: bool
    seen_at: datetime | None = None
    evaluations_configured: bool | None = None


class OperationsStatus(BaseModel):
    schema_version: Literal[1] = 1
    document_worker: WorkerHeartbeat
    workflow_worker_on_demand: bool = False
    training_ready: bool
    api_cpu_seconds: float
    api_peak_rss_bytes: int | None


class SpanIdentity(BaseModel):
    schema_version: Literal[1] = 1
    run_id: UUID
    trace_id: UUID
    request_id: UUID
    span_id: UUID
    parent_span_id: UUID | None = None
    status: SpanStatus
    timestamp: datetime
    duration_ms: float | None = None
    problem: Problem | None = None
    reason: str | None = None


class CitationTrace(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    document_id: UUID
    version_id: UUID
    index_id: UUID
    chunk_id: UUID
    passage_id: UUID
    start_offset: int
    end_offset: int


class GroundingTrace(BaseModel):
    status: Literal["cited", "abstained"]
    answer_kind: Literal["generated", "source_excerpt"] | None = None
    citations: list[CitationTrace]

    @classmethod
    def from_result(cls, result: GroundedResult | None):
        return cls(status=result.status, answer_kind=result.answer_kind,
                   citations=[CitationTrace.model_validate(item) for item in result.citations]) if result is not None else None


class Span(SpanIdentity):
    stage: Stage
    usage: Usage | None = None
    retrieval: RetrievalEvidence | None = None
    prompt: PromptUse | None = None
    cache: Decision | None = None
    policy: PolicyDecision | None = None
    grounding: GroundingTrace | None = None


class Event(Span):
    sequence: int