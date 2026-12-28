from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

from packages.core.chat import OutputTokens, Usage
from packages.governance.contracts import PolicyStamp
from packages.observability.contracts import Problem, SpanStatus, Stage
from packages.prompts.contracts import ModelTag, PromptName
from packages.retrieval.contracts import Citation, ModelIdentity, RetrievalEvidence, SearchOptions


Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1200)]
Phrase = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=120)]
Slug = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9-]{0,47}$")]
Outcome = Literal["answer", "cited", "abstained"]
Arm = Literal["baseline", "candidate"]
EvaluationStatus = Literal["queued", "running", "succeeded", "failed"]
WorkflowStage = Literal["queue", "freeze", "baseline", "candidate", "score", "complete"]
AUTO_DATASETS: dict[PromptName, str] = {"chat": "bedrock-chat", "document-selection": "bedrock-rag"}


class EvaluationError(Exception):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code = code
        self.status = status


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: Slug
    question: Text
    expected: Outcome
    required_phrases: list[Phrase] = Field(default_factory=list, max_length=12)
    forbidden_phrases: list[Phrase] = Field(default_factory=list, max_length=12)
    reference_answer: Text | None = None
    expected_source_ids: list[UUID] = Field(default_factory=list, max_length=8)
    require_generated: bool = False
    tags: list[Slug] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def check_expectation(self):
        if self.expected != "cited" and (self.expected_source_ids or self.require_generated):
            raise ValueError("Source and generation expectations require an expected cited answer.")
        if len(set(self.expected_source_ids)) != len(self.expected_source_ids):
            raise ValueError("Expected source IDs must be unique.")
        return self


class RetrievalScores(BaseModel):
    recall_at_k: float
    reciprocal_rank: float
    ndcg_at_k: float
    citation_coverage: float


class CaseScores(BaseModel):
    passed: bool
    checks: dict[str, bool]
    reference_overlap: float | None = None
    retrieval: RetrievalScores | None = None


class DatasetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: Slug
    description: Text
    route: PromptName
    document_id: UUID | None = None
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def check_cases(self):
        if len({case.key for case in self.cases}) != len(self.cases):
            raise ValueError("Case keys must be unique within the dataset.")
        if self.route == "chat" and self.document_id is not None:
            raise ValueError("Ordinary chat datasets cannot select a document.")
        for position, case in enumerate(self.cases, 1):
            if (self.route == "chat") != (case.expected == "answer"):
                if self.route == "chat":
                    raise ValueError(f'Case {position} expects "{case.expected}". Select Document selection, or change expected to "answer" for Chat.')
                raise ValueError(f'Case {position} expects "answer". Use "cited" or "abstained" for Document selection, or choose Chat.')
            if self.document_id is not None and set(case.expected_source_ids) - {self.document_id}:
                raise ValueError(f"Case {position}: expected source IDs must match the selected document.")
        return self


class Dataset(BaseModel):
    schema_version: Literal[1] = 1
    dataset_version_id: UUID
    name: Slug
    version: int
    description: Text
    route: PromptName
    document_id: UUID | None = None
    fixture_sha256: str | None = None
    cases: list[Case]
    created_at: datetime


class DefaultDatasetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version_id: UUID


class DefaultDataset(DefaultDatasetInput):
    route: PromptName
    name: Slug
    version: int


class DocumentScope(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document_id: UUID | None = None


class SystemPrompts(BaseModel):
    model_config = ConfigDict(extra="forbid")

    baseline_version_id: UUID | None = None
    candidate_version_id: UUID | None = None


class Settings(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    model: ModelTag | None = None
    temperature: float | None = Field(default=None, ge=0, allow_inf_nan=False)
    max_tokens: OutputTokens | None = None
    repetitions: int = Field(default=1, ge=1, le=3)
    rerank: bool = False
    document_scope: DocumentScope | None = None
    system_prompts: SystemPrompts | None = None


class CreateRun(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_version_id: UUID
    baseline_version_id: UUID
    candidate_version_id: UUID
    settings: Settings = Field(default_factory=Settings)

    @model_validator(mode="after")
    def distinct_versions(self):
        system = self.settings.system_prompts
        if self.baseline_version_id == self.candidate_version_id and (system is None or system.baseline_version_id == system.candidate_version_id):
            raise ValueError("Choose different baseline and candidate versions for at least one prompt role.")
        return self


class FrozenConfig(BaseModel):
    schema_version: Literal[1] = 1
    model: ModelIdentity
    device: Literal["auto", "cpu", "cuda"]
    temperature: float
    max_tokens: int
    repetitions: int
    scorer_version: str
    policy: PolicyStamp | None = None
    grounding_version: str | None = None
    retrieval_version: str | None = None
    retrieval: SearchOptions | None = None
    embedding: ModelIdentity | None = None
    embedding_device: Literal["cpu", "auto"] | None = None
    reranker: ModelIdentity | None = None
    indexes: dict[UUID, UUID] = Field(default_factory=dict)
    seed: Literal[42] = 42


class EvaluationRun(BaseModel):
    schema_version: Literal[1] = 1
    run_id: UUID
    route: PromptName
    trigger: Literal["candidate", "manual", "retry"]
    event_id: UUID | None = None
    retry_of: UUID | None = None
    status: EvaluationStatus
    request: CreateRun
    baseline_version: int
    candidate_version: int
    dataset_name: str
    dataset_version: int
    total_pairs: int
    completed_pairs: int
    baseline_passes: int
    candidate_passes: int
    regressions: int
    improvements: int
    errors: int
    snapshot: FrozenConfig | None = None
    problem: Problem | None = None
    created_at: datetime
    started_at: datetime | None = None
    ended_at: datetime | None = None


class StageResult(BaseModel):
    stage: Stage
    status: SpanStatus
    duration_ms: float | None = None


class ArmResult(BaseModel):
    schema_version: Literal[1] = 1
    chat_run_id: UUID | None = None
    output: str | None = None
    rendered_template: str | None = None
    rendered_system_template: str | None = None
    outcome: Outcome | None = None
    answer_kind: Literal["generated", "source_excerpt"] | None = None
    citations: list[Citation] = Field(default_factory=list)
    evidence: list[Citation] = Field(default_factory=list)
    retrieval: RetrievalEvidence | None = None
    stages: list[StageResult] = Field(default_factory=list)
    usage: Usage | None = None
    scores: CaseScores | None = None
    problem: Problem | None = None
    elapsed_ms: float = Field(ge=0)
    output_redacted: bool = False


class CasePair(BaseModel):
    case_key: Slug
    repetition: int
    baseline: ArmResult
    candidate: ArmResult
    change: Literal["regression", "improvement", "unchanged", "error"]
    output_diff: list[str] = Field(default_factory=list)


class WorkflowEvent(BaseModel):
    schema_version: Literal[1] = 1
    sequence: int
    stage: WorkflowStage
    status: SpanStatus
    case_key: Slug | None = None
    repetition: int | None = None
    reason: str | None = None
    timestamp: datetime


class EvaluationDetail(BaseModel):
    schema_version: Literal[1] = 1
    run: EvaluationRun
    dataset: Dataset
    pairs: list[CasePair]
    events: list[WorkflowEvent]