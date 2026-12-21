from collections.abc import Sequence
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, model_validator

from packages.governance.policy import STOP, Action, Rule, Stage, Verdict, evaluate


class PolicyError(Exception):
    def __init__(self, code: str, message: str, status: int = 503):
        super().__init__(message)
        self.code = code
        self.status = status


Identifier = Annotated[str, Field(pattern=r"^[a-z][a-z0-9_-]{0,47}$")]
Sample = Annotated[str, Field(min_length=1, max_length=4000)]


class SavePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    note: str = Field(min_length=1, max_length=160)
    rules: list[Rule] = Field(max_length=24)

    @model_validator(mode="after")
    def unique_rules(self):
        if len({rule.key for rule in self.rules}) != len(self.rules):
            raise ValueError("Rule IDs must be unique.")
        return self


class PolicyVersion(SavePolicy):
    version_id: UUID
    version: int
    created_at: datetime


class PolicyStamp(BaseModel):
    version_id: UUID
    version: int
    revision: int | None
    engine: Literal["local-guardrails-v1"] = "local-guardrails-v1"


class PolicyDecision(Verdict):
    schema_version: Literal[1] = 1
    stage: Stage
    policy: PolicyStamp


@dataclass(frozen=True)
class BoundPolicy:
    version: PolicyVersion
    revision: int | None = None

    @property
    def stamp(self) -> PolicyStamp:
        return PolicyStamp(version_id=self.version.version_id, version=self.version.version, revision=self.revision)

    def check(self, stage: Stage, texts: Sequence[str]) -> tuple[PolicyDecision, tuple[str, ...] | None]:
        result = evaluate(self.version.rules, stage, texts)
        return PolicyDecision(stage=stage, policy=self.stamp, **result.verdict.model_dump()), result.texts


class PolicyTest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    version_id: UUID | None = None
    stage: Stage
    text: Sample


class Case(BaseModel):
    model_config = ConfigDict(extra="forbid")

    key: Identifier
    stage: Stage
    text: Sample
    expected: Action


class RegressionDataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: Identifier
    cases: list[Case] = Field(min_length=2, max_length=24)

    @model_validator(mode="after")
    def coverage(self):
        if len({case.key for case in self.cases}) != len(self.cases):
            raise ValueError("Regression case IDs must be unique.")
        if {case.expected in STOP for case in self.cases} != {False, True}:
            raise ValueError("Include both permitted and withheld regression examples.")
        return self


class CaseResult(BaseModel):
    key: Identifier
    expected: Action
    baseline: PolicyDecision
    candidate: PolicyDecision


class Metrics(BaseModel):
    cases: int
    exact_matches: int
    false_blocks: int
    missed_blocks: int
    precision: float | None
    recall: float | None

    @classmethod
    def summarize(cls, cases: list[CaseResult], arm: Literal["baseline", "candidate"]):
        actual = [getattr(case, arm).action for case in cases]
        expected = [case.expected for case in cases]
        hits = sum(left in STOP and right in STOP for left, right in zip(actual, expected))
        predicted_stops = sum(action in STOP for action in actual)
        expected_stops = sum(action in STOP for action in expected)
        return cls(cases=len(cases), exact_matches=sum(left == right for left, right in zip(actual, expected)),
                   false_blocks=predicted_stops - hits, missed_blocks=expected_stops - hits,
                   precision=hits / predicted_stops if predicted_stops else None, recall=hits / expected_stops if expected_stops else None)


class Comparison(BaseModel):
    schema_version: Literal[1] = 1
    comparison_id: UUID
    baseline: PolicyStamp
    candidate: PolicyStamp
    dataset: Identifier
    dataset_digest: str
    started_at: datetime
    duration_ms: float
    cases: list[CaseResult]
    baseline_metrics: Metrics
    candidate_metrics: Metrics
    ready_to_promote: bool


class PromotePolicy(BaseModel):
    model_config = ConfigDict(extra="forbid")

    comparison_id: UUID
    approved: Literal[True]


class Activation(BaseModel):
    revision: int
    version_id: UUID
    previous_version_id: UUID
    comparison_id: UUID
    activated_at: datetime


class Catalog(BaseModel):
    schema_version: Literal[1] = 1
    active: PolicyStamp
    versions: list[PolicyVersion]
    last_activation: Activation | None