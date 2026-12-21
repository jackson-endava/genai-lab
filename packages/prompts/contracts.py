from datetime import datetime
from difflib import unified_diff
from json import dumps
from string import Template
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictFloat, StrictInt, StrictStr, StringConstraints


PromptName = Literal["chat", "document-selection"]
PromptRole = Literal["system", "user"]
PromptState = Literal["draft", "candidate", "active", "retired"]
Decision = Literal["approve", "reject", "promote", "rollback"]
VariableType = Literal["text", "integer", "number", "boolean"]
VariableName = Annotated[str, StringConstraints(pattern=r"^[a-z][a-z0-9_]{0,31}$")]
ModelTag = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=250)]
Scalar = StrictStr | StrictInt | StrictFloat | StrictBool
Values = Annotated[dict[VariableName, Scalar], Field(max_length=16)]
ROLES: dict[PromptName, PromptRole] = {"chat": "system", "document-selection": "user"}
MAX_PROMPT_CHARS = 4000
MAX_VALUE_CHARS = 1000


class PromptError(Exception):
    def __init__(self, code: str, message: str, status: int = 422):
        super().__init__(message)
        self.code = code
        self.status = status


class Variable(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    type: VariableType
    default: Scalar | None = None


class PromptContent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    template: str = Field(max_length=MAX_PROMPT_CHARS)
    variables: dict[VariableName, Variable] = Field(default_factory=dict, max_length=16)
    owner: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=80)]
    change_note: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=500)]
    model_constraints: list[ModelTag] = Field(default_factory=list, max_length=16)


class PromptVersion(PromptContent):
    version_id: UUID
    version: int
    state: PromptState
    approved_revision: int | None
    has_served: bool
    created_at: datetime


class SavePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    content: PromptContent
    state: Literal["draft", "candidate"] = "candidate"
    request_evaluation: StrictBool = True


class SubmitPrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_evaluation: StrictBool = True


class DecidePrompt(BaseModel):
    model_config = ConfigDict(extra="forbid")

    expected_revision: int = Field(strict=True, gt=0)


class RollbackPrompt(DecidePrompt):
    version_id: UUID


class PromptInputs(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    values: Values = Field(default_factory=dict)


class PromptTrial(PromptInputs):
    version_id: UUID


class PromptUse(BaseModel):
    name: PromptName
    version_id: UUID
    version: int
    source: Literal["active", "selected", "trial"]
    role: PromptRole
    rendered_characters: int = Field(ge=0)


class EvaluationRequested(BaseModel):
    schema_version: Literal[1] = 1
    kind: Literal["prompt_comparison_requested"] = "prompt_comparison_requested"
    scope: Literal["local"] = "local"
    event_id: UUID
    name: PromptName
    baseline_version_id: UUID
    candidate_version_id: UUID
    requested_at: datetime


class PromptEvent(BaseModel):
    schema_version: Literal[1] = 1
    event_id: UUID
    name: PromptName
    action: Literal["save_draft", "save_candidate", "submit", "approve", "reject", "promote", "rollback"]
    version_id: UUID
    version: int
    state: PromptState
    before_active_version_id: UUID
    after_active_version_id: UUID
    active_revision: int
    timestamp: datetime
    evaluation: EvaluationRequested | None = None


class PromptSummary(BaseModel):
    name: PromptName
    role: PromptRole
    active_version_id: UUID
    active_revision: int


class PromptDetail(PromptSummary):
    schema_version: Literal[1] = 1
    versions: list[PromptVersion]
    events: list[PromptEvent]


class RenderPreview(BaseModel):
    text: str | None = None
    error: str | None = None


class PromptComparison(BaseModel):
    schema_version: Literal[1] = 1
    active_version: int
    selected_version: int
    active_revision: int
    diff: list[str]
    active: RenderPreview
    selected: RenderPreview


def scalar_text(name: str, expected: VariableType, value: Scalar) -> str:
    actual = type(value)
    permitted = {"text": (str,), "integer": (int,), "number": (int, float), "boolean": (bool,)}
    if actual not in permitted[expected]:
        raise PromptError("prompt_variable_type", f"Variable '{name}' must be {expected}.")
    if isinstance(value, str) and len(value) > MAX_VALUE_CHARS:
        raise PromptError("prompt_variable_length", f"Variable '{name}' exceeds {MAX_VALUE_CHARS} characters.")
    if isinstance(value, float) and not float("-inf") < value < float("inf"):
        raise PromptError("prompt_variable_type", f"Variable '{name}' must be a finite number.")
    return str(value).lower() if isinstance(value, bool) else str(value)


def validate_content(content: PromptContent) -> None:
    placeholders = set()
    for token in Template.pattern.finditer(content.template):
        if token.group("invalid") is not None:
            raise PromptError("prompt_syntax", "Use ${name} for a variable and $$ for a literal dollar sign.")
        if name := token.group("named") or token.group("braced"):
            placeholders.add(name)
    if placeholders != content.variables.keys():
        raise PromptError("prompt_variables", "The declared variables must match the template placeholders exactly.")
    for name, variable in content.variables.items():
        if variable.default is not None:
            scalar_text(name, variable.type, variable.default)


def render(content: PromptContent, values: Values, *, model: str | None = None) -> str:
    if model is not None and content.model_constraints and model not in content.model_constraints:
        raise PromptError("prompt_model", "This prompt version is not compatible with the selected model.", 409)
    if values.keys() - content.variables.keys():
        raise PromptError("prompt_variables", "The supplied values include an undeclared variable.")
    substitutions = {}
    for name, variable in content.variables.items():
        value = values.get(name, variable.default)
        if value is None:
            raise PromptError("prompt_variable_required", f"Provide a value for variable '{name}'.")
        substitutions[name] = scalar_text(name, variable.type, value)
    result = Template(content.template).substitute(substitutions)
    if len(result) > MAX_PROMPT_CHARS:
        raise PromptError("prompt_render_length", f"The rendered prompt exceeds {MAX_PROMPT_CHARS} characters.")
    return result


def compare(active: PromptVersion, selected: PromptVersion, revision: int, values: Values) -> PromptComparison:
    if values.keys() - (active.variables.keys() | selected.variables.keys()):
        raise PromptError("prompt_variables", "The supplied values include an undeclared variable.")

    def lines(version: PromptVersion) -> list[str]:
        metadata = version.model_dump(include={"variables", "model_constraints"})
        return [*version.template.split("\n"), "", *dumps(metadata, sort_keys=True, indent=2).splitlines()]

    def preview(version: PromptVersion) -> RenderPreview:
        try:
            return RenderPreview(text=render(version, {name: value for name, value in values.items() if name in version.variables}))
        except PromptError as error:
            return RenderPreview(error=str(error))

    diff = list(unified_diff(lines(active), lines(selected), fromfile=f"Active v{active.version}",
                             tofile=f"Selected v{selected.version}", lineterm=""))
    return PromptComparison(active_version=active.version, selected_version=selected.version, active_revision=revision,
                            diff=diff, active=preview(active), selected=preview(selected))