from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Annotated, Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, computed_field

from packages.core.chat import Usage
from packages.core.settings import number
from packages.observability.contracts import Problem, RunIdentity, SpanIdentity, SpanStatus
from packages.training.datasets import MAX_DATASET_BYTES, DatasetImport, DatasetSplit, DatasetSummary, Kind, Modality


Device = Literal["cpu", "cuda"]
Stage = Literal["request", "validate", "base", "train", "compare", "register"]
JobStatus = Literal["queued", "running", "succeeded", "failed", "cancelled"]
ModelKey = Literal["bert-tiny", "bert-compact", "gpt2-tiny", "gpt2-compact", "vit-tiny", "vit-compact"]
HubModel = Annotated[str, StringConstraints(strip_whitespace=True, max_length=193,
    pattern=r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,95}(?:/[A-Za-z0-9][A-Za-z0-9_.-]{0,95})?$")]
HubRevision = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{40}$")]
Setting = Literal["seed", "epochs", "learning_rate", "base_epochs", "base_learning_rate", "batch_size", "max_tokens", "lora_rank"]


@dataclass(frozen=True)
class BaseModelProfile:
    label: str
    architecture: Literal["bert", "gpt2", "vit"]
    width: int = 48
    layers: int = 2
    image_size: int | None = None

    @property
    def modality(self) -> Modality:
        return "image" if self.image_size is not None else "text"

    @property
    def kinds(self) -> tuple[Kind, ...]:
        if self.architecture == "vit":
            return ("classifier", "adapter")
        return ("classifier",) if self.architecture == "bert" else ("adapter",)


BASE_MODELS: dict[ModelKey, BaseModelProfile] = {
    "bert-tiny": BaseModelProfile("Tiny local BERT", "bert"),
    "bert-compact": BaseModelProfile("Compact local BERT", "bert", width=64, layers=3),
    "gpt2-tiny": BaseModelProfile("Tiny local GPT-2", "gpt2"),
    "gpt2-compact": BaseModelProfile("Compact local GPT-2", "gpt2", width=64, layers=3),
    "vit-tiny": BaseModelProfile("Tiny local ViT", "vit", image_size=32),
    "vit-compact": BaseModelProfile("Compact local ViT", "vit", width=64, layers=3, image_size=48),
}
DEFAULT_MODELS: dict[Kind, ModelKey] = {"classifier": "bert-tiny", "adapter": "gpt2-tiny"}
TRAINED_MODEL_PREFIX = "trained:"
ArtifactExport = Literal["base", "adapter", "trained"]


class TrainingControl(BaseModel):
    name: Setting
    label: str
    default: int | float
    minimum: int | float
    maximum: int | float
    integer: bool = True


def tuning_controls(kind: Kind, profile: BaseModelProfile) -> list[TrainingControl]:
    image = profile.image_size is not None
    adapter = kind == "adapter"
    controls = [
        TrainingControl(name="seed", label="Seed", default=42, minimum=0, maximum=2**31 - 1),
        TrainingControl(name="epochs", label="Fine-tuning epochs", default=20 if image else 60 if adapter else 28, minimum=2, maximum=120),
        TrainingControl(name="learning_rate", label="Learning rate", default=0.006 if adapter else 0.003,
                        minimum=0.00001, maximum=0.02, integer=False),
        TrainingControl(name="base_epochs", label="Base training epochs", default=12 if image else 65 if adapter else 28, minimum=1, maximum=80),
        TrainingControl(name="base_learning_rate", label="Base learning rate", default=0.003, minimum=0.00001, maximum=0.02, integer=False),
        TrainingControl(name="batch_size", label="Batch size", default=8, minimum=1, maximum=8 if image else 16),
    ]
    if not image:
        controls.append(TrainingControl(name="max_tokens", label="Token limit", default=64, minimum=32, maximum=128))
    if adapter:
        controls.append(TrainingControl(name="lora_rank", label="LoRA rank", default=8, minimum=1, maximum=16))
    return controls


def hub_controls(kind: Kind, *, parameter_count: int = 0, context_window: int = 128) -> list[TrainingControl]:
    large = parameter_count >= 1_000_000_000
    maximum_tokens = min(context_window, 128)
    bounds = {"epochs": {"default": 2 if large else 3}, "learning_rate": {"default": 0.0001 if large else 0.0002},
              "batch_size": {"default": 2, "maximum": 2 if large else 16},
              "max_tokens": {"default": min(64, maximum_tokens), "maximum": maximum_tokens}}
    return [control.model_copy(update=bounds[control.name]) if control.name in bounds else control
            for control in tuning_controls(kind, BASE_MODELS[DEFAULT_MODELS[kind]])
            if control.name not in {"base_epochs", "base_learning_rate"}]


class JobInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)

    kind: Kind = "adapter"
    base_model_id: ModelKey | None = None
    huggingface_model: HubModel | None = None
    huggingface_revision: HubRevision | None = None
    seed: int | None = None
    epochs: int | None = None
    learning_rate: float | None = None
    base_epochs: int | None = None
    base_learning_rate: float | None = None
    batch_size: int | None = None
    max_tokens: int | None = None
    lora_rank: int | None = None
    split: DatasetSplit | None = None


class Recipe(BaseModel):
    kind: Kind
    revision: Literal["tiny-transformers-v1", "tiny-transformers-v2", "hf-transformers-v1"] = "tiny-transformers-v1"
    base_model: str
    base_model_id: ModelKey | None = None
    huggingface_model: HubModel | None = None
    huggingface_revision: HubRevision | None = None
    seed: int
    epochs: int
    learning_rate: float
    base_epochs: int
    base_learning_rate: float = 0.003
    batch_size: int = 8
    max_tokens: int = 64
    lora_rank: int | None = None

    @property
    def profile(self) -> BaseModelProfile:
        return BASE_MODELS[self.base_model_id or DEFAULT_MODELS[self.kind]]

    @property
    def text_generation(self) -> bool:
        return self.kind == "adapter" and self.profile.architecture == "gpt2"

    @property
    def completion_limit(self) -> int:
        return 10 if self.revision == "tiny-transformers-v1" else min(32, self.max_tokens // 2)

    @property
    def grounded_completion_limit(self) -> int:
        return 256 if self.huggingface_model else min(256, self.max_tokens // 2)

    @classmethod
    def resolve(cls, body: JobInput) -> "Recipe":
        if body.huggingface_model and body.base_model_id:
            raise TrainingError("training_base_conflict", "Choose either a bundled base or a Hugging Face model.", 422)
        if body.huggingface_revision and not body.huggingface_model:
            raise TrainingError("hub_model_required", "A Hugging Face revision requires a public model ID.", 422)
        model_id = body.base_model_id or DEFAULT_MODELS[body.kind]
        profile = BASE_MODELS[model_id]
        if body.kind != "adapter" or profile.architecture != "gpt2":
            raise TrainingError("incompatible_base_model", "Choose a causal text model that can generate replies in Chat.", 422)
        available = hub_controls(body.kind) if body.huggingface_model else tuning_controls(body.kind, profile)
        controls = {control.name: control for control in available}
        supplied = body.model_dump(exclude_none=True, exclude={"kind", "base_model_id", "huggingface_model", "huggingface_revision", "split"})
        if supplied.keys() - controls.keys():
            raise TrainingError("unsupported_training_input", "A setting does not apply to the selected base and recipe.", 422)
        values = {name: supplied.get(name, control.default) for name, control in controls.items()}
        for name, control in controls.items():
            if not control.minimum <= values[name] <= control.maximum:
                raise TrainingError("training_input_range", f"{control.label} must be between {control.minimum} and {control.maximum}.", 422)
        if body.huggingface_model:
            return cls(kind=body.kind, revision="hf-transformers-v1", base_model=body.huggingface_model,
                       huggingface_model=body.huggingface_model, huggingface_revision=body.huggingface_revision, base_epochs=0, **values)
        return cls(kind=body.kind, revision="tiny-transformers-v2", base_model_id=model_id, base_model=profile.label, **values)


class Snapshot(BaseModel):
    operation: Literal["train", "compare"]
    dataset: DatasetSummary
    recipe: Recipe
    dataset_import: DatasetImport | None = None
    dataset_split: DatasetSplit | None = None
    source_artifact_id: UUID | None = None
    retry_of: UUID | None = None
    device: Device | None = None
    libraries: dict[str, str] = Field(default_factory=dict)


class Job(RunIdentity):
    kind: Literal["training"] = "training"
    status: JobStatus = "queued"
    config_snapshot: Snapshot
    problem: Problem | None = None


class LossPoint(BaseModel):
    series: Literal["pretrain", "baseline", "candidate"]
    epoch: int
    epochs: int
    loss: float
    checkpoint: bool = False


class JobSpan(SpanIdentity):
    status: SpanStatus
    stage: Stage
    progress: LossPoint | None = None


class JobEvent(JobSpan):
    sequence: int


class Score(BaseModel):
    correct: int
    total: int
    loss: float


class CaseResult(BaseModel):
    prompt: str
    expected: str
    baseline: str
    candidate: str


class HeldOutScores(BaseModel):
    baseline: Score
    candidate: Score


class ComparisonSummary(HeldOutScores):
    schema_version: Literal[1] = 1
    metric: Literal["intent_accuracy", "classification_accuracy", "format_exact_match"]
    test: HeldOutScores | None = None


class Comparison(ComparisonSummary):
    cases: list[CaseResult]
    test_cases: list[CaseResult] = Field(default_factory=list)


class Artifact(BaseModel):
    schema_version: Literal[1] = 1
    artifact_id: UUID
    training_run_id: UUID
    kind: Kind
    version: int
    dataset: DatasetSummary
    recipe: Recipe
    digest: str
    base_digest: str
    trainable_parameters: int
    total_parameters: int
    display_name: str | None = None
    approved_at: datetime | None = None
    deleted_at: datetime | None = None
    imported_at: datetime | None = None

    @computed_field
    @property
    def chat_compatible(self) -> bool:
        return self.recipe.text_generation

    @property
    def chat_model_name(self) -> str:
        return f"{TRAINED_MODEL_PREFIX}{self.artifact_id}"

    @property
    def merged_model_name(self) -> str:
        return f"{self.chat_model_name}:merged"


class RenameArtifact(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    display_name: str = Field(min_length=1, max_length=80, pattern=r"^[^\x00-\x1f\x7f]+$")


class ConfirmArtifactAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirm: Literal[True]


class AdapterGeneration(BaseModel):
    recipe: Recipe
    merged: bool = False
    prompt: str = Field(max_length=16000)
    system: str | None = Field(default=None, max_length=32000)
    sources: dict[int, Annotated[str, StringConstraints(max_length=900)]] = Field(default_factory=dict, max_length=4)
    seed: int | None = None
    max_tokens: int = Field(ge=1, le=2048)
    temperature: float = Field(ge=0, le=2)
    threads: int = Field(ge=1, le=64)


class AdapterCompletion(BaseModel):
    text: str
    usage: Usage
    finish_reason: Literal["stop", "length"]


class ModelCard(BaseModel):
    schema_version: Literal[1] = 1
    artifact: Artifact
    trained_at: datetime
    device: Device | None = None
    libraries: dict[str, str] = Field(default_factory=dict)
    comparison: ComparisonSummary | None = None


class JobDetail(BaseModel):
    schema_version: Literal[1] = 1
    run: Job
    events: list[JobEvent]
    artifact: Artifact | None = None
    comparison: Comparison | None = None


class Backend(BaseModel):
    ready: bool
    device: Device | None = None
    libraries: dict[str, str] = Field(default_factory=dict)
    loaded_base_model: ModelKey | None = None
    worker_id: UUID | None = None
    problem: Problem | None = None


class TrainingModel(BaseModel):
    model_id: ModelKey
    name: str
    kind: Kind
    modality: Modality
    image_size: int | None
    controls: list[TrainingControl]


TRAINING_MODELS = [TrainingModel(model_id=model_id, name=profile.label, kind="adapter", modality="text",
                                 image_size=None, controls=tuning_controls("adapter", profile))
                   for model_id, profile in BASE_MODELS.items() if profile.architecture == "gpt2"]


class EnableTraining(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: Kind = "adapter"
    base_model_id: ModelKey = "gpt2-tiny"


class HubCheckInput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    kind: Kind = "adapter"
    huggingface_model: HubModel
    max_tokens: int | None = Field(default=None, ge=32, le=128)


class HubCompatibility(HubCheckInput):
    schema_version: Literal[1] = 1
    huggingface_revision: HubRevision
    parameter_count: int = Field(ge=1)
    download_bytes: int = Field(ge=1)
    controls: list[TrainingControl]


HUB_MAX_MIB = 5 * 1024


class TrainingStatus(Backend):
    schema_version: Literal[1] = 1
    datasets: list[DatasetSummary] = Field(default_factory=list)
    models: list[TrainingModel] = Field(default_factory=list)
    starting: bool = False
    managed: bool = False
    busy: bool = False
    huggingface_downloads: bool = False
    huggingface_max_mib: int = HUB_MAX_MIB
    dataset_max_bytes: int = MAX_DATASET_BYTES
    huggingface_controls: dict[Kind, list[TrainingControl]] = Field(default_factory=dict)


class OllamaTrainingBase(BaseModel):
    schema_version: Literal[1] = 1
    name: str
    family: str | None = None
    format: str | None = None
    quantization: str | None = None
    reason: str

    @classmethod
    def from_installed(cls, name: str, entry: dict) -> "OllamaTrainingBase":
        details = entry.get("details")
        details = details if isinstance(details, dict) else {}
        metadata = {field: details[key] for field, key in (("family", "family"), ("format", "format"),
                    ("quantization", "quantization_level")) if isinstance(details.get(key), str)}
        reason = ("Ollama GGUF weights are not supported by the local Transformers training recipes." if metadata.get("format") == "gguf"
                  else "Ollama does not provide a verified trainable checkpoint for this tag.")
        return cls(name=name, reason=reason, **metadata)


class TrainingError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 503):
        super().__init__(message)
        self.code = code
        self.status = status


def hub_max_mib(settings: Mapping[str, str]) -> int:
    if settings.get("TRAINING_HF_DOWNLOADS", "1") != "1":
        return 0
    try:
        return min(HUB_MAX_MIB, number(settings, "TRAINING_HF_MAX_MIB", HUB_MAX_MIB))
    except ValueError as error:
        raise TrainingError("hub_download_settings", str(error)) from None