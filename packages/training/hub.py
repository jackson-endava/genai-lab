from collections.abc import Mapping
from dataclasses import dataclass
from json import loads
from pathlib import Path
from re import fullmatch
from shutil import disk_usage
from tempfile import TemporaryDirectory

from huggingface_hub import HfApi, get_hf_file_metadata, hf_hub_download, hf_hub_url, snapshot_download
from huggingface_hub.errors import GatedRepoError, HfHubHTTPError, RepositoryNotFoundError
from huggingface_hub.utils import HFValidationError
from requests import RequestException

from packages.training.contracts import HubCheckInput, HubCompatibility, JobInput, Recipe, TrainingError, hub_max_mib


ENDPOINT = "https://huggingface.co"
TOKENIZER_FILES = frozenset({"tokenizer.json", "tokenizer_config.json", "special_tokens_map.json", "added_tokens.json",
                             "vocab.txt", "vocab.json", "merges.txt", "tokenizer.model", "spiece.model", "sentencepiece.bpe.model"})


def check_config(path: Path) -> None:
    config = loads(path.read_text(encoding="utf-8"))
    if not isinstance(config, dict) or config.get("quantization_config") or config.get("auto_map"):
        raise TrainingError("hub_checkpoint_config", "Choose an unquantized checkpoint using a built-in Transformers architecture.", 422)


@dataclass(frozen=True)
class Checkpoint:
    model: str
    revision: str
    files: dict[str, int]

    def download_config(self, directory: Path) -> None:
        try:
            path = Path(hf_hub_download(self.model, "config.json", revision=self.revision, endpoint=ENDPOINT,
                                        token=False, local_dir=directory, etag_timeout=10))
            if path.is_symlink() or path.stat().st_size != self.files["config.json"]:
                raise TrainingError("hub_download_incomplete", "The model config does not match the pinned Hugging Face revision.")
            check_config(path)
        except (OSError, RequestException, ValueError) as error:
            raise TrainingError("hub_config_unavailable", "The pinned Hugging Face config could not be read. Check HTTPS access and retry.") from error

    def download(self, directory: Path) -> None:
        try:
            if disk_usage(directory.parent).free < sum(self.files.values()):
                raise TrainingError("hub_download_space", "There is not enough free disk space for the pinned checkpoint in the training directory.", 507)
            snapshot_download(self.model, revision=self.revision, endpoint=ENDPOINT, token=False, local_dir=directory,
                              allow_patterns=list(self.files), max_workers=2, etag_timeout=10)
            for name, size in self.files.items():
                path = directory / name
                if path.is_symlink() or not path.is_file() or path.stat().st_size != size:
                    raise TrainingError("hub_download_incomplete", "The downloaded files do not match the pinned Hugging Face revision.")
            check_config(directory / "config.json")
            index_name = "model.safetensors.index.json"
            if index_name in self.files:
                index = loads((directory / index_name).read_text(encoding="utf-8"))
                mapped = index.get("weight_map") if isinstance(index, dict) else None
                if not isinstance(mapped, dict) or not mapped or any(
                    not isinstance(name, str) or not name.endswith(".safetensors") or name not in self.files for name in mapped.values()
                ):
                    raise TrainingError("hub_checkpoint_index", "The checkpoint shard index references unknown files.", 422)
        except (OSError, RequestException, ValueError) as error:
            raise TrainingError("hub_download_failed", "The public Hugging Face checkpoint could not be downloaded. Check disk space and HTTPS access.") from error


def inspect_checkpoint(recipe: Recipe, settings: Mapping[str, str]) -> Checkpoint:
    maximum = hub_max_mib(settings)
    if not maximum:
        raise TrainingError("hub_downloads_disabled", "Allow public model downloads in local configuration and restart the API and training worker.", 422)
    if not recipe.huggingface_model:
        raise TrainingError("hub_model_required", "Enter a public Hugging Face model ID.", 422)
    limit = maximum * 1024**2
    api = HfApi(endpoint=ENDPOINT, token=False)
    try:
        model = api.model_info(recipe.huggingface_model, revision=recipe.huggingface_revision,
                               files_metadata=True, token=False, timeout=12)
    except HFValidationError:
        raise TrainingError("hub_model_id", "Enter a Hugging Face repository ID, for example organization/model-name.", 422) from None
    except (GatedRepoError, RepositoryNotFoundError):
        raise TrainingError("hub_model_not_found", "The model was not found or is not publicly downloadable without an account.", 422) from None
    except (HfHubHTTPError, RequestException, OSError):
        raise TrainingError("hub_unavailable", "Hugging Face metadata is unavailable. Check HTTPS access and retry.") from None
    if model.gated or model.private or not model.sha or not fullmatch(r"[0-9a-f]{40}", model.sha):
        raise TrainingError("hub_model_not_public", "Choose a public, ungated model with an immutable revision.", 422)
    files = {file.rfilename: file.size for file in model.siblings or []}
    if "model.safetensors" in files:
        weights = {"model.safetensors"}
    elif "model.safetensors.index.json" in files:
        weights = {name for name in files if fullmatch(r"model-\d{5}-of-\d{5}\.safetensors", name)}
        if not weights or len(weights) > 32:
            raise TrainingError("hub_checkpoint_format", "Choose a model with a standard safetensors checkpoint and at most 32 shards.", 422)
        weights.add("model.safetensors.index.json")
    else:
        raise TrainingError("hub_checkpoint_format", "Choose a model with standard safetensors weights. PyTorch pickle, GGUF, and adapter-only repositories are not accepted.", 422)
    if "config.json" not in files or not TOKENIZER_FILES.intersection(files):
        raise TrainingError("hub_checkpoint_format", "The model must include a Transformers config and a tokenizer.", 422)
    selected: dict[str, int] = {}
    try:
        for name in sorted(weights | {"config.json"} | TOKENIZER_FILES.intersection(files)):
            size = files[name]
            if size is None or size < 0:
                url = hf_hub_url(recipe.huggingface_model, name, revision=model.sha, endpoint=ENDPOINT)
                size = get_hf_file_metadata(url, token=False, timeout=10).size
            if size is None or size < 0:
                raise TrainingError("hub_checkpoint_size_unknown", "The Hub did not report the size of every checkpoint file. Choose a checkpoint with verifiable file sizes.", 422)
            selected[name] = size
    except (HfHubHTTPError, RequestException, OSError):
        raise TrainingError("hub_unavailable", "Checkpoint file metadata is unavailable. Check HTTPS access and retry.") from None
    if sum(selected.values()) > limit:
        display_limit = f"{maximum // 1024} GiB" if maximum % 1024 == 0 else f"{maximum} MiB"
        raise TrainingError("hub_checkpoint_size", f"The public checkpoint exceeds the {display_limit} download limit.", 422)
    if selected["config.json"] > 256 * 1024:
        raise TrainingError("hub_checkpoint_format", "The model configuration exceeds the supported size.", 422)
    if selected.get("model.safetensors.index.json", 0) > 16 * 1024**2:
        raise TrainingError("hub_checkpoint_format", "The checkpoint shard index exceeds the supported size.", 422)
    return Checkpoint(recipe.huggingface_model, model.sha, selected)


def check_compatibility(body: HubCheckInput, settings: Mapping[str, str]) -> HubCompatibility:
    recipe = Recipe.resolve(JobInput(**body.model_dump()))
    checkpoint = inspect_checkpoint(recipe, settings)
    with TemporaryDirectory(prefix="genai-hub-check-") as temporary:
        directory = Path(temporary)
        checkpoint.download_config(directory)
        from packages.training.engine import hub_config, hub_profile

        count, controls = hub_profile(recipe, hub_config(directory))
    token_limit = next(control for control in controls if control.name == "max_tokens").maximum
    if body.max_tokens is not None and body.max_tokens > token_limit:
        raise TrainingError("hub_token_limit", f"Choose a token limit of {token_limit} or less for this model.", 422)
    return HubCompatibility(**body.model_dump(), huggingface_revision=checkpoint.revision, parameter_count=count,
                            download_bytes=sum(checkpoint.files.values()), controls=controls)