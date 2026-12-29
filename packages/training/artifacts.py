import hashlib
from collections.abc import Mapping
from json import dumps, loads
from pathlib import Path
from shutil import rmtree
from zipfile import ZipFile

from packages.core.settings import ROOT
from packages.training.contracts import Artifact, ArtifactExport, TrainingError


def artifact_root(settings: Mapping[str, str]) -> Path:
    return ROOT / Path(settings.get("TRAINING_DATA_DIR") or "training/adapters").expanduser()


def tree_digest(directory: Path) -> str:
    if directory.is_symlink() or not directory.is_dir():
        raise TrainingError("artifact_unavailable", "The registered model directory is unavailable.")
    digests = hashlib.sha256()
    for path in sorted(directory.rglob("*")):
        if path.is_symlink() or not (path.is_dir() or path.is_file()):
            raise TrainingError("artifact_changed", "The registered model contains an unexpected file type.")
        if path.is_file():
            with path.open("rb") as handle:
                digest = hashlib.sha256()
                for block in iter(lambda: handle.read(4 * 1024**2), b""):
                    digest.update(block)
            digests.update(path.relative_to(directory).as_posix().encode() + b"\0" + digest.digest())
    return digests.hexdigest()


def verify_artifact(root: Path, artifact: Artifact) -> Path:
    directory = root / str(artifact.artifact_id)
    try:
        if tree_digest(directory) != artifact.digest:
            raise TrainingError("artifact_changed", "The registered files no longer match the saved artifact digest.", 409)
    except OSError:
        raise TrainingError("artifact_unavailable", "The registered model files could not be read.") from None
    return directory


def archive_weights(source: Path, weights: Path, target: Path, artifact: Artifact, variant: ArtifactExport) -> None:
    config = "adapter_config.json" if variant == "adapter" else "config.json"
    if not (weights / config).is_file() or not any(weights.glob("*.safetensors")):
        raise TrainingError("artifact_export_unavailable", "This version does not have the requested safetensors weights.", 409)
    metadata = {"schema_version": 1, "variant": variant, "artifact_id": str(artifact.artifact_id),
                "artifact_digest": artifact.digest, "base_digest": artifact.base_digest, "recipe": artifact.recipe.model_dump(mode="json")}
    try:
        with ZipFile(target, "w") as archive:
            archive.writestr("model-lab.json", dumps(metadata, indent=2))
            for path in sorted(weights.iterdir()):
                if path.name == config:
                    settings = loads(path.read_text(encoding="utf-8"))
                    for field in ("_name_or_path", "name_or_path", "base_model_name_or_path"):
                        settings.pop(field, None)
                    archive.writestr(path.name, dumps(settings, indent=2))
                elif path.is_file() and (path.suffix == ".safetensors" or path.name in {"model.safetensors.index.json", "generation_config.json"}):
                    archive.write(path, path.name)
            if (source / "tokenizer.json").is_file():
                archive.write(source / "tokenizer.json", "tokenizer.json")
            if (source / "tokenizer").is_dir():
                for path in sorted((source / "tokenizer").iterdir()):
                    if path.is_file() and path.suffix in {".json", ".txt", ".model", ".vocab", ".tiktoken", ".jinja"}:
                        archive.write(path, path.name)
    except (OSError, ValueError):
        raise TrainingError("artifact_export_failed", "The model archive could not be created. Check the local files and free disk space.") from None


def remove_artifact(directory: Path) -> None:
    try:
        if directory.exists() or directory.is_symlink():
            rmtree(directory)
    except OSError:
        raise TrainingError("artifact_delete_failed", "The local model files could not be removed. Check artifact storage and retry.") from None