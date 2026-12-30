import hashlib
import stat
from dataclasses import dataclass
from io import BytesIO
from json import loads
from pathlib import Path, PurePosixPath
from re import fullmatch
from typing import Annotated, Literal
from zipfile import ZIP_DEFLATED, ZIP_STORED, BadZipFile, ZipFile, ZipInfo
from zlib import error as CompressionError

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from packages.core.settings import ROOT


Kind = Literal["classifier", "adapter"]
Modality = Literal["text", "image"]
DatasetFormat = Literal["auto", "json", "jsonl", "csv", "tsv", "parquet", "image-zip"]
TextMode = Literal["paired", "messages", "continuation"]
DatasetField = Annotated[str, Field(min_length=1, max_length=256)]
FIXTURES = {"classifier": "aws-topics-v1.json", "adapter": "aws-format-v1.json"}
TEXT_EXAMPLE = "pii-detection-v1.json"
MAX_LEGACY_BYTES = 10 * 1024 * 1024
MAX_DATASET_BYTES = 10 * 1024**3
MAX_IMAGE_BYTES = 512 * 1024


class DatasetError(ValueError):
    pass


class DatasetSplit(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    schema_version: Literal[1] = 1
    mode: Literal["percentages", "provided"] = "percentages"
    train: int = Field(default=80, ge=1, le=98)
    validation: int = Field(default=10, ge=1, le=98)
    test: int = Field(default=10, ge=1, le=98)

    @model_validator(mode="after")
    def check_percentages(self):
        if self.mode == "percentages" and self.train + self.validation + self.test != 100:
            raise ValueError("Training, validation, and test percentages must add up to 100.")
        return self

    @property
    def digest(self) -> str:
        return hashlib.sha256(self.model_dump_json().encode()).hexdigest()


class DatasetImport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1, 2] = 1
    format: DatasetFormat = "auto"
    train_rows: str | None = Field(default=None, max_length=256)
    validation_rows: str | None = Field(default=None, max_length=256)
    pretrain_rows: str | None = Field(default=None, max_length=256)
    input_field: str | None = Field(default=None, max_length=256)
    target_field: str | None = Field(default=None, max_length=256)
    split_field: str | None = Field(default=None, max_length=256)
    license: str | None = Field(default=None, max_length=80)
    test_rows: str | None = Field(default=None, max_length=256)
    text_mode: TextMode | None = None
    context_field: str | None = Field(default=None, max_length=256)
    input_fields: list[DatasetField] | None = Field(default=None, min_length=1, max_length=8)
    context_fields: list[DatasetField] | None = Field(default=None, min_length=1, max_length=8)

    def for_file(self, filename: str) -> "DatasetImport":
        formats = {".json": "json", ".jsonl": "jsonl", ".ndjson": "jsonl", ".csv": "csv",
                   ".tsv": "tsv", ".parquet": "parquet", ".zip": "image-zip"}
        selected = formats.get(PurePosixPath(filename).suffix.lower())
        return self.model_copy(update={"format": selected}) if self.format == "auto" and selected else self

    @property
    def digest(self) -> str:
        legacy_defaults = {name for name in ("test_rows", "text_mode", "context_field", "input_fields", "context_fields")
                           if getattr(self, name) is None}
        return hashlib.sha256(self.model_dump_json(exclude=legacy_defaults).encode()).hexdigest()

    @property
    def check_roles(self) -> bool:
        return self.schema_version == 2 or self.input_fields is not None or self.context_fields is not None


class PreviewRow(BaseModel):
    input: str
    target: str


class DatasetCheck(BaseModel):
    schema_version: Literal[1] = 1
    mapping: DatasetImport
    record_paths: list[str] = Field(default_factory=list)
    fields: list[str] = Field(default_factory=list)
    sampled_rows: int = 0
    examples: list[PreviewRow] = Field(default_factory=list)
    problem: str | None = None


def dataset_directory(root: Path) -> Path:
    directory = root / ".datasets"
    if directory.is_symlink():
        raise DatasetError("The training dataset directory must not be a symbolic link.")
    return directory


def dataset_file(root: Path, digest: str) -> Path:
    if not fullmatch(r"[a-f0-9]{64}", digest):
        raise DatasetError("The pinned dataset digest is invalid.")
    path = dataset_directory(root) / digest
    if path.is_symlink():
        raise DatasetError("The pinned dataset file must not be a symbolic link.")
    return path


@dataclass(frozen=True)
class DatasetUpload:
    source: Path
    destination: Path
    digest: str
    size: int
    mapping: DatasetImport


class Example(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    prompt: str = Field(default="", max_length=240)
    image: str | None = Field(default=None, min_length=1, max_length=180)
    target: str = Field(min_length=1, max_length=80)


class Dataset(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: Literal[1] = 1
    name: str = Field(pattern=r"^[a-z][a-z0-9-]{2,47}$")
    version: int = Field(ge=1)
    kind: Kind
    modality: Modality = "text"
    license: str = Field(min_length=1, max_length=80)
    provenance: str = Field(min_length=1, max_length=240)
    pretrain: list[Example] = Field(default_factory=list, max_length=256)
    train: list[Example] = Field(min_length=2, max_length=256)
    validation: list[Example] = Field(min_length=2, max_length=128)
    _images: dict[str, bytes] = PrivateAttr(default_factory=dict)

    @property
    def examples(self) -> list[Example]:
        return self.pretrain + self.train + self.validation

    def image(self, row: Example) -> Image.Image:
        return decode_image(self._images[row.image or ""])

    @model_validator(mode="after")
    def validate_split(self):
        if self.modality == "text":
            if any(not row.prompt or row.image is not None for row in self.examples):
                raise DatasetError("Text examples need a nonblank prompt and target, with no image path.")
            names = [" ".join(row.prompt.casefold().split()).rstrip(".!?") for row in self.examples]
        else:
            if any(row.image is None or row.prompt for row in self.examples):
                raise DatasetError("Image examples need an image path and class target, with no text prompt.")
            names = [row.image for row in self.examples]
        if len(names) != len(set(names)):
            raise DatasetError("Examples must be distinct across base training, training and validation.")
        if self.kind == "classifier" or self.modality == "image":
            labels = {row.target for row in self.train}
            if not 2 <= len(labels) <= 32 or any(row.target not in labels for row in self.pretrain + self.validation):
                raise DatasetError("Training needs 2 to 32 class labels. Base and validation labels must occur in the training split.")
            if self.modality == "text" and self.pretrain:
                raise DatasetError("The text classifier uses its training prompts for base pretraining. Omit the base split.")
        return self


class DatasetSummary(BaseModel):
    name: str
    version: int
    kind: Kind
    modality: Modality = "text"
    license: str
    provenance: str
    digest: str
    base_examples: int
    train_examples: int
    validation_examples: int
    test_examples: int = 0
    upload_bytes: int | None = None
    mapping_digest: str | None = None
    split_digest: str | None = None


def decode_image(raw: bytes) -> Image.Image:
    try:
        with Image.open(BytesIO(raw), formats=["PNG", "JPEG"]) as image:
            if not (1 <= image.width <= 1024 and 1 <= image.height <= 1024) or getattr(image, "n_frames", 1) != 1:
                raise DatasetError("Use single-frame PNG or JPEG images at most 1024 by 1024 pixels.")
            return image.convert("RGB")
    except DatasetError:
        raise
    except (OSError, SyntaxError, ValueError, Image.DecompressionBombError):
        raise DatasetError("An image could not be decoded as PNG or JPEG.") from None


def read_manifest(raw: bytes) -> Dataset:
    try:
        return Dataset.model_validate_json(raw)
    except ValidationError as error:
        reason = error.errors(include_input=False, include_url=False)[0].get("ctx", {}).get("error")
        if isinstance(reason, DatasetError):
            raise reason from None
        raise DatasetError("Check the dataset JSON fields, example counts, and manifest version.") from None


def image_entries(archive: ZipFile, max_files: int, max_bytes: int) -> dict[str, ZipInfo]:
    entries = archive.infolist()
    if len(entries) > max_files or sum(entry.file_size for entry in entries) > max_bytes:
        raise DatasetError("The image archive exceeds the file count or expanded size limit.")
    files = {}
    for entry in entries:
        name = entry.filename.rstrip("/")
        path = PurePosixPath(name)
        if (not name or path.is_absolute() or str(path) != name or ".." in path.parts or "\\" in name or ":" in name
                or stat.S_ISLNK(entry.external_attr >> 16) or entry.flag_bits & 1
                or entry.compress_type not in {ZIP_STORED, ZIP_DEFLATED} or name in files):
            raise DatasetError("Use an unencrypted ZIP with unique relative paths and no links.")
        files[name] = entry
    return files


def read_image_archive(raw: bytes) -> Dataset:
    try:
        with ZipFile(BytesIO(raw)) as archive:
            files = image_entries(archive, 1024, 20 * 1024**2)
            manifest = files.get("dataset.json")
            if manifest is None or manifest.is_dir() or manifest.file_size > MAX_IMAGE_BYTES:
                raise DatasetError("Place a dataset.json manifest at the root of the image ZIP.")
            dataset = read_manifest(archive.read(manifest))
            if dataset.modality != "image":
                raise DatasetError("An image ZIP manifest must declare the image modality.")
            images = {row.image for row in dataset.examples}
            if {name for name, entry in files.items() if not entry.is_dir()} != images | {"dataset.json"}:
                raise DatasetError("Include exactly the PNG or JPEG files referenced in the manifest.")
            pixels = set()
            for row in dataset.examples:
                name = row.image or ""
                entry = files[name]
                if entry.file_size > MAX_IMAGE_BYTES or PurePosixPath(name).suffix.lower() not in {".png", ".jpg", ".jpeg"}:
                    raise DatasetError("Each referenced PNG or JPEG must be at most 512 KiB.")
                image_bytes = archive.read(entry)
                with decode_image(image_bytes) as image:
                    identity = hashlib.sha256(f"{image.size}:".encode() + image.tobytes()).digest()
                if identity in pixels:
                    raise DatasetError("Do not repeat the same image across dataset examples.")
                pixels.add(identity)
                dataset._images[name] = image_bytes
            return dataset
    except (BadZipFile, CompressionError, EOFError, OSError, RuntimeError, UnicodeError):
        raise DatasetError("Could not read the image dataset ZIP.") from None


def parse_dataset(raw: bytes, kind: Kind, modality: Modality | None = None) -> tuple[Dataset, DatasetSummary]:
    if not raw or len(raw) > MAX_LEGACY_BYTES:
        raise DatasetError("The bundled or legacy dataset has an invalid size.")
    archive = raw.startswith(b"PK\x03\x04")
    dataset = read_image_archive(raw) if archive else read_manifest(raw)
    if (dataset.modality == "image") != archive or (modality is not None and dataset.modality != modality):
        raise DatasetError("Use text JSON for a text base, or an image ZIP for an image base.")
    if dataset.kind != kind:
        raise DatasetError("The dataset kind does not match the selected training recipe.")
    return dataset, DatasetSummary(name=dataset.name, version=dataset.version, kind=kind, license=dataset.license,
                                   modality=dataset.modality, provenance=dataset.provenance, digest=hashlib.sha256(raw).hexdigest(),
                                   base_examples=len(dataset.pretrain), train_examples=len(dataset.train),
                                   validation_examples=len(dataset.validation))


def read_dataset(kind: Kind, root: Path = ROOT / "training/datasets") -> tuple[Dataset, DatasetSummary, bytes]:
    raw = (root / FIXTURES[kind]).read_bytes()
    dataset, summary = parse_dataset(raw, kind)
    return dataset, summary, raw


def read_text_example(plan: DatasetSplit, root: Path = ROOT / "training/datasets") -> tuple[DatasetSummary, DatasetImport, bytes]:
    raw = (root / TEXT_EXAMPLE).read_bytes()
    manifest = loads(raw)
    if not isinstance(manifest, dict):
        raise DatasetError("The bundled text example is invalid.")
    options = DatasetImport(format="json")
    summary = DatasetSummary(name=manifest.get("name"), version=manifest.get("version"), kind="adapter",
                             license=manifest.get("license"), provenance=manifest.get("provenance"),
                             digest=hashlib.sha256(raw).hexdigest(), upload_bytes=len(raw), mapping_digest=options.digest,
                             split_digest=plan.digest, base_examples=0, train_examples=0, validation_examples=0)
    return summary, options, raw


def image_example(kind: Kind) -> bytes:
    archive = BytesIO()
    splits: dict[str, list[Example]] = {"train": [], "validation": []}
    with ZipFile(archive, "w") as bundle:
        for split, shade in (("train", 224), ("train", 192), ("validation", 208)):
            for label, color in (("red", (shade, 24, 24)), ("blue", (24, 24, shade))):
                name = f"{split}/{label}-{shade}.png"
                image = BytesIO()
                Image.new("RGB", (16, 16), color).save(image, "PNG")
                bundle.writestr(ZipInfo(name), image.getvalue())
                splits[split].append(Example(image=name, target=label))
        dataset = Dataset(name="example-colors", version=1, kind=kind, modality="image", license="CC0-1.0",
                          provenance="Synthetic solid colors generated for this lab.", **splits)
        bundle.writestr(ZipInfo("dataset.json"), dataset.model_dump_json(exclude_defaults=True))
    return archive.getvalue()