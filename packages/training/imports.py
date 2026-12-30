import csv
import hashlib
import json
import sqlite3
from collections.abc import Iterator, Sequence
from contextlib import closing, nullcontext
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path, PurePosixPath
from typing import BinaryIO
from zipfile import BadZipFile, ZipFile
from zlib import error as CompressionError

from packages.training.datasets import (MAX_DATASET_BYTES, MAX_IMAGE_BYTES, Dataset, DatasetError, DatasetImport, DatasetSplit, DatasetSummary,
                                        Example, decode_image, image_entries)


MAX_FIELD_CHARS = 64 * 1024
MAX_JSON_LINE_BYTES = 2 * 1024**2
MAX_JSON_SAMPLE_BYTES = 512 * 1024
SPLITS = {"train": "train", "training": "train", "validation": "validation", "valid": "validation",
          "val": "validation", "dev": "validation", "test": "test", "pretrain": "pretrain", "base": "pretrain"}
METADATA = {"name", "version", "license", "provenance"}
INPUT_FIELDS = ("prompt", "instruction", "input", "text", "question", "query")
TARGET_FIELDS = ("target", "label", "answer", "output", "response", "completion")


@dataclass(frozen=True)
class FileRows:
    database: Path
    split: str
    count: int

    def __len__(self) -> int:
        return self.count

    def __iter__(self) -> Iterator[Example]:
        with closing(sqlite3.connect(self.database)) as connection:
            for prompt, image, target in connection.execute(
                "SELECT prompt, image, target FROM examples WHERE split = ? ORDER BY id", (self.split,),
            ):
                yield Example.model_construct(prompt=prompt, image=image, target=target)


@dataclass
class FileDataset:
    summary: DatasetSummary
    database: Path
    archive: ZipFile | None

    def __post_init__(self) -> None:
        self.pretrain = FileRows(self.database, "pretrain", self.summary.base_examples)
        self.train = FileRows(self.database, "train", self.summary.train_examples)
        self.validation = FileRows(self.database, "validation", self.summary.validation_examples)
        self.test = FileRows(self.database, "test", self.summary.test_examples)

    @property
    def kind(self):
        return self.summary.kind

    @property
    def modality(self):
        return self.summary.modality

    @property
    def examples(self) -> Iterator[Example]:
        yield from self.pretrain
        yield from self.train
        yield from self.validation
        yield from self.test

    def image(self, row: Example):
        assert self.archive is not None and row.image is not None
        return decode_image(self.archive.read(row.image))

    def close(self) -> None:
        if self.archive is not None:
            self.archive.close()


TrainingData = Dataset | FileDataset


def pointer(path: str) -> tuple[str, ...]:
    if not path:
        return ()
    if not path.startswith("/"):
        raise DatasetError("Use JSON Pointers such as /data/train for array paths.")
    return tuple(part.replace("~1", "/").replace("~0", "~") for part in path[1:].split("/"))


def field_keys(path: str) -> tuple[str, ...]:
    return pointer(path) if path.startswith("/") else (path,)


def default_field(row, names: tuple[str, ...]) -> str | None:
    return next((name for name in names if row.get(name) not in (None, "")), None) if isinstance(row, dict) else None


def field_value(row, path: str | None, defaults: tuple[str, ...] = (), *, canonical_indices: bool = False):
    if path is None:
        path = default_field(row, defaults)
        if path is None:
            return None
    for name in field_keys(path):
        if isinstance(row, dict):
            row = row.get(name)
        elif isinstance(row, (list, tuple)) and name.isascii() and name.isdecimal() and len(name) < 10 and int(name) < len(row):
            if canonical_indices and str(int(name)) != name:
                raise DatasetError("Use array indices without leading zeros in JSON field paths.")
            row = row[int(name)]
        else:
            return None
    return row


def text_value(value) -> str:
    if value is None:
        return ""
    text = str(value) if isinstance(value, (str, Decimal)) else json.dumps(value, ensure_ascii=False, default=str)
    if len(text) > MAX_FIELD_CHARS or "\x00" in text:
        raise DatasetError("Mapped inputs and targets must be at most 64 Ki characters and contain no NUL bytes.")
    return text.strip()


def selection(single: str | None, multiple: list[str] | None = None) -> Sequence[str]:
    return multiple if multiple is not None else (single,) if single is not None else ()


def paths_overlap(first: tuple[str, ...], second: tuple[str, ...]) -> bool:
    common = min(len(first), len(second))
    return first[:common] == second[:common]


def check_field_overlap(inputs: Sequence[str], context: Sequence[str], target: str | None) -> None:
    seen: list[tuple[str, ...]] = []
    for field in (*inputs, *context, *selection(target)):
        keys = field_keys(field)
        if any(paths_overlap(keys, previous) for previous in seen):
            raise DatasetError("Input, context, and target fields must be distinct. Do not select a field and one of its parent paths.")
        seen.append(keys)


def validate_dataset_mapping(options: DatasetImport) -> None:
    if options.input_fields is not None or options.context_fields is not None:
        if options.text_mode not in (None, "paired") or options.format == "image-zip":
            raise DatasetError("Select Input and target mode to map multiple fields.")
        if ((options.input_fields is not None and options.input_field is not None) or
                (options.context_fields is not None and options.context_field is not None)):
            raise DatasetError("Use either one field or an ordered list for each input or context group, not both.")
    if options.text_mode in (None, "paired") and options.format != "image-zip":
        check_field_overlap(selection(options.input_field, options.input_fields),
                            selection(options.context_field, options.context_fields), options.target_field)


def map_text_row(row, options: DatasetImport) -> tuple[str, str]:
    if options.text_mode == "messages":
        messages = (row if options.input_field is None and isinstance(row, list)
                    else field_value(row, options.input_field, ("messages",)))
        if not isinstance(messages, list) or len(messages) < 2:
            raise DatasetError("Map a messages array with at least one user turn and a final assistant reply.")
        turns = []
        for message in messages:
            if not isinstance(message, dict) or message.get("role") not in ("system", "user", "assistant"):
                raise DatasetError("Use system, user, or assistant as each message role.")
            content = message.get("content")
            if not isinstance(content, str) or not text_value(content):
                raise DatasetError("Each message needs nonblank text content. Images and tool calls are not supported.")
            turns.append((message["role"], content.strip()))
        if turns[-1][0] != "assistant" or not any(role == "user" for role, _ in turns[:-1]):
            raise DatasetError("Each conversation needs a user turn before its final assistant reply.")
        return text_value("\n".join(f"{role.title()}: {content}" for role, content in turns[:-1])), turns[-1][1]

    if options.text_mode == "continuation":
        source = row if options.input_field is None else field_value(row, options.input_field)
        text = text_value(source)
        if len(text) < 2 or source in ({}, []):
            raise DatasetError("Continuation records need nonblank text or a populated JSON value to split into a prefix and suffix.")
        middle = len(text) // 2
        boundary = text.find(" ", middle, min(len(text) - 1, middle + len(text) // 4))
        boundary = middle if boundary == -1 else boundary
        return text[:boundary].rstrip(), text[boundary:].lstrip()

    selected_inputs = selection(options.input_field, options.input_fields)
    inputs = selected_inputs or selection(default_field(row, INPUT_FIELDS))
    context = selection(options.context_field, options.context_fields)
    target_field = options.target_field if options.target_field is not None else default_field(row, TARGET_FIELDS)
    strict = options.check_roles
    if strict and (not selected_inputs or options.target_field is None):
        check_field_overlap(inputs, context, target_field)
    target = text_value(field_value(row, target_field, canonical_indices=strict))
    if not inputs or not target:
        raise DatasetError("No usable input or target. Map both fields, or choose another dataset mode for text.")

    named = options.input_fields is not None or options.context_fields is not None
    parts = []
    for fields, required in ((inputs, True), (context, False)):
        for field in fields:
            value = text_value(field_value(row, field, canonical_indices=strict))
            if not value and required:
                raise DatasetError(f"Input field {field!r} is blank or missing.")
            if value:
                parts.append(f"{field.removeprefix('/')}: {value}" if named else value)
    return text_value("\n".join(parts)), target


def consume_json(events, event, value, builder=None):
    depth = 0
    while True:
        if builder is not None:
            builder.event(event, value)
        depth += int(event in {"start_map", "start_array"}) - int(event in {"end_map", "end_array"})
        if depth <= 0:
            return
        event, value = next(events)


def json_rows(stream: BinaryIO, options: DatasetImport, metadata: dict, include_test: bool = False,
              partial: bool = False) -> Iterator[tuple[str, object]]:
    try:
        from ijson import IncompleteJSONError, JSONError, basic_parse
        from ijson.common import ObjectBuilder
    except ImportError:
        raise DatasetError("Run make install-training to install the streaming JSON reader.") from None

    explicit = {split: path for split, path in (("train", options.train_rows), ("validation", options.validation_rows),
                                                ("pretrain", options.pretrain_rows), ("test", options.test_rows)) if path is not None}
    paths = {pointer(path): split for split, path in explicit.items()}
    if len(paths) != len(explicit):
        raise DatasetError("Choose different JSON records for each split.")
    if "train" not in explicit:
        paths.update({(): "train", ("train",): "train", ("data",): "train", ("records",): "train", ("examples",): "train"})
    if "validation" not in explicit:
        paths[("validation",)] = "validation"
    if include_test and "test" not in explicit:
        paths[("test",)] = "test"
    if "pretrain" not in explicit:
        paths[("pretrain",)] = "pretrain"
    for split, path in explicit.items():
        paths[pointer(path)] = split
    required = {pointer(path) for path in explicit.values()}
    visited: set[tuple[str, ...]] = set()
    events = iter(basic_parse(stream))
    branches = {path[:depth] for path in paths for depth in range(len(path))}

    def walk(path, event, value):
        if path in paths and (event == "start_array" or (event == "start_map" and path in required)):
            if paths[path] == "train" and any(paths[prior] == "train" for prior in visited):
                raise DatasetError("More than one set of training records was found. Map the one to use.")
            keyed = event == "start_map"
            end = "end_map" if keyed else "end_array"
            visited.add(path)
            for event, value in events:
                if event == end:
                    return
                if keyed:
                    event, value = next(events)
                builder = ObjectBuilder()
                consume_json(events, event, value, builder)
                yield paths[path], builder.value
        elif path in branches and event == "start_map":
            for event, key in events:
                if event == "end_map":
                    return
                child_event, value = next(events)
                if not path and key in METADATA and child_event in {"string", "number"}:
                    metadata[key] = value
                yield from walk((*path, key), child_event, value)
        elif path in branches and event == "start_array":
            for index, (event, value) in enumerate(events):
                if event == "end_array":
                    return
                yield from walk((*path, str(index)), event, value)
        else:
            consume_json(events, event, value)

    try:
        yield from walk((), *next(events))
        if next(events, None) is not None:
            raise DatasetError("Use a single JSON value, or select JSON Lines for one record per line.")
    except IncompleteJSONError:
        if partial:
            return
        raise DatasetError("The JSON dataset could not be read. Use valid UTF-8 JSON or select JSON Lines.") from None
    except (JSONError, StopIteration, OverflowError, RecursionError):
        raise DatasetError("The JSON dataset could not be read. Use valid UTF-8 JSON or select JSON Lines.") from None
    if not visited or not required.issubset(visited):
        raise DatasetError("No records were found at a requested JSON path. Map the array or keyed records, for example /data/records.")


def json_lines(stream: BinaryIO, partial: bool = False) -> Iterator[tuple[str, object]]:
    while line := stream.readline(MAX_JSON_LINE_BYTES + 1):
        if len(line) > MAX_JSON_LINE_BYTES:
            raise DatasetError("Each JSON Lines record must fit on one line of at most 2 MiB.")
        if partial and not line.endswith(b"\n"):
            return
        if line.strip():
            try:
                yield "train", json.loads(line)
            except (ValueError, RecursionError):
                raise DatasetError("Use one valid JSON record per line in a JSON Lines file.") from None


def text_rows(source: Path, format_name: str, options: DatasetImport, metadata: dict, include_test: bool) -> Iterator[tuple[str, object]]:
    if format_name == "parquet":
        try:
            from pyarrow import ArrowException
            from pyarrow.parquet import ParquetFile
        except ImportError:
            raise DatasetError("Run make install-training to install the Parquet reader.") from None
        try:
            parquet = ParquetFile(source)
            try:
                for batch in parquet.iter_batches(batch_size=256):
                    for row in batch.to_pylist():
                        yield "train", row
            finally:
                parquet.close()
        except ArrowException:
            raise DatasetError("The Parquet dataset could not be read.") from None
    elif format_name in {"csv", "tsv"}:
        try:
            with source.open(encoding="utf-8-sig", newline="") as stream:
                for row in csv.DictReader(stream, delimiter="\t" if format_name == "tsv" else ",", strict=True):
                    yield "train", row
        except (csv.Error, UnicodeError):
            raise DatasetError("Use a UTF-8 CSV or TSV file with a header row and valid quoting.") from None
    else:
        with source.open("rb") as stream:
            if format_name == "json":
                yield from json_rows(stream, options, metadata, include_test)
            elif format_name == "jsonl":
                yield from json_lines(stream)


def image_rows(archive: ZipFile, files: dict, options: DatasetImport, metadata: dict):
    if "dataset.json" in files:
        with archive.open(files["dataset.json"]) as manifest:
            yield from json_rows(manifest, options, metadata)
    else:
        for name, entry in files.items():
            path = PurePosixPath(name)
            if entry.is_dir() or path.suffix.lower() not in {".jpg", ".jpeg", ".png"}:
                continue
            if len(path.parts) == 2:
                yield "train", {"image": name, "target": path.parts[0]}
            elif len(path.parts) == 3 and path.parts[0] in SPLITS:
                yield SPLITS[path.parts[0]], {"image": name, "target": path.parts[1]}
            else:
                raise DatasetError("Place image files in class folders, optionally under train and validation directories, or add a dataset.json manifest.")


def resolve_split(row, split: str, options: DatasetImport) -> str:
    if split != "train" or (options.train_rows is not None and options.split_field is None):
        return split
    value = field_value(row, options.split_field, ("split",))
    selected = SPLITS.get(value.strip().lower()) if isinstance(value, str) else None
    if selected is None and options.split_field is not None:
        raise DatasetError("Use train, validation, test, or pretrain as split names, or omit the split field for automatic separation.")
    return selected or split


def validate_splits(connection, classification: bool, text_classifier: bool, auto_split: bool) -> dict[str, int]:
    counts = dict(connection.execute("SELECT split, count(*) FROM examples GROUP BY split"))
    if auto_split and not counts.get("validation") and counts.get("train", 0) >= 4:
        preserve = "AND id NOT IN (SELECT min(id) FROM examples WHERE split = 'train' GROUP BY target)" if classification else ""
        connection.execute(
            "UPDATE examples SET split = 'validation' WHERE id IN (SELECT id FROM examples WHERE split = 'train' "
            + preserve + " ORDER BY ((id * 1103515245) & 2147483647) LIMIT ?)",
            (max(2, counts["train"] // 5),),
        )
        counts = dict(connection.execute("SELECT split, count(*) FROM examples GROUP BY split"))
    if counts.get("train", 0) < 2 or counts.get("validation", 0) < 2:
        raise DatasetError("Provide at least two training and two distinct validation examples; add explicit splits if automatic separation cannot preserve the labels.")
    if text_classifier and counts.get("pretrain"):
        raise DatasetError("The text classifier uses its training prompts for base pretraining. Omit the base split.")
    if classification:
        labels = connection.execute("SELECT DISTINCT target FROM examples WHERE split = 'train' LIMIT 33").fetchall()
        if not 2 <= len(labels) <= 32 or connection.execute(
            "SELECT 1 FROM examples WHERE split <> 'train' AND target NOT IN "
            "(SELECT DISTINCT target FROM examples WHERE split = 'train') LIMIT 1",
        ).fetchone():
            raise DatasetError("Training needs 2 to 32 class labels. Base and validation labels must occur in the training split.")
    return counts


def validate_text_splits(connection, plan: DatasetSplit) -> dict[str, int]:
    if plan.mode == "percentages":
        total, = connection.execute("SELECT count(*) FROM examples WHERE split = 'train'").fetchone()
        validation = max(2, (total * plan.validation + 50) // 100)
        test = max(2, (total * plan.test + 50) // 100)
        if total - validation - test < 2:
            raise DatasetError("These percentages need more examples to keep at least two rows in each split.")
        for split, count in (("test", test), ("validation", validation)):
            connection.execute(
                "UPDATE examples SET split = ? WHERE id IN (SELECT id FROM examples WHERE split = 'train' ORDER BY identity LIMIT ?)",
                (split, count),
            )
    counts = dict(connection.execute("SELECT split, count(*) FROM examples GROUP BY split"))
    if any(counts.get(split, 0) < 2 for split in ("train", "validation", "test")):
        raise DatasetError("Provide at least two distinct examples in each of train, validation, and test, or split by percentage.")
    return counts


def open_dataset(source: Path, database: Path, expected: DatasetSummary, options: DatasetImport, plan: DatasetSplit | None = None) -> FileDataset:
    if expected.upload_bytes is None or not 1 <= expected.upload_bytes <= MAX_DATASET_BYTES or source.stat().st_size != expected.upload_bytes:
        raise DatasetError("The pinned dataset size is invalid or has changed.")
    checksum = hashlib.sha256()
    with source.open("rb") as stream:
        signature = stream.read(4)
        checksum.update(signature)
        for block in iter(lambda: stream.read(4 * 1024**2), b""):
            checksum.update(block)
    if (checksum.hexdigest() != expected.digest or options.digest != expected.mapping_digest
            or (plan.digest if plan is not None else None) != expected.split_digest):
        raise DatasetError("The dataset, field mapping, or split plan no longer matches the pinned input.")

    format_name = options.format
    if format_name == "auto":
        format_name = "image-zip" if signature.startswith(b"PK") else "parquet" if signature == b"PAR1" else "json"
    image = format_name == "image-zip"
    if image != (expected.modality == "image"):
        raise DatasetError("Choose a text dataset for a text base, or an image ZIP for an image base.")
    if options.check_roles:
        validate_dataset_mapping(options)
    metadata: dict = {}
    try:
        with (ZipFile(source) if image else nullcontext()) as archive, closing(sqlite3.connect(database)) as connection:
            connection.execute("PRAGMA journal_mode = OFF")
            connection.execute("PRAGMA temp_store = FILE")
            connection.execute("CREATE TABLE examples(id INTEGER PRIMARY KEY, split TEXT, prompt TEXT, image TEXT, target TEXT, identity BLOB UNIQUE)")
            files = image_entries(archive, 200_000, MAX_DATASET_BYTES) if archive is not None else {}
            rows = (image_rows(archive, files, options, metadata) if archive is not None else
                    text_rows(source, format_name, options, metadata, include_test=plan is not None))
            for record_number, (split, row) in enumerate(rows, start=1):
                split = resolve_split(row, split, options)
                if plan is None and split == "test":
                    split = "validation"
                elif plan is not None and plan.mode == "percentages" and split != "pretrain":
                    split = "train"
                try:
                    if image:
                        value = text_value(field_value(row, options.input_field, ("image",)))
                        target = text_value(field_value(row, options.target_field, TARGET_FIELDS))
                    else:
                        value, target = map_text_row(row, options)
                    if not value or not target:
                        raise DatasetError("No usable input or target. Map both fields, or choose another dataset mode for text.")
                except DatasetError as error:
                    raise DatasetError(f"Record {record_number}: {error}") from None
                if archive is not None:
                    entry = files.get(value)
                    if (entry is None or entry.is_dir() or entry.file_size > MAX_IMAGE_BYTES
                            or PurePosixPath(value).suffix.lower() not in {".png", ".jpg", ".jpeg"}):
                        raise DatasetError("Each image example needs a referenced PNG or JPEG file of at most 512 KiB.")
                    with decode_image(archive.read(entry)) as pixels:
                        identity = hashlib.sha256(f"{pixels.size}:".encode() + pixels.tobytes()).digest()
                else:
                    identity = hashlib.sha256(" ".join(value.casefold().split()).rstrip(".!?").encode()).digest()
                connection.execute("INSERT INTO examples (split, prompt, image, target, identity) VALUES (?, ?, ?, ?, ?)",
                                   (split, "" if image else value, value if image else None, target, identity))
            connection.execute("CREATE INDEX examples_by_split ON examples (split, id)")
            counts = (validate_text_splits(connection, plan) if plan is not None else
                      validate_splits(connection, image or expected.kind == "classifier", not image and expected.kind == "classifier",
                                      auto_split=options.validation_rows is None and options.split_field is None))
            connection.commit()
        summary = expected.model_copy(update={
            "name": str(metadata.get("name") or expected.name)[:80],
            "version": max(1, metadata["version"]) if isinstance(metadata.get("version"), int) else 1,
            "license": options.license or str(metadata.get("license") or expected.license)[:80],
            "provenance": str(metadata.get("provenance") or expected.provenance)[:240],
            "base_examples": counts.get("pretrain", 0), "train_examples": counts["train"], "validation_examples": counts["validation"],
            "test_examples": counts.get("test", 0),
        })
        return FileDataset(summary, database, ZipFile(source) if image else None)
    except sqlite3.IntegrityError:
        raise DatasetError("Examples must be distinct across all splits.") from None
    except sqlite3.Error:
        raise DatasetError("Could not index the dataset. Check free disk space in the training directory.") from None
    except (BadZipFile, CompressionError, EOFError, UnicodeError):
        raise DatasetError("The dataset file is invalid or unreadable in the selected format.") from None