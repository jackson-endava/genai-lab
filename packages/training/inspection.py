from collections.abc import Iterator
from io import BytesIO
from itertools import islice

from ijson import IncompleteJSONError, JSONError, basic_parse

from packages.training.datasets import DatasetCheck, DatasetError, DatasetImport, PreviewRow
from packages.training.imports import (INPUT_FIELDS, SPLITS, TARGET_FIELDS, consume_json, field_keys, field_value, json_lines, json_rows,
                                       map_text_row, paths_overlap, selection, validate_dataset_mapping)


def json_pointer(path: tuple[str, ...]) -> str:
    return "".join("/" + key.replace("~", "~0").replace("/", "~1") for key in path)


def array_paths(sample: bytes, partial: bool) -> list[tuple[str, ...]]:
    events = iter(basic_parse(BytesIO(sample)))
    paths: list[tuple[str, ...]] = []

    def walk(path, event, value):
        if event == "start_map" and len(path) < 16:
            for event, key in events:
                if event == "end_map":
                    return
                yield from walk((*path, key), *next(events))
        else:
            if event == "start_array" and len(json_pointer(path)) <= 256:
                yield path
            consume_json(events, event, value)

    try:
        paths.extend(islice(walk((), *next(events)), 32))
        if len(paths) < 32 and next(events, None) is not None:
            raise DatasetError("Use a single JSON value, or select JSON Lines for one record per line.")
    except IncompleteJSONError:
        if not partial:
            raise DatasetError("The JSON sample is not valid UTF-8 JSON.") from None
    except (JSONError, StopIteration, OverflowError, UnicodeError):
        raise DatasetError("The JSON sample is not valid UTF-8 JSON.") from None
    return paths


def suggest_collection(options: DatasetImport, paths: list[tuple[str, ...]]) -> DatasetImport | None:
    if options.train_rows is not None or () in paths:
        return options
    candidates = [path for path in paths if SPLITS.get(path[-1].lower(), "train") == "train"]
    candidates = ([path for path in candidates if SPLITS.get(path[-1].lower()) == "train"] or
                  [path for path in candidates if path[-1].lower() in ("data", "records", "examples")] or candidates)
    if len(candidates) > 1:
        return None
    if not candidates:
        return options.model_copy(update={"train_rows": ""}) if not paths else options
    train_path, = candidates
    updates = {"train_rows": json_pointer(train_path)}
    for split in ("validation", "test"):
        field = f"{split}_rows"
        siblings = [path for path in paths if path[:-1] == train_path[:-1] and SPLITS.get(path[-1].lower()) == split]
        if getattr(options, field) is None and len(siblings) == 1:
            updates[field] = json_pointer(siblings[0])
    return options.model_copy(update=updates)


def record_fields(row, path: tuple[str, ...] = ()) -> Iterator[tuple[str, ...]]:
    if isinstance(row, dict) and len(path) < 8:
        for key, value in row.items():
            child = (*path, key)
            if len(json_pointer(child)) <= 256:
                yield child
                yield from record_fields(value, child)
    elif isinstance(row, list) and len(path) < 8:
        for index, value in enumerate(islice(row, 3)):
            child = (*path, str(index))
            if len(json_pointer(child)) <= 256:
                yield child
                yield from record_fields(value, child)


def suggest_fields(options: DatasetImport, fields: list[tuple[str, ...]], rows: list[object]) -> DatasetImport:
    if options.text_mode is not None:
        return options

    def match(names, excluded=()):
        used = [field_keys(path) for path in excluded]
        return next((json_pointer(path) for name in names for path in fields
                     if path[-1].casefold() == name and not any(paths_overlap(path, prior) for prior in used)), None)

    inputs = selection(options.input_field, options.input_fields)
    contexts = selection(options.context_field, options.context_fields)
    target = options.target_field if options.target_field is not None else match(
        (*TARGET_FIELDS, "category", "expected", "summary", "prediction_target"), (*inputs, *contexts),
    )
    if not inputs and not contexts and target is None:
        messages = match(("messages", "conversation", "conversations", "dialogue"))
        if messages is not None or isinstance(rows[0], list):
            chat = options.model_copy(update={"text_mode": "messages", "input_field": messages})
            try:
                map_text_row(rows[0], chat)
            except DatasetError:
                pass
            else:
                return chat
        if all(isinstance(row, str) for row in rows):
            return options.model_copy(update={"text_mode": "continuation"})

    source = options.input_field
    if not inputs:
        source = match((*INPUT_FIELDS, "document", "content", "source"), (*contexts, *selection(target)))
    context = options.context_field
    if not contexts and source is not None and source.endswith("/instruction"):
        sibling = source.removesuffix("/instruction") + "/input"
        if any(json_pointer(path) == sibling for path in fields) and not any(
            paths_overlap(field_keys(sibling), field_keys(field)) for field in selection(target)
        ):
            context = sibling
    plain_text = (not inputs and not contexts and source is not None and target is None and len(fields) == 1
                  and all(isinstance(field_value(row, source), str) for row in rows))
    return options.model_copy(update={"text_mode": "continuation" if plain_text else "paired",
                                      "input_field": source, "target_field": target, "context_field": context})


def inspect_dataset(sample: bytes, options: DatasetImport, partial: bool) -> DatasetCheck:
    paths = array_paths(sample, partial) if options.format != "jsonl" else []
    result = DatasetCheck(mapping=options, record_paths=[json_pointer(path) for path in paths])
    if options.format != "jsonl":
        selected = suggest_collection(options, paths)
        if selected is None:
            result.problem = "Multiple JSON record collections found. Choose the training records path."
            return result
        options = selected
    with BytesIO(sample) as stream:
        records = json_lines(stream, partial) if options.format == "jsonl" else json_rows(stream, options, {}, True, partial)
        rows = [row for _, row in islice(records, 12)]
        records.close()
    result.mapping = options
    result.sampled_rows = len(rows)
    if not rows:
        result.problem = "No complete records in this sample. Verify the records path or map the full file manually."
        return result
    fields = sorted(islice(record_fields(rows[0]), 64), key=len)
    result.fields = [json_pointer(path) for path in fields]
    result.mapping = suggest_fields(options, fields, rows)
    try:
        validate_dataset_mapping(result.mapping)
    except DatasetError as error:
        result.problem = str(error)
        return result
    for position, row in enumerate(rows, start=1):
        try:
            source, target = map_text_row(row, result.mapping)
            if not source or not target:
                raise DatasetError("No usable input or target. Map the fields, or choose chat messages or text continuation.")
            if len(result.examples) < 3:
                result.examples.append(PreviewRow(input=source[:240], target=target[:240]))
        except (DatasetError, RecursionError, UnicodeError) as error:
            message = str(error) if isinstance(error, DatasetError) else "The selected value is too deeply nested or not valid text."
            result.problem = f"Sample record {position}: {message}"
            break
    return result