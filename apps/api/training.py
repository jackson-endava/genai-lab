import asyncio
from hashlib import sha256
from pathlib import Path
from shutil import disk_usage
from tempfile import TemporaryDirectory
from typing import Annotated
from uuid import UUID

import psycopg
from anyio import open_file
from fastapi import APIRouter, Depends, Header, Query, Request, Response
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import ValidationError
from starlette.background import BackgroundTask
from starlette.requests import ClientDisconnect

from apps.api.http import event_frame, event_stream, local_origin, problem
from packages.observability.contracts import Problem
from packages.training.contracts import (TRAINING_MODELS, Artifact, ArtifactExport, ConfirmArtifactAction, EnableTraining, HubCheckInput, HubCompatibility,
                                         Job, JobDetail, JobInput, ModelCard, OllamaTrainingBase, RenameArtifact, TrainingError, TrainingStatus, hub_controls, hub_max_mib)
from packages.training.datasets import (FIXTURES, MAX_DATASET_BYTES, TEXT_EXAMPLE, DatasetCheck, DatasetError, DatasetImport, DatasetSplit, DatasetUpload,
                                        Kind, Modality, dataset_directory, dataset_file, image_example, read_dataset, read_text_example)
from packages.training.imports import MAX_JSON_SAMPLE_BYTES, validate_dataset_mapping
from packages.training.inspection import inspect_dataset
from packages.training.runtime import TrainingRuntime
from packages.training.store import TrainingStore


def require_training(request: Request, response: Response) -> TrainingStore:
    response.headers["Cache-Control"] = "no-store"
    services = request.app.state.lab
    if services.training is None:
        raise problem(503, "trace_store", services.store_error)
    return services.training


def require_runtime(request: Request, response: Response) -> TrainingRuntime:
    response.headers["Cache-Control"] = "no-store"
    services = request.app.state.lab
    if services.training_runtime is None:
        raise problem(503, "trace_store", services.store_error)
    return services.training_runtime


Store = Annotated[TrainingStore, Depends(require_training)]
Runtime = Annotated[TrainingRuntime, Depends(require_runtime)]
ActionKey = Annotated[UUID, Header(alias="Idempotency-Key")]
MappingQuery = Annotated[str | None, Query(max_length=8192)]
router = APIRouter(prefix="/api", tags=["training"], dependencies=[Depends(local_origin)])


def dataset_mapping(mapping: str | None, filename: str) -> DatasetImport:
    try:
        options = DatasetImport.model_validate_json(mapping) if mapping is not None else DatasetImport()
    except ValidationError:
        raise TrainingError("invalid_dataset_mapping", "Use valid dataset import settings.", 422) from None
    options = options.for_file(filename).model_copy(update={"schema_version": 2})
    try:
        validate_dataset_mapping(options)
    except DatasetError as error:
        raise TrainingError("invalid_dataset_mapping", str(error), 422) from None
    return options


@router.get("/training/status", response_model=TrainingStatus)
async def status(runtime: Runtime):
    backend, starting, managed = runtime.state(await runtime.store.backend())
    try:
        example, _, _ = read_text_example(DatasetSplit())
    except (OSError, ValueError):
        return TrainingStatus(ready=False, problem=Problem(code="invalid_training_dataset", message="A bundled training dataset or split is invalid."))
    try:
        max_mib = hub_max_mib(runtime.settings)
    except TrainingError:
        max_mib = 0
    return TrainingStatus(**backend.model_dump(), datasets=[example], models=TRAINING_MODELS, starting=starting, managed=managed,
                          busy=await runtime.store.pending(),
                          huggingface_downloads=bool(max_mib), huggingface_max_mib=max_mib,
                          huggingface_controls={kind: hub_controls(kind) for kind in ("classifier", "adapter")})


@router.post("/training/hub/check", response_model=HubCompatibility)
async def check_hub(body: HubCheckInput, runtime: Runtime):
    return await runtime.check_hub(body)


@router.get("/training/datasets/example", response_class=Response)
def text_example(download: bool = False):
    _, _, raw = read_text_example(DatasetSplit())
    headers = {"X-Content-Type-Options": "nosniff"}
    if download:
        headers["Content-Disposition"] = f'attachment; filename="{TEXT_EXAMPLE}"'
    return Response(raw, media_type="application/json", headers=headers)


@router.post("/training/datasets/check", response_model=DatasetCheck, openapi_extra={"requestBody": {
    "required": True, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
}})
async def check_dataset(request: Request, response: Response, filename: Annotated[str, Query(max_length=255)] = "",
                        mapping: MappingQuery = None, partial: bool = False):
    options = dataset_mapping(mapping, filename)
    if options.format not in {"auto", "json", "jsonl"}:
        raise TrainingError("dataset_check_format", "Choose a JSON or JSON Lines file to preview.", 422)
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
        raise TrainingError("training_upload_type", "Send the dataset sample as binary bytes.", 415)
    sample = bytearray()
    try:
        async for part in request.stream():
            if len(sample) + len(part) > MAX_JSON_SAMPLE_BYTES:
                raise TrainingError("dataset_sample_size", "The JSON preview is limited to the first 512 KiB.", 413)
            sample.extend(part)
        if not sample:
            raise DatasetError("Choose a nonempty JSON dataset.")
        response.headers["Cache-Control"] = "no-store"
        return await asyncio.to_thread(inspect_dataset, bytes(sample), options, partial)
    except ClientDisconnect:
        raise TrainingError("training_upload_interrupted", "The dataset sample was interrupted. Try again.", 400) from None
    except DatasetError as error:
        raise TrainingError("invalid_training_dataset", str(error), 422) from None


@router.get("/training/datasets/{kind}/example", response_class=Response)
def example_dataset(kind: Kind, modality: Modality = "text", download: bool = False):
    if modality == "image":
        filename, media_type, data = f"{kind}-colors.zip", "application/zip", image_example(kind)
    else:
        filename, media_type, data = FIXTURES[kind], "application/json", read_dataset(kind)[2]
    headers = {"X-Content-Type-Options": "nosniff"}
    if download or modality == "image":
        headers["Content-Disposition"] = f'attachment; filename="{filename}"'
    return Response(data, media_type=media_type, headers=headers)


@router.get("/training/ollama-models", response_model=list[OllamaTrainingBase])
async def ollama_training_bases(request: Request, response: Response):
    response.headers["Cache-Control"] = "no-store"
    async with request.app.state.lab.ollama("chat") as runtime:
        installed = await runtime.installed()
    return [OllamaTrainingBase.from_installed(name, entry) for name, entry in sorted(installed.items())]


@router.post("/training/enable", status_code=202, response_model=TrainingStatus)
async def enable(body: EnableTraining, runtime: Runtime):
    await runtime.enable(body)
    return await status(runtime)


@router.post("/training/stop", response_model=TrainingStatus)
async def stop(runtime: Runtime):
    await runtime.stop()
    return await status(runtime)


@router.get("/training/jobs", response_model=list[Job])
async def jobs(store: Store):
    return await store.jobs()


@router.post("/training/jobs", response_model=Job, status_code=202)
async def enqueue(body: JobInput, runtime: Runtime, idempotency_key: ActionKey):
    return await runtime.queue(idempotency_key, body=body)


@router.post("/training/jobs/upload", response_model=Job, status_code=202, openapi_extra={"requestBody": {
    "required": True, "content": {"application/octet-stream": {"schema": {"type": "string", "format": "binary"}}},
}})
async def upload(request: Request, runtime: Runtime, idempotency_key: ActionKey, settings: Annotated[str, Query(max_length=1024)],
                 filename: Annotated[str, Query(max_length=255)] = "", mapping: MappingQuery = None):
    try:
        recipe = JobInput.model_validate_json(settings)
    except ValidationError:
        raise TrainingError("invalid_training_request", "Use valid training settings for the selected base model.", 422) from None
    options = dataset_mapping(mapping, filename)
    if options.format == "image-zip":
        raise TrainingError("invalid_training_dataset", "Model Lab trains text only. Choose JSON, JSON Lines, CSV, TSV, or Parquet.", 422)
    if request.headers.get("content-type", "").split(";", 1)[0].strip().lower() != "application/octet-stream":
        raise TrainingError("training_upload_type", "Send the dataset file as binary bytes.", 415)
    size_message = f"The dataset upload limit is {MAX_DATASET_BYTES // 1024**3} GiB."
    content_length = request.headers.get("content-length", "")
    declared_size = int(content_length) if content_length.isascii() and content_length.isdecimal() and len(content_length) < 20 else None
    if declared_size is not None and declared_size > MAX_DATASET_BYTES:
        raise TrainingError("training_dataset_size", size_message, 413)
    digest = sha256()
    size = 0
    try:
        directory = dataset_directory(runtime.root)
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
        if declared_size is not None and disk_usage(directory).free < declared_size:
            raise TrainingError("training_dataset_storage", "There is not enough free disk space in the training directory.", 507)
        with TemporaryDirectory(prefix=".upload-", dir=directory) as temporary:
            staged = Path(temporary) / "dataset"
            async with await open_file(staged, "wb") as output:
                async for part in request.stream():
                    size += len(part)
                    if size > MAX_DATASET_BYTES:
                        raise TrainingError("training_dataset_size", size_message, 413)
                    digest.update(part)
                    await output.write(part)
            if not size:
                raise TrainingError("invalid_training_dataset", "Choose a nonempty dataset file.", 422)
            checksum = digest.hexdigest()
            return await runtime.queue(idempotency_key, body=recipe,
                                       upload=DatasetUpload(staged, dataset_file(runtime.root, checksum), checksum, size, options))
    except ClientDisconnect:
        raise TrainingError("training_upload_interrupted", "The dataset upload was interrupted. Try again.", 400) from None
    except (OSError, DatasetError):
        raise TrainingError("training_dataset_storage", "The dataset could not be saved in the local training directory. Check permissions and free space.", 507) from None


@router.get("/training/jobs/{run_id}", response_model=JobDetail)
async def detail(run_id: UUID, store: Store):
    return await store.detail(run_id)


@router.get("/training/jobs/{run_id}/events", response_class=StreamingResponse)
async def events(run_id: UUID, store: Store, last_event_id: Annotated[int, Header(ge=0, le=2**63 - 1)] = 0):
    await store.job(run_id)

    async def frames():
        after = last_event_id
        try:
            while True:
                run = await store.job(run_id)
                for event in await store.events(run_id, after):
                    after = event.sequence
                    yield event_frame("span", event)
                if run.status not in {"queued", "running"}:
                    yield event_frame("done", run)
                    return
                yield ": waiting for training events\n\n"
                await asyncio.sleep(1)
        except psycopg.Error:
            yield event_frame("problem", Problem(code="trace_store", message="The training trace store is unavailable."))

    return event_stream(frames())


@router.post("/training/jobs/{run_id}/retry", response_model=Job, status_code=202)
async def retry(run_id: UUID, runtime: Runtime, idempotency_key: ActionKey):
    return await runtime.queue(idempotency_key, retry_of=run_id)


@router.get("/training/artifacts", response_model=list[Artifact])
async def artifacts(store: Store):
    return await store.artifacts()


@router.get("/training/artifacts/{artifact_id}", response_model=ModelCard)
async def model_card(artifact_id: UUID, store: Store):
    return await store.model_card(artifact_id)


@router.patch("/training/artifacts/{artifact_id}", response_model=Artifact)
async def rename(artifact_id: UUID, body: RenameArtifact, store: Store):
    return await store.rename_artifact(artifact_id, body.display_name)


@router.get("/training/artifacts/{artifact_id}/download/{variant}", response_class=FileResponse)
async def download(artifact_id: UUID, variant: ArtifactExport, runtime: Runtime):
    workspace = TemporaryDirectory(prefix="genai-model-export-")
    try:
        target = await runtime.export_weights(artifact_id, variant, Path(workspace.name))
    except BaseException:
        workspace.cleanup()
        raise
    return FileResponse(target, media_type="application/zip", filename=f"model-lab-{artifact_id}-{variant}.zip",
                        headers={"Cache-Control": "no-store"}, background=BackgroundTask(workspace.cleanup))


@router.post("/training/artifacts/{artifact_id}/approve", response_model=Artifact)
async def approve(artifact_id: UUID, body: ConfirmArtifactAction, runtime: Runtime):
    return await runtime.store.approve_artifact(artifact_id, runtime.root)


@router.post("/training/artifacts/{artifact_id}/import", response_model=Artifact)
async def import_model(artifact_id: UUID, body: ConfirmArtifactAction, runtime: Runtime):
    runtime.require_python()
    return await runtime.store.import_artifact(artifact_id, runtime.root)


@router.delete("/training/artifacts/{artifact_id}", status_code=204)
async def delete(artifact_id: UUID, body: ConfirmArtifactAction, runtime: Runtime):
    await runtime.store.delete_artifact(artifact_id, runtime.root)


@router.get("/adapters", response_model=list[Artifact])
async def adapters(store: Store):
    return [item for item in await store.artifacts() if item.kind == "adapter"]


@router.post("/training/artifacts/{artifact_id}/compare", response_model=Job, status_code=202)
async def compare(artifact_id: UUID, runtime: Runtime, idempotency_key: ActionKey):
    return await runtime.queue(idempotency_key, artifact_id=artifact_id)