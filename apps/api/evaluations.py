import csv
from io import StringIO
from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Request, Response

from apps.api.http import local_origin
from packages.evaluation.contracts import (
    CreateRun, Dataset, DatasetInput, DefaultDataset, DefaultDatasetInput, EvaluationDetail, EvaluationError, EvaluationRun,
)
from packages.evaluation.store import EvaluationStore
from packages.prompts.contracts import PromptName


def validation_message(errors: list[dict]) -> str:
    error = errors[0]
    kind = error["type"]
    location = error["loc"][1:]
    if kind == "extra_forbidden":
        location = location[:-1]
    path = ""
    for part in location:
        if isinstance(part, int):
            path += f"[{part + 1}]"
        elif part.isascii() and all(character.isalnum() or character in "_-" for character in part):
            path += ("." if path else "") + part
    messages = {
        "missing": "This field is required.",
        "extra_forbidden": "An unrecognized field was supplied.",
        "json_invalid": "Send a valid JSON request.",
        "string_pattern_mismatch": "Start with a lowercase letter and use only lowercase letters, digits, or hyphens (up to 48 characters).",
        "uuid_parsing": "Use a valid UUID.",
        "uuid_type": "Use a valid UUID.",
    }
    message = messages.get(kind)
    if message is None:
        message = error["msg"].removeprefix("Value error, ")
    return f"{path}: {message}" if path else message


def require_evaluations(request: Request, response: Response) -> EvaluationStore:
    response.headers["Cache-Control"] = "no-store"
    services = request.app.state.lab
    if services.evaluations is None:
        raise EvaluationError("evaluation_store", services.store_error or "Configure PostgreSQL to use evaluations.", 503)
    return services.evaluations


Registry = Annotated[EvaluationStore, Depends(require_evaluations)]
ActionKey = Annotated[UUID, Header(alias="Idempotency-Key")]
router = APIRouter(prefix="/api/evaluations", tags=["evaluations"], dependencies=[Depends(local_origin)])


@router.get("/datasets", response_model=list[Dataset])
async def datasets(store: Registry):
    return await store.datasets()


@router.post("/datasets", response_model=Dataset, status_code=201)
async def register(body: DatasetInput, store: Registry, idempotency_key: ActionKey):
    return await store.register(body, idempotency_key)


@router.get("/defaults", response_model=list[DefaultDataset])
async def defaults(store: Registry):
    return await store.defaults()


@router.put("/defaults/{route}", response_model=DefaultDataset)
async def set_default(route: PromptName, body: DefaultDatasetInput, store: Registry):
    return await store.set_default(route, body.dataset_version_id)


@router.get("/runs", response_model=list[EvaluationRun])
async def runs(store: Registry, event_id: UUID | None = None):
    return await store.runs(event_id)


@router.post("/runs", response_model=EvaluationRun, status_code=202)
async def enqueue(body: CreateRun, store: Registry, idempotency_key: ActionKey):
    return await store.enqueue(idempotency_key, body)


@router.get("/runs/{run_id}", response_model=EvaluationDetail)
@router.get("/compare", response_model=EvaluationDetail)
async def compare(run_id: UUID, store: Registry):
    return await store.detail(run_id)


@router.post("/runs/{run_id}/retry", response_model=EvaluationRun, status_code=202)
async def retry(run_id: UUID, store: Registry, idempotency_key: ActionKey):
    return await store.enqueue(idempotency_key, retry_id=run_id)


def spreadsheet_cell(value: str | None) -> str:
    if not value:
        return ""
    return "'" + value if value.startswith(("\t", "\r", "\n")) or value.lstrip().startswith(("=", "+", "-", "@")) else value


@router.get("/runs/{run_id}/export", response_class=Response)
async def export(run_id: UUID, store: Registry, format: Literal["json", "csv"] = "json"):
    detail = await store.detail(run_id)
    headers = {"Content-Disposition": f'attachment; filename="evaluation-{run_id}.{format}"', "Cache-Control": "no-store"}
    if format == "json":
        return Response(detail.model_dump_json(), media_type="application/json", headers=headers)
    output = StringIO()
    writer = csv.writer(output)
    writer.writerow(["case", "repetition", "change", "arm", "passed", "outcome", "output", "elapsed_ms",
                     "input_tokens", "output_tokens", "reference_overlap", "recall_at_k", "reciprocal_rank", "ndcg_at_k",
                     "citation_coverage", "error_code", "chat_run_id"])
    for pair in detail.pairs:
        for side, result in (("baseline", pair.baseline), ("candidate", pair.candidate)):
            scores = result.scores
            retrieval = scores.retrieval if scores else None
            writer.writerow([pair.case_key, pair.repetition, pair.change, side, scores.passed if scores else None,
                             result.outcome, spreadsheet_cell(result.output), result.elapsed_ms,
                             result.usage.input_tokens if result.usage else None, result.usage.output_tokens if result.usage else None,
                             scores.reference_overlap if scores else None, retrieval.recall_at_k if retrieval else None,
                             retrieval.reciprocal_rank if retrieval else None, retrieval.ndcg_at_k if retrieval else None,
                             retrieval.citation_coverage if retrieval else None, result.problem.code if result.problem else None,
                             result.chat_run_id])
    return Response(output.getvalue(), media_type="text/csv", headers=headers)