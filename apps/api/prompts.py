from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Request, Response

from apps.api.http import local_origin
from packages.prompts.contracts import (
    DecidePrompt, PromptComparison, PromptDetail, PromptError, PromptEvent, PromptInputs, PromptName, PromptSummary,
    RollbackPrompt, SavePrompt, SubmitPrompt,
)
from packages.prompts.store import PromptStore


def require_prompts(request: Request, response: Response) -> PromptStore:
    response.headers["Cache-Control"] = "no-store"
    services = request.app.state.lab
    if services.prompts is None:
        raise PromptError("prompt_store", services.store_error or "Configure PostgreSQL to use the prompt registry.", 503)
    return services.prompts


Registry = Annotated[PromptStore, Depends(require_prompts)]
ActionKey = Annotated[UUID, Header(alias="Idempotency-Key")]
router = APIRouter(prefix="/api/prompts", tags=["prompts"], dependencies=[Depends(local_origin)])


@router.get("", response_model=list[PromptSummary])
async def catalog(registry: Registry):
    return await registry.catalog()


@router.get("/{name}", response_model=PromptDetail)
async def prompt(name: PromptName, registry: Registry):
    return await registry.detail(name)


@router.post("/{name}/versions", response_model=PromptEvent, status_code=201)
async def save(name: PromptName, body: SavePrompt, registry: Registry, idempotency_key: ActionKey):
    return await registry.save(name, body, idempotency_key)


@router.post("/{name}/versions/{version_id}/compare", response_model=PromptComparison)
async def compare(name: PromptName, version_id: UUID, body: PromptInputs, registry: Registry):
    return await registry.comparison(name, version_id, body.values)


@router.post("/{name}/versions/{version_id}/submit", response_model=PromptEvent)
async def submit(name: PromptName, version_id: UUID, body: SubmitPrompt, registry: Registry, idempotency_key: ActionKey):
    return await registry.transition(name, version_id, "submit", body, idempotency_key)


@router.post("/{name}/versions/{version_id}/{action}", response_model=PromptEvent)
async def decide(name: PromptName, version_id: UUID, action: Literal["approve", "reject", "promote"], body: DecidePrompt,
                 registry: Registry, idempotency_key: ActionKey):
    return await registry.transition(name, version_id, action, body, idempotency_key)


@router.post("/{name}/rollback", response_model=PromptEvent)
async def rollback(name: PromptName, body: RollbackPrompt, registry: Registry, idempotency_key: ActionKey):
    return await registry.transition(name, body.version_id, "rollback", body, idempotency_key)