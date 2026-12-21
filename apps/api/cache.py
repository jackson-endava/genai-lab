from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Path, Request, Response

from apps.api.http import local_origin
from packages.caching.contracts import (
    AuditCase, AuditInput, CacheAudit, CacheError, CacheStats, ConfirmRemoval, Decision,
    EntryRemoval, Invalidate, Invalidation, ProbeRequest, ProbeResult,
)
from packages.caching.service import CacheService
from packages.evaluation.scoring import score_cache_reuse
from packages.inference.chat import ChatService


def require_cache(request: Request, response: Response) -> CacheService:
    response.headers["Cache-Control"] = "no-store"
    services = request.app.state.lab
    if services.cache is None:
        raise CacheError("cache_configuration", services.cache_error or services.store_error or "Configure the local cache.")
    return services.cache


def chat_service(request: Request) -> ChatService:
    return request.app.state.lab.require_model()


Registry = Annotated[CacheService, Depends(require_cache)]
Chat = Annotated[ChatService, Depends(chat_service)]
ActionKey = Annotated[UUID, Header(alias="Idempotency-Key")]
router = APIRouter(prefix="/api/cache", tags=["cache"], dependencies=[Depends(local_origin)])


@router.get("/stats", response_model=CacheStats)
async def stats(cache: Registry):
    return await cache.stats()


@router.post("/lookup", response_model=ProbeResult, dependencies=[Depends(require_cache)])
async def lookup(body: ProbeRequest, chat: Chat):
    return await chat.probe_cache(body)


@router.post("/audit", response_model=CacheAudit, dependencies=[Depends(require_cache)])
async def audit(body: AuditInput, chat: Chat):
    cases = []
    for probe in body.cases:
        result = await chat.probe_cache(probe)
        decision = Decision.model_validate(result.model_dump(include=set(Decision.model_fields)))
        reused = decision.verdict in {"exact_hit", "semantic_hit"}
        cases.append(AuditCase(expected_reuse=probe.expected_reuse, reused=reused, correct=reused == probe.expected_reuse, decision=decision))
    return score_cache_reuse(cases)


@router.post("/invalidate", response_model=Invalidation)
async def invalidate(body: Invalidate, cache: Registry, idempotency_key: ActionKey):
    return await cache.store.invalidate(body.namespace, idempotency_key)


@router.delete("/entries/{identifier}", response_model=EntryRemoval)
async def delete_entry(identifier: UUID, _: ConfirmRemoval, cache: Registry):
    return await cache.delete_entry(identifier)


@router.delete("/invalidations/{sequence}", status_code=204)
async def hide_invalidation(sequence: Annotated[int, Path(ge=1, le=2**63 - 1)], _: ConfirmRemoval, cache: Registry):
    await cache.store.hide_invalidation(sequence)