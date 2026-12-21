from typing import Annotated
from uuid import UUID

from fastapi import APIRouter, Depends, Header, Request, Response

from apps.api.http import local_origin
from packages.governance.contracts import (
    Activation, Catalog, Comparison, PolicyDecision, PolicyError, PolicyTest, PolicyVersion, PromotePolicy, RegressionDataset, SavePolicy,
)
from packages.governance.store import PolicyStore


def require_policies(request: Request, response: Response) -> PolicyStore:
    response.headers["Cache-Control"] = "no-store"
    services = request.app.state.lab
    if services.policies is None:
        raise PolicyError("policy_unavailable", services.store_error or "Configure PostgreSQL to use the policy registry.")
    return services.policies


Registry = Annotated[PolicyStore, Depends(require_policies)]
ActionKey = Annotated[UUID, Header(alias="Idempotency-Key")]
router = APIRouter(prefix="/api/policies", tags=["policies"], dependencies=[Depends(local_origin)])


@router.get("", response_model=Catalog)
async def catalog(registry: Registry):
    return await registry.catalog()


@router.post("/versions", response_model=PolicyVersion, status_code=201)
async def save(body: SavePolicy, registry: Registry, idempotency_key: ActionKey):
    return await registry.save(body, idempotency_key)


@router.post("/test", response_model=PolicyDecision)
async def preview(body: PolicyTest, registry: Registry):
    return await registry.test(body)


@router.get("/versions/{version_id}/comparisons", response_model=list[Comparison])
async def comparisons(version_id: UUID, registry: Registry):
    return await registry.comparisons(version_id)


@router.post("/versions/{version_id}/comparisons", response_model=Comparison, status_code=201)
async def compare(version_id: UUID, body: RegressionDataset, registry: Registry, idempotency_key: ActionKey):
    return await registry.compare(version_id, body, idempotency_key)


@router.post("/{version_id}/promote", response_model=Activation)
async def promote(version_id: UUID, body: PromotePolicy, registry: Registry, idempotency_key: ActionKey):
    return await registry.promote(version_id, body, idempotency_key)