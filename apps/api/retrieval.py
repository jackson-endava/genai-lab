from typing import Annotated, Literal
from uuid import UUID

from fastapi import APIRouter, Depends, Query, Request
from pydantic import BaseModel

from apps.api.http import local_origin
from packages.documents.files import DocumentError
from packages.retrieval.contracts import (
    ChunkMode, ChunkPreview, CompareRequest, Comparison, EmbeddingInventory, IndexInfo, SearchOptions,
    SearchRequest, SearchResult,
)
from packages.retrieval.search import SearchService
from packages.retrieval.contracts import IndexedSource


class RetrievalSettings(BaseModel):
    schema_version: Literal[1] = 1
    enabled: bool
    embedding_model: str | None
    reranker_model: str | None
    chunk_mode: ChunkMode | None = None
    error: str | None = None


def require_retrieval(request: Request) -> SearchService:
    services = request.app.state.lab
    if services.retrieval is None:
        raise DocumentError("retrieval_configuration", services.retrieval_error, 503)
    return services.retrieval


Retrieval = Annotated[SearchService, Depends(require_retrieval)]
router = APIRouter(prefix="/api/retrieval", tags=["retrieval"])


@router.get("/settings", response_model=RetrievalSettings)
async def settings(request: Request):
    services = request.app.state.lab
    mode = await services.retrieval.store.chunk_mode() if services.retrieval is not None else None
    return RetrievalSettings(enabled=services.retrieval is not None, embedding_model=services.embedding_name or None,
                             reranker_model=services.reranker.name or None, chunk_mode=mode, error=services.retrieval_error or None)


@router.get("/indexes", response_model=list[IndexInfo])
async def indexes(retrieval: Retrieval, document_id: UUID | None = None):
    return await retrieval.store.catalog(document_id, await retrieval.runtime.identify())


@router.get("/sources", response_model=list[IndexedSource])
async def sources(retrieval: Retrieval):
    options = await retrieval.with_default_mode(SearchOptions())
    current = await retrieval.store.active(options, await retrieval.runtime.identify())
    sources = {item.info.document_id: IndexedSource(document_id=item.info.document_id, name=item.info.name, source=item.source)
               for item in current}
    return sorted(sources.values(), key=lambda item: (item.name.casefold(), item.source, item.document_id))


@router.get("/inventory", response_model=EmbeddingInventory)
async def inventory(retrieval: Retrieval, offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0):
    return await retrieval.inventory(offset)


@router.get("/indexes/{index_id}/chunks", response_model=ChunkPreview)
async def chunks(index_id: UUID, retrieval: Retrieval, offset: Annotated[int, Query(ge=0, le=2**31 - 1)] = 0):
    return await retrieval.store.preview(index_id, offset)


@router.post("/search", response_model=SearchResult, dependencies=[Depends(local_origin)])
async def search(body: SearchRequest, retrieval: Retrieval):
    return await retrieval.search(body.query, SearchOptions.model_validate(body.model_dump(exclude={"query"}, exclude_unset=True)))


@router.post("/compare", response_model=Comparison, dependencies=[Depends(local_origin)])
async def compare(body: CompareRequest, retrieval: Retrieval):
    return await retrieval.compare(body.query, body.left, body.right)