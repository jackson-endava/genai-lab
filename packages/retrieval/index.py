from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from typing import TypeVar
from uuid import UUID, uuid5

from packages.documents.files import DocumentError, ParsedText, digest
from packages.retrieval.chunking import TOKEN, Boundary, layouts, semantic_chunks
from packages.retrieval.contracts import CHUNKER_VERSION, MODES, ChunkMode, ModelIdentity
from packages.retrieval.runtime import RetrievalRuntime, collection_for


@dataclass(frozen=True)
class IndexedChunk:
    chunk_id: UUID
    parent_id: UUID | None
    is_parent: bool
    text_sha256: str
    page: int | None
    section: str | None
    start_offset: int
    end_offset: int
    token_estimate: int


@dataclass(frozen=True)
class IndexPlan:
    index_id: UUID
    document_id: UUID
    version_id: UUID
    mode: ChunkMode
    embedding: ModelIdentity
    dimension: int
    collection: str
    chunks: list[IndexedChunk]
    vectors: list[tuple[UUID, list[float]]]


async def prepare(runtime: RetrievalRuntime, document_id: UUID, version_id: UUID, name: str, parsed: ParsedText,
                  observe: Callable[..., Awaitable]):
    fixed, children, groups = await observe("chunk", layouts, name, parsed)
    text = parsed.text

    async def embed() -> list[IndexPlan]:
        model = await runtime.identify()
        units = list(dict.fromkeys(boundary.text(text) for group in groups for boundary in group))
        vectors = dict(zip(units, await runtime.embed(units)))
        semantic = semantic_chunks(text, groups, vectors)
        pieces = {"fixed": fixed, "semantic": semantic, "hierarchical": children}
        missing = list(dict.fromkeys(piece.boundary.text(text) for mode in MODES for piece in pieces[mode]
                                     if piece.boundary.text(text) not in vectors))
        vectors.update(zip(missing, await runtime.embed(missing)))
        if not vectors or any(not pieces[mode] for mode in MODES):
            raise DocumentError("empty_index", "No searchable passages could be built for this document.", 422)
        dimension = len(next(iter(vectors.values())))
        if any(len(vector) != dimension for vector in vectors.values()) or await runtime.identify() != model:
            raise DocumentError("embedding_changed", "The embedding model changed during indexing. Retry with a stable model tag.", 409)
        collection = collection_for(model, dimension)
        plans = []
        for mode in MODES:
            index_id = uuid5(version_id, f"{mode}/{CHUNKER_VERSION}/{model.name}/{model.digest}/{dimension}")
            parents: dict[Boundary, IndexedChunk] = {}
            chunks, points = [], []

            def chunk(boundary: Boundary, *, is_parent: bool, parent_id: UUID | None = None) -> IndexedChunk:
                content = boundary.text(text)
                chunk_id = uuid5(index_id, f"{is_parent}/{parent_id}/{boundary.start}/{boundary.end}")
                return IndexedChunk(chunk_id, parent_id, is_parent, digest(content.encode()), boundary.page, boundary.section,
                                    boundary.start, boundary.end, len(TOKEN.findall(content)))

            for piece in pieces[mode]:
                parent = None
                if piece.parent is not None:
                    parent = parents.get(piece.parent)
                    if parent is None:
                        parent = parents[piece.parent] = chunk(piece.parent, is_parent=True)
                child = chunk(piece.boundary, is_parent=False, parent_id=parent.chunk_id if parent else None)
                chunks.append(child)
                points.append((child.chunk_id, vectors[piece.boundary.text(text)]))
            plans.append(IndexPlan(index_id, document_id, version_id, mode, model, dimension, collection,
                                   [*parents.values(), *chunks], points))
        return plans

    plans = await observe("embed", embed)

    async def stage() -> None:
        await runtime.ensure_collection(plans[0].collection, plans[0].dimension)
        for plan in plans:
            await runtime.stage(plan.collection, plan.index_id, plan.vectors)

    async def verify() -> None:
        for plan in plans:
            await runtime.verify(plan.collection, plan.index_id, len(plan.vectors))

    await observe("stage_index", stage)
    await observe("verify_index", verify)
    return plans