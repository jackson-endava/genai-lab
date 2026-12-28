import asyncio
import math
from time import perf_counter
from uuid import UUID

from packages.documents.files import DocumentError
from packages.retrieval.contracts import Candidate, Comparison, EmbeddingInventory, SearchOptions, SearchResult, StoredIndex
from packages.retrieval.grounding import evidence_terms, passage_terms
from packages.retrieval.ranking import bm25, fuse
from packages.retrieval.reranker import OllamaReranker
from packages.retrieval.runtime import RetrievalRuntime, collection_for
from packages.retrieval.store import IndexStore


INVENTORY_PAGE_SIZE = 12


def ranked(ranking: list[tuple[UUID, float]]) -> dict[UUID, tuple[int, float]]:
    return {chunk_id: (rank, score) for rank, (chunk_id, score) in enumerate(ranking, 1)}


class SearchService:
    def __init__(self, runtime: RetrievalRuntime, store: IndexStore, reranker: OllamaReranker):
        self.runtime = runtime
        self.store = store
        self.reranker = reranker

    async def with_default_mode(self, options: SearchOptions) -> SearchOptions:
        if "mode" in options.model_fields_set:
            return options
        return options.model_copy(update={"mode": await self.store.chunk_mode()})

    async def inventory(self, offset: int) -> EmbeddingInventory:
        model = await self.runtime.identify()
        catalog = await self.store.catalog(model=model, limit=INVENTORY_PAGE_SIZE + 1, offset=offset)
        page = catalog[:INVENTORY_PAGE_SIZE]
        counts = await asyncio.gather(*(self.runtime.count(collection_for(model, index.dimension), [index.index_id], missing=True)
                                        for index in page))
        await self.store.ensure_active([index.index_id for index in page])
        return EmbeddingInventory(
            indexes=[StoredIndex(**index.model_dump(), stored_vectors=count) for index, count in zip(page, counts)],
            next_offset=offset + INVENTORY_PAGE_SIZE if len(catalog) > INVENTORY_PAGE_SIZE else None,
        )

    async def compare(self, query: str, left: SearchOptions, right: SearchOptions) -> Comparison:
        first = await self.search(query, left)
        second = await self.search(query, right)
        await self.store.ensure_active(list(set(first.index_ids + second.index_ids)))
        return Comparison(left=first, right=second)

    async def search(self, query: str, options: SearchOptions, *, prefer_full_match: bool = False) -> SearchResult:
        options = await self.with_default_mode(options)
        model = await self.runtime.identify()
        reranker_name = self.reranker.name if options.rerank else None
        if options.rerank and not reranker_name:
            raise DocumentError("reranker_configuration", "Select a pulled reranker in Models or set RERANKER_MODEL_NAME in the project-root .env.", 503)
        indexes = await self.store.active(options, model)
        timings = {}
        result = SearchResult(config=options, embedding=model, dimension=None,
                              index_ids=[index.info.index_id for index in indexes],
                              reranker_model=reranker_name)
        if not indexes:
            return result

        width = max(options.top_k, options.candidate_k)
        started = perf_counter()
        vector, = await self.runtime.embed([query])
        timings["embed_query"] = (perf_counter() - started) * 1000
        if await self.runtime.identify() != model:
            raise DocumentError("embedding_changed", "The embedding model changed during search. Retry the request.", 409)
        dimension = len(vector)
        collection = indexes[0].collection
        if any(index.info.dimension != dimension or index.collection != collection for index in indexes):
            raise DocumentError("index_dimension", "Current indexes do not match the query vector dimensions. Reindex the source.", 503)

        started = perf_counter()
        corpus = await self.store.children(indexes)
        if len(corpus) != sum(index.info.chunk_count for index in indexes):
            raise DocumentError("index_verification", "A current index has incomplete chunk metadata. Reindex the source.", 503)
        dense = await self.runtime.dense(collection, result.index_ids, vector, width)
        timings["dense"] = (perf_counter() - started) * 1000
        if any(chunk_id not in corpus or not math.isfinite(score) for chunk_id, score in dense):
            raise DocumentError("index_response", "Qdrant returned a point outside the current index set.", 503)
        if len(dense) != min(len(corpus), width):
            raise DocumentError("index_verification", "Some indexed points are missing from Qdrant. Reindex the affected sources.", 503)

        started = perf_counter()
        sparse = await asyncio.to_thread(bm25, query, {key: value[1].text for key, value in corpus.items()}, width)
        timings["bm25"] = (perf_counter() - started) * 1000
        started = perf_counter()
        dense_scores, sparse_scores = ranked(dense), ranked(sparse)
        candidates = []
        for rank, (chunk_id, score) in enumerate(fuse(dense, sparse), 1):
            index, passage = corpus[chunk_id]
            dense_rank, dense_score = dense_scores.get(chunk_id, (None, None))
            sparse_rank, sparse_score = sparse_scores.get(chunk_id, (None, None))
            candidates.append(Candidate(
                **passage.model_dump(), index_id=index.info.index_id, document_id=index.info.document_id,
                version_id=index.info.version_id, name=index.info.name, source=index.source, dense_rank=dense_rank,
                dense_score=dense_score, sparse_rank=sparse_rank, sparse_score=sparse_score, fusion_rank=rank, fusion_score=score,
            ))
        timings["rrf"] = (perf_counter() - started) * 1000

        ranking = candidates
        reranker_revision = None
        if options.rerank and candidates:
            started = perf_counter()
            scores, reranker_revision = await self.reranker.score(query, [candidate.text for candidate in candidates], expected_name=reranker_name)
            for candidate, score in zip(candidates, scores):
                candidate.rerank_score = score
            ranking = [candidate for _, candidate in sorted(zip(scores, candidates), key=lambda entry: -entry[0])]
            timings["rerank"] = (perf_counter() - started) * 1000

        if prefer_full_match and (wanted := evidence_terms(query)):
            ranking = sorted(ranking, key=lambda candidate: wanted <= passage_terms(candidate.text), reverse=True)
        selected = ranking[:options.top_k]
        if options.expand_parents and options.mode == "hierarchical" and selected:
            started = perf_counter()
            parents = await self.store.parents([(corpus[item.chunk_id][0], item.parent_id)
                                                for item in selected if item.parent_id is not None])
            for candidate in selected:
                if candidate.parent_id not in parents:
                    raise DocumentError("index_parent", "A selected chunk is missing its parent passage. Reindex the source.", 503)
                candidate.parent = parents[candidate.parent_id]
            timings["expand_parents"] = (perf_counter() - started) * 1000
        for rank, candidate in enumerate(selected, 1):
            candidate.final_rank = rank

        await self.store.ensure_active(result.index_ids)
        return result.model_copy(update={"dimension": dimension, "timings_ms": timings, "candidates": candidates,
                         "reranker_revision": reranker_revision})