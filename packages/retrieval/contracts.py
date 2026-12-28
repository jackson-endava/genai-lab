from datetime import datetime
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field


ChunkMode = Literal["fixed", "semantic", "hierarchical"]
MODES: tuple[ChunkMode, ...] = ("fixed", "semantic", "hierarchical")
CHUNKER_VERSION = "windows-480-80_semantic-600-050_parent-1200-v1"
RETRIEVAL_VERSION = "hybrid-rrf-v1"


class SearchOptions(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    mode: ChunkMode = "hierarchical"
    source: Literal["upload", "folder"] | None = None
    document_id: UUID | None = None
    top_k: int = Field(default=3, ge=1, le=8)
    candidate_k: int = Field(default=12, ge=1, le=24)
    rerank: bool = False
    expand_parents: bool = True


class SearchRequest(SearchOptions):
    query: str = Field(min_length=1, max_length=1200)


class CompareRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    query: str = Field(min_length=1, max_length=1200)
    left: SearchOptions = Field(default_factory=lambda: SearchOptions(mode="fixed"))
    right: SearchOptions = Field(default_factory=SearchOptions)


class ModelIdentity(BaseModel):
    name: str
    digest: str


class RerankerInfo(BaseModel):
    name: str
    backend: Literal["ollama", "llama_cpp"] = "ollama"
    available: bool
    enabled: bool
    loaded: bool
    revision: str | None = None
    quantization: str | None = None
    placement: Literal["CPU", "GPU", "CPU + GPU"] | None = None
    error: str | None = None


class IndexInfo(BaseModel):
    index_id: UUID
    document_id: UUID
    version_id: UUID
    name: str
    mode: ChunkMode
    chunker_version: str
    embedding_model: str
    embedding_digest: str
    dimension: int
    chunk_count: int
    parent_count: int
    created_at: datetime


class IndexedSource(BaseModel):
    document_id: UUID
    name: str
    source: Literal["upload", "folder"]


class StoredIndex(IndexInfo):
    stored_vectors: int


class EmbeddingInventory(BaseModel):
    schema_version: Literal[1] = 1
    indexes: list[StoredIndex]
    next_offset: int | None = None


class Passage(BaseModel):
    chunk_id: UUID
    parent_id: UUID | None
    page: int | None
    section: str | None
    start_offset: int
    end_offset: int
    token_estimate: int
    text: str


class ChunkPreview(BaseModel):
    index: IndexInfo
    chunks: list[Passage]
    total: int


class Candidate(Passage):
    index_id: UUID
    document_id: UUID
    version_id: UUID
    name: str
    source: Literal["upload", "folder"]
    dense_rank: int | None
    dense_score: float | None
    sparse_rank: int | None
    sparse_score: float | None
    fusion_rank: int
    fusion_score: float
    rerank_score: float | None = None
    final_rank: int | None = None
    parent: Passage | None = None


class SearchResult(BaseModel):
    schema_version: Literal[1] = 1
    config_version: Literal["hybrid-rrf-v1"] = RETRIEVAL_VERSION
    config: SearchOptions
    embedding: ModelIdentity
    dimension: int | None
    index_ids: list[UUID]
    reranker_model: str | None = None
    reranker_revision: str | None = None
    timings_ms: dict[str, float] = Field(default_factory=dict)
    candidates: list[Candidate] = Field(default_factory=list)


class Comparison(BaseModel):
    left: SearchResult
    right: SearchResult


class Citation(BaseModel):
    number: int
    name: str
    document_id: UUID
    version_id: UUID
    index_id: UUID
    chunk_id: UUID
    passage_id: UUID
    page: int | None
    section: str | None
    start_offset: int
    end_offset: int


class GroundedResult(BaseModel):
    status: Literal["cited", "abstained"]
    citations: list[Citation] = Field(default_factory=list)
    answer_kind: Literal["generated", "source_excerpt"] | None = None


class RankEvidence(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    chunk_id: UUID
    index_id: UUID
    document_id: UUID
    version_id: UUID
    parent_id: UUID | None
    page: int | None
    dense_rank: int | None
    dense_score: float | None
    sparse_rank: int | None
    sparse_score: float | None
    fusion_rank: int
    fusion_score: float
    rerank_score: float | None
    final_rank: int | None


class RetrievalEvidence(BaseModel):
    config_version: str
    embedding: ModelIdentity
    dimension: int | None
    index_ids: list[UUID]
    reranker_model: str | None
    reranker_revision: str | None = None
    timings_ms: dict[str, float]
    candidates: list[RankEvidence]

    @classmethod
    def from_result(cls, result: SearchResult):
        return cls(config_version=result.config_version, embedding=result.embedding, dimension=result.dimension,
                   index_ids=result.index_ids, reranker_model=result.reranker_model,
                   reranker_revision=result.reranker_revision, timings_ms=result.timings_ms,
                   candidates=[RankEvidence.model_validate(item) for item in result.candidates])