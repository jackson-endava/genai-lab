from collections.abc import Sequence
from dataclasses import asdict, dataclass
from uuid import UUID

from psycopg import AsyncConnection

from packages.documents.files import DocumentError, DocumentFiles, digest
from packages.observability.store import TraceStore
from packages.retrieval.contracts import CHUNKER_VERSION, ChunkMode, ChunkPreview, Citation, IndexInfo, ModelIdentity, Passage, SearchOptions
from packages.retrieval.index import IndexPlan


MAX_SEARCH_CHUNKS = 5000
ACTIVE = (
    "SELECT i.*, d.name, d.source, v.text_sha256 AS artifact_hash FROM lab_retrieval_indexes AS i "
    "JOIN lab_documents AS d ON d.document_id = i.document_id AND d.active_version_id = i.version_id "
    "JOIN lab_document_versions AS v ON v.version_id = i.version_id WHERE d.scope = 'local' AND d.state = 'ready' "
)


async def write_indexes(connection: AsyncConnection, indexes: Sequence[IndexPlan]) -> None:
    for plan in indexes:
        inserted = await connection.execute(
            "INSERT INTO lab_retrieval_indexes (index_id, document_id, version_id, mode, chunker_version, "
            "embedding_model, embedding_digest, dimension, collection, chunk_count, parent_count) "
            "VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) ON CONFLICT (index_id) DO NOTHING",
            (plan.index_id, plan.document_id, plan.version_id, plan.mode, CHUNKER_VERSION, plan.embedding.name,
             plan.embedding.digest, plan.dimension, plan.collection, len(plan.vectors), len(plan.chunks) - len(plan.vectors)),
        )
        if inserted.rowcount:
            async with connection.cursor() as cursor:
                await cursor.executemany(
                    "INSERT INTO lab_retrieval_chunks (index_id, chunk_id, parent_id, is_parent, text_sha256, page, "
                    "section, start_offset, end_offset, token_estimate) VALUES (%(index_id)s, %(chunk_id)s, %(parent_id)s, "
                    "%(is_parent)s, %(text_sha256)s, %(page)s, %(section)s, %(start_offset)s, %(end_offset)s, %(token_estimate)s)",
                    [asdict(chunk) | {"index_id": plan.index_id} for chunk in plan.chunks],
                )


@dataclass(frozen=True)
class ActiveIndex:
    info: IndexInfo
    collection: str
    source: str
    artifact_hash: str

    @classmethod
    def from_row(cls, row):
        return cls(IndexInfo.model_validate(row), row["collection"], row["source"], row["artifact_hash"])


class IndexStore:
    def __init__(self, traces: TraceStore, files: DocumentFiles):
        self.traces = traces
        self.files = files

    async def check(self) -> None:
        async with await self.traces.connect() as connection:
            await connection.execute("SELECT 1 FROM lab_retrieval_indexes JOIN lab_retrieval_chunks USING (index_id) LIMIT 0")
            await connection.execute("SELECT chunk_mode FROM lab_knowledge_settings WHERE scope = 'local'")

    async def chunk_mode(self) -> ChunkMode:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                "SELECT chunk_mode FROM lab_knowledge_settings WHERE scope = 'local'",
            )).fetchone()
        return row["chunk_mode"]

    async def has_parsed_sources(self, options: SearchOptions) -> bool:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                "SELECT EXISTS (SELECT 1 FROM lab_documents WHERE scope = 'local' AND state = 'ready' "
                "AND active_version_id IS NOT NULL AND (%s::text IS NULL OR source = %s) "
                "AND (%s::uuid IS NULL OR document_id = %s)) AS present",
                (options.source, options.source, options.document_id, options.document_id),
            )).fetchone()
        return row["present"]

    async def active(self, options: SearchOptions, model: ModelIdentity) -> list[ActiveIndex]:
        query = ACTIVE + "AND i.mode = %s AND i.chunker_version = %s AND i.embedding_model = %s AND i.embedding_digest = %s"
        arguments = [options.mode, CHUNKER_VERSION, model.name, model.digest]
        if options.source:
            query += " AND d.source = %s"
            arguments.append(options.source)
        if options.document_id:
            query += " AND i.document_id = %s"
            arguments.append(options.document_id)
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(query + " ORDER BY i.index_id", arguments)).fetchall()
        return [ActiveIndex.from_row(row) for row in rows]

    async def catalog(self, document_id: UUID | None = None, model: ModelIdentity | None = None, *,
                      limit: int = 300, offset: int = 0) -> list[IndexInfo]:
        query = ACTIVE
        arguments = []
        if document_id:
            query += "AND d.document_id = %s "
            arguments.append(document_id)
        if model:
            query += "AND i.chunker_version = %s AND i.embedding_model = %s AND i.embedding_digest = %s "
            arguments.extend((CHUNKER_VERSION, model.name, model.digest))
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(query + "ORDER BY i.created_at DESC, i.mode, i.index_id LIMIT %s OFFSET %s",
                                                    [*arguments, limit, offset])).fetchall()
        return [IndexInfo.model_validate(row) for row in rows]

    async def ensure_active(self, index_ids: Sequence[UUID]) -> None:
        if not index_ids:
            return
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                "SELECT count(*) AS total FROM (" + ACTIVE + "AND i.index_id = ANY(%s)) AS active_indexes",
                (list(index_ids),),
            )).fetchone()
        if row["total"] != len(index_ids):
            raise DocumentError("sources_changed", "A source changed during retrieval. Run the request again.", 409)

    async def obsolete(self, document_id: UUID | None = None) -> list[tuple[str, UUID]]:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(
                "SELECT i.collection, i.index_id FROM lab_retrieval_indexes AS i JOIN lab_documents AS d USING (document_id) "
                "WHERE d.scope = 'local' AND (%s::uuid IS NULL OR d.document_id = %s) "
                "AND d.active_version_id IS DISTINCT FROM i.version_id",
                (document_id, document_id),
            )).fetchall()
        return [(row["collection"], row["index_id"]) for row in rows]

    def excerpt(self, row, text: str) -> Passage:
        value = text[row["start_offset"]:row["end_offset"]]
        if digest(value.encode()) != row["text_sha256"]:
            raise DocumentError("index_artifact", "A stored chunk does not match its extracted-text artifact. Reindex the source.", 503)
        return Passage.model_validate(row | {"text": value})

    async def citation_text(self, citation: Citation) -> str | None:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                "SELECT p.*, i.artifact_hash FROM (" + ACTIVE + ") i "
                "JOIN lab_retrieval_chunks c ON c.index_id = i.index_id AND NOT c.is_parent "
                "JOIN lab_retrieval_chunks p ON p.index_id = c.index_id AND p.chunk_id = %s "
                "AND (p.chunk_id = c.chunk_id OR p.chunk_id = c.parent_id) "
                "WHERE i.index_id = %s AND i.document_id = %s AND i.version_id = %s AND i.name = %s AND c.chunk_id = %s",
                (citation.passage_id, citation.index_id, citation.document_id, citation.version_id, citation.name, citation.chunk_id),
            )).fetchone()
        if row is None or row["page"] != citation.page or row["section"] != citation.section:
            return None
        if not row["start_offset"] <= citation.start_offset < citation.end_offset <= row["end_offset"]:
            return None
        text = self.files.get(row["artifact_hash"]).decode()
        self.excerpt(row, text)
        return text[citation.start_offset:citation.end_offset]

    async def children(self, indexes: list[ActiveIndex]) -> dict[UUID, tuple[ActiveIndex, Passage]]:
        if sum(index.info.chunk_count for index in indexes) > MAX_SEARCH_CHUNKS:
            raise DocumentError("search_corpus_limit", "This lab search is limited to 5,000 chunks. Filter by document or source.", 422)
        lookup = {index.info.index_id: index for index in indexes}
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(
                "SELECT * FROM lab_retrieval_chunks WHERE index_id = ANY(%s) AND NOT is_parent", (list(lookup),),
            )).fetchall()
        texts = {key: self.files.get(key).decode() for key in {index.artifact_hash for index in indexes}}
        return {row["chunk_id"]: (lookup[row["index_id"]], self.excerpt(row, texts[lookup[row["index_id"]].artifact_hash]))
                for row in rows}

    async def parents(self, candidates: list[tuple[ActiveIndex, UUID]]) -> dict[UUID, Passage]:
        indexes = {index.info.index_id: index for index, _ in candidates}
        texts = {key: self.files.get(key).decode() for key in {index.artifact_hash for index in indexes.values()}}
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(
                "SELECT * FROM lab_retrieval_chunks WHERE chunk_id = ANY(%s) AND index_id = ANY(%s) AND is_parent",
                ([parent_id for _, parent_id in candidates], list(indexes)),
            )).fetchall()
        return {row["chunk_id"]: self.excerpt(row, texts[indexes[row["index_id"]].artifact_hash]) for row in rows}

    async def preview(self, index_id: UUID, offset: int) -> ChunkPreview:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(ACTIVE + "AND i.index_id = %s", (index_id,))).fetchone()
            if row is None:
                raise DocumentError("unknown_index", "This index is not active or was not found.", 404)
            index = ActiveIndex.from_row(row)
            rows = await (await connection.execute(
                "SELECT * FROM lab_retrieval_chunks WHERE index_id = %s ORDER BY start_offset, is_parent DESC, chunk_id LIMIT 40 OFFSET %s",
                (index_id, offset),
            )).fetchall()
        text = self.files.get(index.artifact_hash).decode()
        await self.ensure_active([index_id])
        return ChunkPreview(index=index.info, chunks=[self.excerpt(item, text) for item in rows],
                            total=index.info.chunk_count + index.info.parent_count)