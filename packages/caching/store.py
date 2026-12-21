from collections.abc import Mapping
from datetime import datetime, timezone
from hashlib import sha256
from json import dumps
from re import fullmatch
from uuid import NAMESPACE_URL, UUID, uuid5

from pydantic import ValidationError
from redis.asyncio import Redis

from packages.caching.contracts import CacheError, CachedTrace, Entry, Invalidation, Lineage, Namespace
from packages.core.settings import number
from packages.observability.store import TraceStore
from packages.prompts.contracts import PromptName
from packages.retrieval.contracts import ChunkMode, ModelIdentity
from packages.retrieval.runtime import RetrievalRuntime


KEY_PREFIX = "lab:semantic-cache:v1:"
SCOPE = "lab-semantic-cache-v1"
MAX_CANDIDATES = 8
WRITE_ENTRY = """
redis.call('ZREMRANGEBYSCORE', KEYS[1], '-inf', ARGV[1])
if redis.call('EXISTS', KEYS[2]) == 1 or redis.call('ZCARD', KEYS[1]) >= tonumber(ARGV[2]) then return 0 end
redis.call('SET', KEYS[2], ARGV[5], 'EX', ARGV[3])
redis.call('ZADD', KEYS[1], ARGV[4], ARGV[6])
return 1
"""


def now() -> datetime:
    return datetime.now(timezone.utc)


def digest(text: str) -> str:
    return sha256(text.encode()).hexdigest()


def exact_key(question: str, lineage: Lineage) -> str:
    exclude = {"system_prompt_version_id"} if lineage.system_prompt_version_id is None else set()
    value = dumps([question.strip(), lineage.model_dump(mode="json", exclude=exclude)], sort_keys=True, separators=(",", ":"))
    return digest(value)


def entry_id(key: str) -> UUID:
    return uuid5(NAMESPACE_URL, KEY_PREFIX + key)


def prefix(instance: UUID) -> str:
    return f"{KEY_PREFIX}{instance}:"


def collection_for(model: ModelIdentity, dimension: int) -> str:
    return f"lab_semcache_{digest(f'{model.name}:{model.digest}')[:24]}_{dimension}"


class CacheStore:
    def __init__(self, traces: TraceStore, environment: Mapping[str, str]):
        self.traces = traces
        self.redis = Redis(host="127.0.0.1", port=number(environment, "REDIS_PORT", 6379), decode_responses=True,
                           socket_timeout=2, socket_connect_timeout=2)

    async def close(self) -> None:
        await self.redis.aclose()

    async def instance(self) -> UUID:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute("SELECT instance_id FROM lab_cache_scope WHERE scope = 'local'")).fetchone()
        if row is None:
            raise CacheError("cache_state", "The local cache scope is missing. Run `make migrate`.")
        return row["instance_id"]

    async def state(self, namespace: Namespace, default_layout: bool, route: PromptName = "document-selection", *,
                    system_prompt: bool = False) -> tuple[UUID, UUID, ChunkMode, dict[str, int]]:
        names = [namespace, f"prompt:{route}", "policy:active"] + (["rag:default-layout"] if default_layout else [])
        if system_prompt and route == "document-selection":
            names.append("prompt:chat")
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                "SELECT c.instance_id, p.active_version_id, s.chunk_mode, COALESCE((SELECT jsonb_object_agg(namespace, revision) "
                "FROM lab_cache_revisions WHERE namespace = ANY(%s)), '{}'::jsonb) AS revisions "
                "FROM lab_prompts p CROSS JOIN lab_knowledge_settings s CROSS JOIN lab_cache_scope c "
                "WHERE p.name = %s AND p.scope = 'local' AND s.scope = 'local' AND c.scope = 'local'", (names, route),
            )).fetchone()
        if row is None:
            raise CacheError("cache_state", "The local prompt or Knowledge Base settings are missing.")
        return row["instance_id"], row["active_version_id"], row["chunk_mode"], {name: row["revisions"].get(name, 0) for name in names}

    async def invalidate(self, namespace: Namespace, key: UUID) -> Invalidation:
        async with await self.traces.connect() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(72459020, hashtext(%s))", (str(key),))
            row = await (await connection.execute(
                "SELECT * FROM lab_cache_invalidations WHERE request_key = %s", (key,),
            )).fetchone()
            if row is not None and row["namespace"] != namespace:
                raise CacheError("idempotency_conflict", "This key was already used for a different namespace.", 409)
            if row is None:
                row = await (await connection.execute(
                    "SELECT * FROM lab_cache_invalidate(%s, 'manual_invalidation', %s)", (namespace, key),
                )).fetchone()
        return Invalidation.model_validate(row)

    async def history(self) -> tuple[list[Invalidation], list[CachedTrace]]:
        async with await self.traces.connect() as connection:
            activity = await (await connection.execute(
                "SELECT * FROM lab_cache_invalidations WHERE hidden_at IS NULL ORDER BY sequence DESC LIMIT 50",
            )).fetchall()
            recent = await (await connection.execute(
                "SELECT run_id, payload->>'timestamp' AS timestamp, payload->'duration_ms' AS duration_ms, "
                "payload->'cache' AS decision FROM lab_trace_events WHERE payload->>'stage' = 'cache' "
                "AND payload->>'cache' IS NOT NULL ORDER BY sequence DESC LIMIT 100",
            )).fetchall()
        return [Invalidation.model_validate(row) for row in activity], [CachedTrace.model_validate(row) for row in recent]

    async def hide_invalidation(self, sequence: int) -> None:
        async with await self.traces.connect() as connection:
            await connection.execute(
                "UPDATE lab_cache_invalidations SET hidden_at = clock_timestamp() WHERE sequence = %s AND hidden_at IS NULL",
                (sequence,),
            )

    async def read(self, instance: UUID, ids: list[UUID]) -> dict[UUID, Entry]:
        if not ids:
            return {}
        values = await self.redis.mget([prefix(instance) + str(identifier) for identifier in ids])
        found = {}
        current = now()
        for identifier, value in zip(ids, values):
            if value is not None:
                try:
                    entry = Entry.model_validate_json(value)
                except ValidationError:
                    continue
                if entry.entry_id == identifier and entry.lineage.instance_id == instance and entry.expires_at > current:
                    found[identifier] = entry
        return found

    async def entries(self, capacity: int) -> list[Entry]:
        instance = await self.instance()
        ids = await self.redis.zrangebyscore(prefix(instance) + "entries", now().timestamp(), "+inf", start=0, num=capacity)
        return list((await self.read(instance, [UUID(identifier) for identifier in ids])).values())

    async def write(self, entry: Entry, ttl: int, capacity: int) -> bool:
        key_base = prefix(entry.lineage.instance_id)
        inserted = await self.redis.eval(WRITE_ENTRY, 2, key_base + "entries", key_base + str(entry.entry_id),
                                         entry.created_at.timestamp(), capacity, ttl, entry.expires_at.timestamp(),
                                         entry.model_dump_json(), str(entry.entry_id))
        return inserted == 1

    async def remove_entry(self, instance: UUID, identifier: UUID) -> float:
        key_base = prefix(instance)
        async with self.redis.pipeline(transaction=True) as batch:
            timestamp, _, _ = await batch.time().delete(key_base + str(identifier)).zrem(key_base + "entries", str(identifier)).execute()
        return timestamp[0] + timestamp[1] / 1_000_000

    async def clear_instance(self, runtime: RetrievalRuntime, instance: UUID) -> None:
        await self.redis.ping()
        for collection in await self.candidate_collections(runtime):
            await runtime.request("qdrant", "POST", f"/collections/{collection}/points/delete?wait=true", missing=True, timeout=12, json={
                "filter": {"must": [{"key": "scope", "match": {"value": SCOPE}}, {"key": "instance", "match": {"value": str(instance)}}]},
            })
        pending = []
        async for key in self.redis.scan_iter(match=prefix(instance) + "*"):
            pending.append(key)
            if len(pending) >= 128:
                await self.redis.delete(*pending)
                pending.clear()
        if pending:
            await self.redis.delete(*pending)

    @staticmethod
    async def candidate_collections(runtime: RetrievalRuntime) -> list[str]:
        response = await runtime.request("qdrant", "GET", "/collections", timeout=4)
        try:
            names = [item["name"] for item in response["result"]["collections"]]
        except (KeyError, TypeError):
            raise CacheError("cache_vectors", "Qdrant returned an invalid collection list.") from None
        return [name for name in names if isinstance(name, str) and fullmatch(r"lab_semcache_[0-9a-f]{24}_[1-9][0-9]*", name)]

    async def remove_candidates(self, runtime: RetrievalRuntime, instance: UUID, identifier: UUID, cutoff: float) -> None:
        for collection in await self.candidate_collections(runtime):
            await runtime.request("qdrant", "POST", f"/collections/{collection}/points/delete?wait=true", missing=True, timeout=4, json={
                "filter": {"must": [{"key": "scope", "match": {"value": SCOPE}},
                                    {"key": "instance", "match": {"value": str(instance)}},
                                    {"has_id": [str(identifier)]}],
                           "must_not": [{"key": "created", "range": {"gt": cutoff}}]},
            })

    async def nearest(self, runtime: RetrievalRuntime, lineage: Lineage, vector: list[float]) -> list[tuple[UUID, float]]:
        if lineage.embedding is None:
            return []
        collection = collection_for(lineage.embedding, len(vector))
        response = await runtime.request("qdrant", "POST", f"/collections/{collection}/points/query", missing=True, timeout=4, json={
            "query": vector, "limit": MAX_CANDIDATES, "with_payload": False, "with_vector": False, "params": {"exact": True},
            "filter": {"must": [{"key": "scope", "match": {"value": SCOPE}},
                                {"key": "instance", "match": {"value": str(lineage.instance_id)}},
                                {"key": "namespace", "match": {"value": lineage.namespace}},
                                {"key": "expires", "range": {"gt": now().timestamp()}}]},
        })
        if response is None:
            return []
        try:
            return [(UUID(point["id"]), float(point["score"])) for point in response["result"]["points"]]
        except (KeyError, TypeError, ValueError):
            raise CacheError("cache_vectors", "Qdrant returned invalid cache candidates.") from None

    async def index(self, runtime: RetrievalRuntime, entry: Entry, vector: list[float]) -> None:
        if entry.lineage.embedding is None:
            return
        collection = collection_for(entry.lineage.embedding, len(vector))
        await runtime.ensure_collection(collection, len(vector))
        await runtime.request("qdrant", "POST", f"/collections/{collection}/points/delete?wait=true", timeout=4, json={
            "filter": {"must": [{"key": "scope", "match": {"value": SCOPE}},
                                {"key": "instance", "match": {"value": str(entry.lineage.instance_id)}},
                                {"key": "expires", "range": {"lte": now().timestamp()}}]},
        })
        await runtime.request("qdrant", "PUT", f"/collections/{collection}/points?wait=true", timeout=4, json={
            "points": [{"id": str(entry.entry_id), "vector": vector,
                        "payload": {"scope": SCOPE, "instance": str(entry.lineage.instance_id), "created": entry.created_at.timestamp(),
                                    "namespace": entry.namespace, "expires": entry.expires_at.timestamp()}}],
        })