import math
from collections.abc import Mapping, Sequence
from uuid import UUID

import httpx

from packages.core.settings import number
from packages.documents.files import DocumentError, digest
from packages.inference.config import checked_url
from packages.inference.runtime import ModelError, ollama_roles, provider_http_failure
from packages.retrieval.contracts import ModelIdentity


BATCH = 32


def collection_for(model: ModelIdentity, dimension: int) -> str:
    key = digest(f"{model.name}\n{model.digest}".encode())[:24]
    return f"lab_rag_{key}_{dimension}"


def index_filter(indexes: Sequence[UUID]) -> dict:
    return {"must": [
        {"key": "scope", "match": {"value": "local"}},
        {"key": "index_id", "match": {"any": [str(index_id) for index_id in indexes]}},
    ]}


class RetrievalRuntime:
    def __init__(self, environment: Mapping[str, str]):
        self.model = (environment.get("EMBEDDING_MODEL_NAME") or "").strip()
        try:
            self.port = number(environment, "QDRANT_PORT", 6333)
            self.endpoint = ""
            self.device = "auto"
            if self.model:
                self.endpoint = checked_url(environment.get("EMBEDDING_MODEL_BASE_URL") or environment.get("LOCAL_MODEL_BASE_URL")
                                            or "http://127.0.0.1:11434", "EMBEDDING_MODEL_BASE_URL", local=True)
        except ValueError as error:
            raise DocumentError("retrieval_settings", str(error), 503) from None
        self.client = httpx.AsyncClient(trust_env=False, timeout=httpx.Timeout(120, connect=3))

    async def close(self) -> None:
        await self.client.aclose()

    async def request(self, service: str, method: str, path: str, *, missing: bool = False, **kwargs) -> dict | None:
        base = self.endpoint if service == "embedding" else f"http://127.0.0.1:{self.port}"
        try:
            response = await self.client.request(method, base + path, **kwargs)
            if missing and response.status_code == 404:
                return None
            response.raise_for_status()
            result = response.json()
            if isinstance(result, dict):
                return result
        except httpx.HTTPStatusError as error:
            if service == "embedding":
                status = error.response.status_code
                problem = provider_http_failure(status, error.response.content)
                code = "embedding_input" if status == 400 else "embedding_http"
                raise DocumentError(code, f"Embedding failed. {problem}", 422 if status == 400 else 503) from None
            raise DocumentError(f"{service}_http", f"The local {service} service returned HTTP {error.response.status_code}.", 503) from None
        except httpx.TimeoutException:
            raise DocumentError(f"{service}_unavailable", f"The local {service} service timed out. Check the runtime and retry.", 503) from None
        except (httpx.RequestError, ValueError):
            pass
        raise DocumentError(f"{service}_unavailable", f"The local {service} service is unavailable or returned invalid data.", 503)

    async def identify(self) -> ModelIdentity:
        if not self.model:
            raise DocumentError("embedding_configuration", "Set EMBEDDING_MODEL_NAME in the project-root .env.", 503)
        inventory = (await self.request("embedding", "GET", "/api/tags", timeout=8)).get("models")
        if isinstance(inventory, list):
            for entry in inventory:
                if isinstance(entry, dict) and entry.get("name") == self.model and isinstance(entry.get("digest"), str) and entry["digest"]:
                    metadata = await self.request("embedding", "POST", "/api/show", timeout=5, json={"model": self.model})
                    try:
                        allowed = "embedding" in ollama_roles(self.model, metadata or {})
                    except ModelError as error:
                        raise DocumentError("embedding_capabilities", str(error), error.status) from None
                    if not allowed:
                        raise DocumentError("embedding_model_role", "EMBEDDING_MODEL_NAME must name an installed Ollama embedding model, not a chat model or reranker.", 422)
                    return ModelIdentity(name=self.model, digest=entry["digest"])
        raise DocumentError("embedding_model_missing", "The configured embedding tag is not installed. Check `ollama list`.", 503)

    async def embed(self, texts: Sequence[str], *, timeout: float = 120) -> list[list[float]]:
        vectors = []
        dimension = None
        for offset in range(0, len(texts), BATCH):
            batch = list(texts[offset:offset + BATCH])
            result = (await self.request("embedding", "POST", "/api/embed", timeout=timeout, json={
                "model": self.model, "input": batch, "truncate": False,
            })).get("embeddings")
            if not isinstance(result, list) or len(result) != len(batch):
                raise DocumentError("embedding_shape", "Ollama returned the wrong number of embeddings.", 503)
            for vector in result:
                if (not isinstance(vector, list) or not vector or (dimension and len(vector) != dimension)
                        or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in vector)):
                    raise DocumentError("embedding_shape", "Ollama returned incompatible embedding dimensions or values.", 503)
                dimension = len(vector)
                vectors.append(vector)
        return vectors

    async def ensure_collection(self, collection: str, dimension: int) -> None:
        route = f"/collections/{collection}"
        current = await self.request("qdrant", "GET", route, missing=True)
        if current is None:
            await self.request("qdrant", "PUT", route, json={"vectors": {"size": dimension, "distance": "Cosine"}})
            return
        try:
            vectors = current["result"]["config"]["params"]["vectors"]
            if vectors["size"] == dimension and vectors["distance"] == "Cosine":
                return
        except (KeyError, TypeError):
            pass
        raise DocumentError("index_dimension", "The Qdrant collection has an incompatible vector schema.", 503)

    async def stage(self, collection: str, index_id: UUID, vectors: list[tuple[UUID, list[float]]]) -> None:
        for offset in range(0, len(vectors), BATCH):
            points = [{"id": str(chunk_id), "vector": vector,
                       "payload": {"scope": "local", "index_id": str(index_id)}}
                      for chunk_id, vector in vectors[offset:offset + BATCH]]
            await self.request("qdrant", "PUT", f"/collections/{collection}/points?wait=true", json={"points": points})

    async def count(self, collection: str, indexes: Sequence[UUID], *, missing: bool = False) -> int:
        result = await self.request("qdrant", "POST", f"/collections/{collection}/points/count",
                                    missing=missing, json={"filter": index_filter(indexes), "exact": True})
        if result is None:
            return 0
        payload = result.get("result")
        total = payload.get("count") if isinstance(payload, dict) else None
        if type(total) is not int or total < 0:
            raise DocumentError("index_response", "Qdrant returned an invalid point count.", 503)
        return total

    async def verify(self, collection: str, index_id: UUID, count: int, *, missing: bool = False) -> None:
        if await self.count(collection, [index_id], missing=missing) != count:
            raise DocumentError("index_verification", "Qdrant did not confirm the expected number of staged vectors.", 503)

    async def dense(self, collection: str, indexes: list[UUID], vector: list[float], limit: int) -> list[tuple[UUID, float]]:
        result = await self.request("qdrant", "POST", f"/collections/{collection}/points/query", json={
            "query": vector, "filter": index_filter(indexes), "limit": limit, "with_payload": False, "with_vector": False,
            "params": {"exact": True},
        })
        try:
            return [(UUID(point["id"]), float(point["score"])) for point in result["result"]["points"]]
        except (KeyError, TypeError, ValueError):
            raise DocumentError("index_response", "Qdrant returned invalid search results.", 503) from None

    async def remove(self, collection: str, index_id: UUID) -> None:
        await self.request("qdrant", "POST", f"/collections/{collection}/points/delete?wait=true", missing=True,
                           json={"filter": index_filter([index_id])})