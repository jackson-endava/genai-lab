import json
import re
from collections.abc import Mapping

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from packages.documents.files import DocumentError
from packages.inference.config import ConfigurationError, checked_url
from packages.retrieval.contracts import RerankerInfo


class PassageScore(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    index: StrictInt
    relevance_score: float


class RerankResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    model: str
    results: list[PassageScore] = Field(max_length=48)


class HttpReranker:
    configured = True

    def __init__(self, environment: Mapping[str, str]):
        self.name = (environment.get("RERANKER_MODEL_NAME") or "").strip()
        self.base_url = (environment.get("RERANKER_API_BASE_URL") or "").strip()
        self.digest = (environment.get("RERANKER_MODEL_REVISION") or "").strip()

    def configuration(self) -> tuple[str, str]:
        if not self.name:
            raise DocumentError("reranker_configuration", "Set RERANKER_MODEL_NAME to the local rerank server's model ID.", 503)
        if not re.fullmatch(r"sha256:[0-9a-f]{64}", self.digest):
            raise DocumentError("reranker_configuration", "Set RERANKER_MODEL_REVISION to sha256:<local weights checksum>.", 503)
        try:
            base_url = checked_url(self.base_url, "RERANKER_API_BASE_URL", local=True)
        except ConfigurationError as error:
            raise DocumentError("reranker_configuration", str(error), 503) from None
        return base_url, f"http-rerank-v1:{self.digest}"

    def request(self, path: str, *, body: dict | None = None, timeout: float = 5) -> dict:
        base_url, _ = self.configuration()
        try:
            with httpx.Client(base_url=base_url, trust_env=False, timeout=httpx.Timeout(timeout, connect=3)) as client:
                with client.stream("GET" if body is None else "POST", path, json=body) as response:
                    response.raise_for_status()
                    raw = bytearray()
                    for chunk in response.iter_bytes():
                        if len(raw) + len(chunk) > 256 * 1024:
                            raise DocumentError("reranker_response", "The local rerank response exceeded the size limit.", 503)
                        raw.extend(chunk)
                    data = json.loads(raw)
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            if path == "/v1/rerank" and status in {404, 405, 501}:
                raise DocumentError("reranker_endpoint", "The local server does not expose POST /v1/rerank. Start a rerank-capable server, not Ollama's chat or embedding API.", 503) from None
            raise DocumentError("reranker_unavailable", f"The local rerank server returned HTTP {status}. Check its model and settings.", 503) from None
        except httpx.RequestError:
            raise DocumentError("reranker_unavailable", "Cannot reach the local rerank server. Check RERANKER_API_BASE_URL and server readiness.", 503) from None
        except ValueError:
            data = None
        if not isinstance(data, dict):
            raise DocumentError("reranker_response", "The local rerank server returned invalid JSON.", 503)
        return data

    def identify(self) -> str:
        _, revision = self.configuration()
        models = self.request("/v1/models").get("data")
        if not isinstance(models, list) or not any(isinstance(model, dict) and model.get("id") == self.name for model in models):
            raise DocumentError("unknown_reranker", "RERANKER_MODEL_NAME is not listed by the local server at GET /v1/models.", 503)
        return revision

    def check(self) -> None:
        self.score("What is a vector index?", ["A vector index stores embeddings for similarity search."], timeout=10)

    def status(self) -> RerankerInfo:
        try:
            return RerankerInfo(name=self.name, backend="http", available=True, enabled=True, loaded=False, revision=self.identify())
        except DocumentError as error:
            return RerankerInfo(name=self.name, backend="http", available=False, enabled=True, loaded=False, error=str(error))

    def catalog(self) -> tuple[RerankerInfo, list[RerankerInfo]]:
        current = self.status()
        return current, [current] if current.available else []

    def set_loaded(self, name: str, loaded: bool) -> None:
        raise DocumentError("reranker_external_lifecycle", "Start or stop this model in the local rerank server, not in Models.", 409)

    def score(self, query: str, passages: list[str], *, expected_name: str | None = None, timeout: float = 60) -> tuple[list[float], str]:
        if expected_name is not None and expected_name != self.name:
            raise DocumentError("reranker_changed", "The active reranker changed during search. Retry the request.", 409)
        revision = self.identify()
        data = self.request("/v1/rerank", body={"model": self.name, "query": query, "documents": passages, "top_n": len(passages)}, timeout=timeout)
        try:
            result = RerankResponse.model_validate(data)
        except ValidationError:
            raise DocumentError("reranker_response", "The local rerank server returned invalid scores.", 503) from None
        if result.model != self.name:
            raise DocumentError("reranker_changed", "The local rerank server returned a different model. Check its configured model ID.", 409)
        scores = sorted((entry.index, entry.relevance_score) for entry in result.results)
        if [index for index, _ in scores] != list(range(len(passages))):
            raise DocumentError("reranker_response", "The local rerank server must return one score for every passage index.", 503)
        return [score for _, score in scores], revision