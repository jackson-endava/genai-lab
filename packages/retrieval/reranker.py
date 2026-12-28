import asyncio
import math
import re
from collections.abc import Mapping
from pathlib import Path
from shutil import which

from packages.documents.files import DocumentError
from packages.inference.config import ConfigurationError, Selection, checked_url
from packages.inference.runtime import ModelError, ModelInfo, ModelRuntime, ollama_roles
from packages.retrieval.contracts import RerankerInfo
from packages.retrieval.reranker_http import EncoderServer


BLOB = re.compile(r"sha256-[0-9a-f]{64}")
QWEN_RERANKER = re.compile(r"(?:^|[^a-z0-9])qwen3[-_ ]reranker(?:$|[^a-z0-9])", re.IGNORECASE)
QWEN_REVISION = "qwen3-logprobs-v1:"
PROBE_QUERY = "What does a vector index store?"
PROBE_PASSAGES = ["A vector index stores embeddings for similarity search."]


def qwen_probabilities(result: dict) -> float:
    tokens = result.get("logprobs")
    token = tokens[0] if isinstance(tokens, list) and len(tokens) == 1 else None
    alternatives = token.get("top_logprobs") if isinstance(token, dict) else None
    scores = {}
    if isinstance(alternatives, list):
        for item in alternatives:
            if not isinstance(item, dict) or item.get("token") not in ("yes", "no"):
                continue
            score = item.get("logprob")
            if type(score) in (float, int) and math.isfinite(score):
                scores[item["token"]] = score
    if scores.keys() != {"yes", "no"}:
        raise DocumentError("reranker_logprobs", "Ollama did not return both Qwen3 rerank token probabilities (yes and no). Check the Ollama version and model tag.", 503)
    normalizer = max(scores.values())
    positive = math.exp(scores["yes"] - normalizer)
    return positive / (positive + math.exp(scores["no"] - normalizer))


def qwen_prompt(query: str, passage: str) -> str:
    query = query.replace("<|", "< |")
    passage = passage.replace("<|", "< |")
    return ('<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. '
            'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
            '<Instruct>: Given a web search query, retrieve relevant passages that answer the query\n'
            f'<Query>: {query}\n<Document>: {passage}<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n')


def pulled_blob(metadata: dict) -> Path | None:
    modelfile = metadata.get("modelfile")
    if not isinstance(modelfile, str) or metadata.get("remote_host") or metadata.get("remote_model"):
        return None
    lines = modelfile.splitlines()
    if any(line.startswith("ADAPTER ") for line in lines):
        return None
    reference = next((line[5:].strip() for line in lines if line.startswith("FROM ")), "")
    path = Path(reference)
    return path if path.is_absolute() and path.parent.name == "blobs" and BLOB.fullmatch(path.name) else None


class OllamaReranker:
    def __init__(self, environment: Mapping[str, str]):
        self.name = (environment.get("RERANKER_MODEL_NAME") or "").strip()
        self.lock = asyncio.Lock()
        self.server: EncoderServer | None = None
        self.runtime: ModelRuntime | None = None
        self.error = ""
        roots = [Path.home() / ".ollama/models", Path("/usr/share/ollama/.ollama/models")]
        if home := environment.get("OLLAMA_MODELS"):
            roots.append(Path(home).expanduser())
        self.blob_roots = [root.resolve() / "blobs" for root in roots]
        try:
            endpoint = checked_url((environment.get("LOCAL_MODEL_BASE_URL") or "http://127.0.0.1:11434").strip(), "LOCAL_MODEL_BASE_URL", local=True)
            self.runtime = ModelRuntime(Selection("local", "", endpoint))
        except ConfigurationError as error:
            self.error = str(error)

    def ollama(self) -> ModelRuntime:
        if self.runtime is None:
            raise DocumentError("reranker_configuration", self.error, 503)
        return self.runtime

    def weights(self, path: Path) -> Path:
        if path.parent in self.blob_roots:
            try:
                if path.is_file() and path.resolve(strict=True) == path:
                    with path.open("rb") as blob:
                        if blob.read(4) == b"GGUF":
                            return path
            except (OSError, RuntimeError, ValueError):
                pass
        raise DocumentError("reranker_weights", "The pulled GGUF is not readable in Ollama's model directory. Use a user-readable Ollama store and set the same OLLAMA_MODELS for Ollama and the lab.", 503)

    def describe(self, model: ModelInfo, metadata: dict) -> tuple[RerankerInfo, Path | None]:
        if "reranker" not in ollama_roles(model.name, metadata):
            raise DocumentError("unknown_reranker", "Choose an installed Ollama reranker tag in Models.", 422)
        info = metadata.get("model_info")
        model_name = info.get("general.name") if isinstance(info, dict) else ""
        tag = model.name.rsplit("/", 1)[-1].partition(":")[0]
        is_qwen = bool(QWEN_RERANKER.search(tag) or (isinstance(model_name, str) and QWEN_RERANKER.search(model_name)))
        backend = "ollama" if is_qwen else "llama_cpp"
        revision = (QWEN_REVISION if is_qwen else "ollama-gguf-rank-v1:") + model.version if model.version else None
        active = model.name == self.name
        loaded = model.loaded if is_qwen else bool(self.server and self.server.running and self.server.name == model.name and self.server.revision == revision)
        path = None
        error = None
        blob = pulled_blob(metadata)
        if not revision:
            error = "Ollama did not report a revision for this tag. Check `ollama list`."
        elif blob is None:
            error = "Choose an Ollama-pulled reranker with a local GGUF, not a cloud model or an adapter."
        elif not is_qwen:
            try:
                path = self.weights(blob)
                if not which("llama-server"):
                    error = "Put a reranking-capable llama-server on PATH to use this Ollama-pulled model."
            except DocumentError as issue:
                error = str(issue)
        return RerankerInfo(name=model.name, backend=backend, available=error is None, enabled=active, loaded=bool(loaded),
                            revision=revision, quantization=model.quantization, placement=(model.placement if is_qwen else "CPU" if loaded else None),
                            error=error), path

    async def resolve(self, name: str, *, verify_revision: bool = False) -> tuple[RerankerInfo, Path | None]:
        runtime = self.ollama()
        try:
            item = (await runtime.installed()).get(name)
            if item is None:
                raise DocumentError("unknown_reranker", "The selected reranker tag is not installed. Use `ollama pull` or choose an installed tag in Models.", 422)
            metadata = await runtime.request_json("POST", "api/show", json={"model": name})
            model, = await runtime.describe({name: item})
            if verify_revision and await runtime.installed_digest(name) != model.version:
                raise DocumentError("reranker_changed", "The Ollama reranker tag changed during discovery. Retry the request.", 409)
            return self.describe(model, metadata)
        except ModelError as error:
            raise DocumentError("reranker_ollama", str(error), error.status) from None

    async def status(self) -> RerankerInfo:
        name = self.name
        if name:
            try:
                info, _ = await self.resolve(name)
                return info
            except DocumentError as error:
                return RerankerInfo(name=name, available=False, enabled=True, loaded=False, error=str(error))
        return RerankerInfo(name="", available=False, enabled=False, loaded=False, error=self.error or None)

    async def check(self) -> None:
        current = await self.status()
        if not current.available:
            raise DocumentError("reranker_unavailable", current.error or "Choose an installed reranker in Models or set RERANKER_MODEL_NAME.", 503)

    async def catalog(self) -> tuple[RerankerInfo, list[RerankerInfo]]:
        models = []
        try:
            runtime = self.ollama()
            for model in await runtime.describe(await runtime.installed()):
                try:
                    metadata = await runtime.request_json("POST", "api/show", json={"model": model.name})
                    if "reranker" in ollama_roles(model.name, metadata):
                        info, _ = self.describe(model, metadata)
                        models.append(info)
                except ModelError:
                    continue
        except (DocumentError, ModelError) as error:
            return RerankerInfo(name=self.name, available=False, enabled=bool(self.name), loaded=False, error=str(error)), []
        current = next((model for model in models if model.enabled), None)
        return (current if current is not None else await self.status()), models

    async def score_qwen(self, name: str, query: str, passages: list[str]) -> list[float]:
        async def batch() -> list[float]:
            scores = []
            for passage in passages:
                result = await self.ollama().request_json("POST", "api/generate", timeout=60, json={
                    "model": name, "prompt": qwen_prompt(query, passage), "raw": True, "stream": False,
                    "keep_alive": "5m", "logprobs": True, "top_logprobs": 20,
                    "options": {"num_predict": 1, "temperature": 1, "top_k": 0, "top_p": 1, "min_p": 0, "repeat_penalty": 1},
                })
                scores.append(qwen_probabilities(result))
            return scores

        try:
            return await asyncio.wait_for(batch(), timeout=120)
        except ModelError as error:
            raise DocumentError("reranker_ollama", str(error), error.status) from None
        except asyncio.TimeoutError:
            raise DocumentError("reranker_timeout", "Ollama reranking timed out. Use fewer candidates or a faster model.", 503) from None

    async def open_encoder(self, info: RerankerInfo, path: Path | None) -> EncoderServer:
        if self.server and self.server.running and self.server.name == info.name and self.server.revision == info.revision:
            return self.server
        executable = which("llama-server")
        if not executable or path is None or info.revision is None:
            raise DocumentError("reranker_unavailable", info.error or "The installed GGUF reranker is not ready to load.", 503)
        server = await EncoderServer.start(executable, path, info.name, info.revision)
        keep = False
        try:
            await server.score(PROBE_QUERY, PROBE_PASSAGES)
            await self.close_encoder()
            self.server = server
            keep = True
            return server
        finally:
            if not keep:
                await server.close()

    async def close_encoder(self) -> None:
        server, self.server = self.server, None
        if server is not None:
            await server.close()

    async def set_loaded(self, name: str, loaded: bool) -> None:
        async with self.lock:
            if not loaded and self.server and self.server.name == name:
                await self.close_encoder()
                return
            info, path = await self.resolve(name, verify_revision=loaded)
            if not loaded:
                if info.backend == "ollama":
                    await self.ollama().set_loaded(name, False)
                return
            if not info.available:
                raise DocumentError("reranker_unavailable", info.error or "The selected reranker is unavailable.", 503)
            if info.backend == "ollama":
                await self.score_qwen(name, PROBE_QUERY, PROBE_PASSAGES)
                await self.close_encoder()
            else:
                await self.open_encoder(info, path)
            self.name = name

    async def score(self, query: str, passages: list[str], *, expected_name: str | None = None) -> tuple[list[float], str]:
        async with self.lock:
            if expected_name is not None and expected_name != self.name:
                raise DocumentError("reranker_changed", "The active reranker changed during search. Retry the request.", 409)
            info, path = await self.resolve(self.name, verify_revision=True)
            if not info.available or info.revision is None:
                raise DocumentError("reranker_unavailable", info.error or "The selected reranker is unavailable.", 503)
            if info.backend == "ollama":
                scores = await self.score_qwen(info.name, query, passages)
                try:
                    current_digest = await self.ollama().installed_digest(info.name)
                except ModelError as error:
                    raise DocumentError("reranker_ollama", str(error), error.status) from None
                if current_digest != info.revision.removeprefix(QWEN_REVISION):
                    raise DocumentError("reranker_changed", "The Ollama reranker tag changed during search. Retry the request.", 409)
            else:
                server = await self.open_encoder(info, path)
                scores = await server.score(query, passages)
            return scores, info.revision

    async def close(self) -> None:
        async with self.lock:
            await self.close_encoder()
            if self.runtime is not None:
                await self.runtime.close()