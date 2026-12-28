import json
import re
from collections.abc import AsyncIterator
from dataclasses import dataclass
from math import isfinite
from typing import Literal
from uuid import UUID

import httpx
from pydantic import BaseModel

from packages.core.chat import DEFAULT_OUTPUT_TOKENS, MAX_OUTPUT_TOKENS, ChatRequest, Usage
from packages.inference.config import Selection


OllamaRole = Literal["chat", "embedding", "reranker"]
RERANKER_NAME = re.compile(r"(?:^|[^a-z0-9])rerank(?:er|ing)?(?:$|[^a-z0-9])", re.IGNORECASE)
ERROR_BODY_LIMIT = 8192
HTTP_FAILURE_HINTS = {
    400: "Check the input length and model settings.",
    401: "Check the model provider credentials.",
    403: "Check that the configured account can use this model.",
    404: "Check that the model is installed or that the configured model name and API endpoint are correct.",
    408: "The provider timed out. Retry or reduce the input and output budget.",
    413: "The input is too large. Shorten the prompt or use fewer source passages.",
    422: "The provider rejected the inputs or sampling settings.",
    429: "The provider rate limit or quota was reached. Check the quota or retry later.",
    503: "The provider is unavailable. Check the runtime and retry.",
    504: "The provider timed out. Retry or reduce the input and output budget.",
}


class ModelError(RuntimeError):
    def __init__(self, code: str, message: str, status: int = 503):
        super().__init__(message)
        self.code = code
        self.status = status


class ModelInfo(BaseModel):
    name: str
    version: str | None = None
    quantization: str | None = None
    default_max_tokens: int | None = None
    min_output_tokens: int = 1
    max_output_tokens: int | None = None
    max_grounded_output_tokens: int | None = None
    min_temperature: float = 0
    max_temperature: float = 2
    default_temperature: float = 0.3
    loaded: bool | None = None
    placement: Literal["CPU", "GPU", "CPU + GPU"] | None = None
    label: str | None = None
    artifact_id: UUID | None = None

    def generation_budget(self, requested: int | None, *, fallback: int = DEFAULT_OUTPUT_TOKENS,
                          fallback_maximum: int = 2048, grounded: bool = False) -> int:
        minimum = self.min_output_tokens
        ceiling = (self.max_grounded_output_tokens if grounded else None) or self.max_output_tokens
        maximum = ceiling or max(self.default_max_tokens or 0, fallback_maximum, minimum)
        if requested is None:
            return min(max(self.default_max_tokens or fallback, minimum), maximum)
        if not minimum <= requested <= maximum:
            raise ModelError("output_token_limit", f"Max tokens must be between {minimum} and {maximum} for the selected model.", 422)
        return requested

    def generation_temperature(self, requested: float | None, *, deterministic: bool = False) -> float:
        if requested is None:
            return self.min_temperature if deterministic else self.default_temperature
        if not self.min_temperature <= requested <= self.max_temperature:
            raise ModelError("temperature_limit", f"Temperature must be between {self.min_temperature:g} and {self.max_temperature:g} for the selected model.", 422)
        return requested


@dataclass(frozen=True)
class Chunk:
    text: str = ""
    finished: bool = False
    usage: Usage | None = None
    finish_reason: Literal["stop", "length"] | None = None


def known_finish_reason(value: object) -> Literal["stop", "length"] | None:
    if value == "stop":
        return "stop"
    if value == "length":
        return "length"
    return None


def optional_text(value: object) -> str | None:
    return value if isinstance(value, str) and value else None


def count(value: object) -> int | None:
    return value if type(value) is int and value >= 0 else None


def token_count(value: object) -> int | None:
    amount = count(value)
    return amount if amount and amount <= MAX_OUTPUT_TOKENS else None


def output_limit(metadata: dict) -> int | None:
    return token_count(metadata.get("max_output_tokens")) or token_count(metadata.get("max_completion_tokens"))


def output_minimum(*metadata: dict, ceiling: int | None) -> int:
    for entry in metadata:
        minimum = token_count(entry.get("min_output_tokens")) or token_count(entry.get("min_completion_tokens"))
        if minimum is not None and (ceiling is None or minimum <= ceiling):
            return minimum
    return 1


def temperature_value(value: object) -> float | None:
    if type(value) not in (int, float, str):
        return None
    try:
        number = float(value)
    except (ValueError, OverflowError):
        return None
    return number if isfinite(number) and number >= 0 else None


def temperature_limits(*metadata: dict) -> dict[str, float]:
    limits: dict[str, float] = {}
    for entry in metadata:
        setting = entry.get("temperature")
        interval = setting if isinstance(setting, dict) else {}
        for field, alternate, value in (
            ("min_temperature", "temperature_min", interval.get("min")),
            ("max_temperature", "temperature_max", interval.get("max")),
            ("default_temperature", "temperature_default", interval.get("default") if interval else setting),
        ):
            for raw in (entry.get(field), entry.get(alternate), value):
                if (number := temperature_value(raw)) is not None:
                    limits.setdefault(field, number)
                    break
    minimum = limits.get("min_temperature", 0.0)
    maximum = limits.get("max_temperature", max(2.0, minimum))
    if minimum > maximum:
        minimum, maximum = 0.0, 2.0
    default = min(max(limits.get("default_temperature", 0.3), minimum), maximum)
    return dict(min_temperature=minimum, max_temperature=maximum, default_temperature=default)


def ollama_sampling(info: dict) -> dict:
    metadata = info.get("model_info")
    metadata = metadata if isinstance(metadata, dict) else {}
    parameters: dict[str, str] = {}
    if isinstance(text := info.get("parameters"), str):
        for line in text.splitlines():
            fields = line.split()
            if len(fields) == 2 and fields[0] in {"temperature", "num_predict", "num_ctx"}:
                parameters[fields[0]] = fields[1]

    def token_parameter(name: str) -> int | None:
        value = parameters.get(name, "")
        return token_count(int(value)) if len(value) <= 10 and value.isascii() and value.isdecimal() else None

    architecture = metadata.get("general.architecture")
    ceiling = min((limit for limit in (output_limit(info), output_limit(metadata), token_parameter("num_ctx"),
                                        token_count(metadata.get(f"{architecture}.context_length"))) if limit), default=None)
    configured = token_parameter("num_predict")
    default = min(configured, ceiling) if configured and ceiling else configured or ceiling
    minimum = output_minimum(info, metadata, ceiling=ceiling)
    return dict(default_max_tokens=max(default, minimum) if default is not None else None,
                min_output_tokens=minimum, max_output_tokens=ceiling,
                **temperature_limits(info, metadata, parameters))


def placement(entry: dict) -> Literal["CPU", "GPU", "CPU + GPU"] | None:
    size, vram = count(entry.get("size")), count(entry.get("size_vram"))
    if not size or vram is None:
        return None
    if not vram:
        return "CPU"
    return "GPU" if vram >= size else "CPU + GPU"


def provider_failure(payload: object, *, status: int | None = None) -> ModelError:
    error = payload.get("error") if isinstance(payload, dict) else None
    code = error.get("code") if isinstance(error, dict) else None
    message = error.get("message") if isinstance(error, dict) else error
    detail = message[:512].casefold() if isinstance(message, str) else ""
    if code == "context_length_exceeded" or any(text in detail for text in ("context length", "context window")):
        hint = "The input or requested output exceeds the model context. Shorten the prompt, use fewer passages, or lower Max tokens."
    elif any(text in detail for text in ("out of memory", "not enough memory", "requires more system memory")):
        hint = "The runtime ran out of memory. Unload unused models or select a smaller model."
    elif code == "model_not_found" or ("model" in detail and "not found" in detail):
        hint = HTTP_FAILURE_HINTS[404]
    elif code in ("insufficient_quota", "rate_limit_exceeded"):
        hint = HTTP_FAILURE_HINTS[429]
    elif code == "unsupported_parameter" or ("temperature" in detail and "not supported" in detail):
        hint = "The model does not support one of the requested settings. Check the sampling options."
    else:
        hint = HTTP_FAILURE_HINTS.get(status, "Check the model runtime logs for details.")
    if status is None:
        return ModelError("provider_response", f"The model provider reported an error. {hint}")
    return ModelError("provider_http", f"The model provider returned HTTP {status}. {hint}")


def provider_http_failure(status: int, body: bytes) -> ModelError:
    payload = None
    if body and len(body) <= ERROR_BODY_LIMIT:
        try:
            payload = json.loads(body)
        except (ValueError, RecursionError):
            pass
    return provider_failure(payload, status=status)


def object_data(value: object) -> dict:
    if not isinstance(value, dict):
        raise ModelError("provider_response", "The selected model provider returned an invalid response.")
    if "error" in value:
        raise provider_failure(value)
    return value


def entries(value: object) -> list[dict]:
    if not isinstance(value, list):
        raise ModelError("provider_response", "The selected model provider returned an invalid model list.")
    return [entry for entry in value if isinstance(entry, dict)]


def ollama_roles(name: str, info: dict) -> set[OllamaRole]:
    capabilities = info.get("capabilities")
    if not isinstance(capabilities, list):
        raise ModelError("ollama_capabilities", "Ollama did not report model capabilities. Update Ollama to discover models by role.")
    metadata = info.get("model_info")
    metadata = metadata if isinstance(metadata, dict) else {}
    architecture = metadata.get("general.architecture")
    tag = name.rsplit("/", 1)[-1].partition(":")[0]
    if (any(capability in capabilities for capability in ("rerank", "reranker", "reranking"))
            or metadata.get(f"{architecture}.pooling_type") == 4
            or RERANKER_NAME.search(tag) or RERANKER_NAME.search(optional_text(metadata.get("general.name")) or "")):
        return {"reranker"}
    roles: set[OllamaRole] = set()
    if "completion" in capabilities:
        roles.add("chat")
    if "embedding" in capabilities:
        roles.add("embedding")
    return roles


async def sse_data(response: httpx.Response) -> AsyncIterator[str]:
    fields: list[str] = []
    async for line in response.aiter_lines():
        if not line and fields:
            yield "\n".join(fields)
            fields.clear()
        elif line.startswith("data:"):
            fields.append(line.removeprefix("data:").removeprefix(" "))


class ModelRuntime:
    def __init__(self, selection: Selection, *, cpu: bool = False, transport=None):
        self.selection = selection
        self.options = {"num_gpu": 0} if cpu else {}
        self.client = httpx.AsyncClient(
            base_url=selection.base_url,
            headers={"Authorization": f"Bearer {selection.api_key}"} if selection.provider == "api" else {},
            timeout=httpx.Timeout(120, connect=3),
            follow_redirects=False,
            trust_env=False,
            transport=transport,
        )

    @property
    def local(self) -> bool:
        return self.selection.provider == "local"

    async def close(self) -> None:
        await self.client.aclose()

    async def request_json(self, method: str, path: str, *, timeout: float = 5, **kwargs) -> dict:
        try:
            response = await self.client.request(method, path, timeout=timeout, **kwargs)
            response.raise_for_status()
            return object_data(response.json())
        except httpx.HTTPStatusError as error:
            raise provider_http_failure(error.response.status_code, error.response.content) from None
        except httpx.TimeoutException:
            raise ModelError("provider_unreachable", "The model provider timed out. Check the runtime and retry.") from None
        except httpx.RequestError:
            raise ModelError("provider_unreachable", "The model provider is unreachable. Check that the configured service is running.") from None
        except (ValueError, httpx.InvalidURL):
            raise ModelError("provider_response", "The selected model provider returned an invalid response.") from None

    async def capabilities(self, name: str) -> list:
        info = await self.request_json("POST", "api/show", json={"model": name})
        capabilities = info.get("capabilities")
        if not isinstance(capabilities, list):
            raise ModelError("ollama_capabilities", "Ollama did not report model capabilities. Update Ollama to discover models by role.")
        return capabilities

    async def roles(self, name: str) -> set[OllamaRole]:
        return ollama_roles(name, await self.request_json("POST", "api/show", json={"model": name}))

    async def require_completion(self, name: str, *, configured: bool = False) -> dict:
        info = await self.request_json("POST", "api/show", json={"model": name})
        if "chat" not in ollama_roles(name, info):
            if configured:
                raise ModelError("model_not_chat_capable", "LOCAL_MODEL_NAME must name an Ollama chat model, not an embedding model or reranker.")
            raise ModelError("model_not_chat_capable", "This Ollama model does not support chat. Choose a chat model from the model picker.", 422)
        return info

    async def installed(self) -> dict[str, dict]:
        models = entries((await self.request_json("GET", "api/tags")).get("models"))
        return {name: item for item in models if (name := optional_text(item.get("name")))}

    async def installed_digest(self, name: str) -> str | None:
        return optional_text((await self.installed()).get(name, {}).get("digest"))

    async def describe(self, installed: dict[str, dict], *, completion_info: dict[str, dict] | None = None) -> list[ModelInfo]:
        if not installed:
            return []
        running = None
        try:
            active = entries((await self.request_json("GET", "api/ps", timeout=3)).get("models"))
            running = {item.get("name"): item for item in active if isinstance(item.get("name"), str)}
        except ModelError:
            pass
        inventory = []
        for model_name, item in installed.items():
            details = item.get("details")
            active_model = running.get(model_name) if running is not None else None
            sampling = ollama_sampling(completion_info[model_name]) if completion_info and model_name in completion_info else {}
            inventory.append(ModelInfo(
                name=model_name,
                version=optional_text(item.get("digest")),
                quantization=optional_text(details.get("quantization_level")) if isinstance(details, dict) else None,
                loaded=active_model is not None if running is not None else None,
                placement=placement(active_model) if active_model else None,
                **sampling,
            ))
        return sorted(inventory, key=lambda model: model.name)

    async def available(self, role: OllamaRole) -> list[ModelInfo]:
        installed = await self.installed()
        matching = {}
        completion_info = {}
        for name, item in installed.items():
            info = await self.request_json("POST", "api/show", json={"model": name})
            if role in ollama_roles(name, info):
                matching[name] = item
                if role == "chat":
                    completion_info[name] = info
        return await self.describe(matching, completion_info=completion_info)

    async def discover(self, *, requested: str | None = None) -> list[ModelInfo]:
        name = self.selection.model
        if not self.local:
            models = entries((await self.request_json("GET", "models")).get("data"))
            selected = next((item for item in models if item.get("id") == name), None)
            if selected is None:
                raise ModelError("model_unavailable", "The configured API model is not in the provider's model list.")
            top_provider = selected.get("top_provider")
            top_provider = top_provider if isinstance(top_provider, dict) else {}
            limit = output_limit(selected) or output_limit(top_provider)
            defaults = selected.get("default_parameters")
            defaults = defaults if isinstance(defaults, dict) else {}
            return [ModelInfo(name=name, default_max_tokens=limit, min_output_tokens=output_minimum(selected, top_provider, ceiling=limit),
                              max_output_tokens=limit, **temperature_limits(selected, top_provider, defaults))]

        installed = await self.installed()
        if name not in installed:
            raise ModelError("model_unavailable", "The configured Ollama tag is not installed. Check `ollama list`.")
        configured = await self.require_completion(name, configured=True)
        chat_models = {}
        completion_info = {}
        for model_name, item in installed.items():
            if requested is not None and model_name != requested:
                continue
            if model_name != name:
                try:
                    info = await self.require_completion(model_name)
                except ModelError:
                    if requested is not None:
                        raise
                    continue
            else:
                info = configured
            chat_models[model_name] = item
            completion_info[model_name] = info
        return await self.describe(chat_models, completion_info=completion_info)

    async def resolve_model(self, requested: str | None) -> ModelInfo:
        name = requested or self.selection.model
        for model in await self.discover(requested=name):
            if model.name == name:
                return model
        raise ModelError("unknown_model", "Choose a model from the selected provider's model list.", 422)

    async def set_loaded(self, model: str, loaded: bool, *, role: OllamaRole = "chat") -> None:
        if not self.local:
            raise ModelError("unsupported_operation", "Model loading and unloading is only available for Ollama.", 409)
        if role == "embedding":
            result = await self.request_json("POST", "api/embed", timeout=120, json={
                "model": model, "input": ["Local embedding readiness"] if loaded else [],
                "keep_alive": "5m" if loaded else 0, "options": self.options,
            })
            vectors = result.get("embeddings")
            if not isinstance(vectors, list) or bool(vectors) != loaded:
                raise ModelError("model_lifecycle", "Ollama did not confirm the requested embedding model operation.")
            return
        result = await self.request_json("POST", "api/generate", timeout=120, json={
            "model": model, "stream": False, "keep_alive": "5m" if loaded else 0, "options": self.options,
        })
        if result.get("done") is not True:
            raise ModelError("model_lifecycle", "Ollama did not confirm the requested model operation.")

    async def stream(self, request: ChatRequest, model: str, *, system: str = "", response_schema: dict | None = None,
                     seed: int | None = None) -> AsyncIterator[Chunk]:
        messages = [message.model_dump() for message in request.messages]
        if system:
            messages.insert(0, {"role": "system", "content": system})
        payload = {"model": model, "messages": messages, "stream": True}
        if self.local:
            path = "api/chat"
            payload.update(options={**self.options, "temperature": request.temperature, "num_predict": request.max_tokens})
            if seed is not None:
                payload["options"]["seed"] = seed
            if response_schema is not None:
                payload["format"] = response_schema
        else:
            path = "chat/completions"
            payload.update(temperature=request.temperature, max_tokens=request.max_tokens, stream_options={"include_usage": True})

        try:
            async with self.client.stream("POST", path, json=payload) as response:
                if not response.is_success:
                    async for body in response.aiter_bytes(chunk_size=ERROR_BODY_LIMIT):
                        raise provider_http_failure(response.status_code, body)
                    raise provider_http_failure(response.status_code, b"")
                chunks = self.ollama_chunks(response) if self.local else self.api_chunks(response)
                async for chunk in chunks:
                    yield chunk
                    if chunk.finished:
                        return
        except httpx.TimeoutException:
            raise ModelError("provider_stream", "Model generation timed out. Retry with a shorter input, fewer passages, or a smaller output budget.") from None
        except httpx.ConnectError:
            raise ModelError("provider_unreachable", "The model provider is unreachable. Check that the configured service is running.") from None
        except httpx.RequestError:
            raise ModelError("provider_stream", "The model stream disconnected before it finished. Check the runtime and retry.") from None
        except (ValueError, httpx.InvalidURL):
            raise ModelError("provider_response", "The selected model provider returned an invalid stream.") from None
        raise ModelError("provider_stream", "The model stream ended without a completion marker.")

    async def ollama_chunks(self, response: httpx.Response) -> AsyncIterator[Chunk]:
        async for line in response.aiter_lines():
            if not line:
                continue
            event = object_data(json.loads(line))
            message = event.get("message")
            text = optional_text(message.get("content")) if isinstance(message, dict) else None
            finished = event.get("done") is True
            if text or finished:
                usage = Usage(input_tokens=count(event.get("prompt_eval_count")), output_tokens=count(event.get("eval_count")))
                yield Chunk(text or "", finished, usage if finished else None,
                            known_finish_reason(event.get("done_reason")) if finished else None)

    async def api_chunks(self, response: httpx.Response) -> AsyncIterator[Chunk]:
        usage = None
        finish_reason = None
        async for data in sse_data(response):
            if data == "[DONE]":
                yield Chunk(finished=True, usage=usage, finish_reason=finish_reason)
                return
            event = object_data(json.loads(data))
            if isinstance(event.get("usage"), dict):
                usage = Usage(input_tokens=count(event["usage"].get("prompt_tokens")), output_tokens=count(event["usage"].get("completion_tokens")))
            choices = event.get("choices")
            if isinstance(choices, list) and choices and isinstance(choices[0], dict):
                finish_reason = known_finish_reason(choices[0].get("finish_reason")) or finish_reason
                delta = choices[0].get("delta")
                if isinstance(delta, dict) and (text := optional_text(delta.get("content"))):
                    yield Chunk(text)