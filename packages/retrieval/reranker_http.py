import asyncio
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import httpx
from pydantic import BaseModel, ConfigDict, Field, StrictInt, ValidationError

from packages.documents.files import DocumentError


class PassageScore(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    index: StrictInt
    relevance_score: float


class RerankResponse(BaseModel):
    model_config = ConfigDict(strict=True)

    model: str
    results: list[PassageScore] = Field(max_length=48)


class EncoderServer:
    def __init__(self, name: str, revision: str, process: asyncio.subprocess.Process, directory: TemporaryDirectory):
        self.name, self.revision, self.process, self.directory = name, revision, process, directory
        self.client = httpx.AsyncClient(base_url="http://localhost", trust_env=False,
                                       transport=httpx.AsyncHTTPTransport(uds=str(Path(directory.name) / "rerank.sock")))

    @property
    def running(self) -> bool:
        return self.process.returncode is None

    @classmethod
    async def start(cls, executable: str, model_file: Path, name: str, revision: str):
        directory = TemporaryDirectory(prefix="genai-rerank-", dir="/tmp")
        socket = str(Path(directory.name) / "rerank.sock")
        try:
            process = await asyncio.create_subprocess_exec(
                executable, "--model", str(model_file), "--alias", name, "--host", socket, "--reranking", "--no-webui",
                "--n-gpu-layers", "0", "--threads", "2", "--parallel", "1", "--ctx-size", "2048",
                "--batch-size", "2048", "--ubatch-size", "2048", "--log-disable",
                stdin=asyncio.subprocess.DEVNULL, stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
                cwd=directory.name, env={key: os.environ[key] for key in ("PATH", "LANG") if key in os.environ},
            )
        except OSError:
            directory.cleanup()
            raise DocumentError("reranker_start", "Could not start llama-server. Check the installed reranking build.", 503) from None
        server = cls(name, revision, process, directory)
        ready = False
        try:
            await asyncio.wait_for(server.wait_ready(), timeout=60)
            ready = True
            return server
        except asyncio.TimeoutError:
            raise DocumentError("reranker_start", "llama-server did not become ready in time. Check local memory and the pulled model.", 503) from None
        finally:
            if not ready:
                await server.close()

    async def wait_ready(self) -> None:
        while self.running:
            try:
                if (await self.client.get("/health", timeout=1)).is_success:
                    return
            except httpx.RequestError:
                pass
            await asyncio.sleep(0.1)
        raise DocumentError("reranker_start", "llama-server could not load this GGUF for reranking. Use a compatible build and model.", 503)

    async def close(self) -> None:
        try:
            if self.running:
                self.process.terminate()
                try:
                    await asyncio.wait_for(self.process.wait(), timeout=5)
                except asyncio.TimeoutError:
                    self.process.kill()
                    await self.process.wait()
        except ProcessLookupError:
            await self.process.wait()
        finally:
            await self.client.aclose()
            self.directory.cleanup()

    async def score(self, query: str, passages: list[str]) -> list[float]:
        body = {"model": self.name, "query": query, "documents": passages, "top_n": len(passages)}
        try:
            async with self.client.stream("POST", "/v1/rerank", json=body, timeout=httpx.Timeout(90, connect=3)) as response:
                response.raise_for_status()
                raw = bytearray()
                async for chunk in response.aiter_bytes():
                    if len(raw) + len(chunk) > 256 * 1024:
                        raise DocumentError("reranker_response", "The local rerank response exceeded the size limit.", 503)
                    raw.extend(chunk)
                result = RerankResponse.model_validate_json(raw)
        except httpx.HTTPStatusError as error:
            status = error.response.status_code
            raise DocumentError("reranker_scoring", f"llama-server returned HTTP {status} while reranking. Check model compatibility and passage length.", 503) from None
        except httpx.RequestError:
            raise DocumentError("reranker_unavailable", "The managed llama-server stopped or failed to score in time.", 503) from None
        except ValidationError:
            raise DocumentError("reranker_response", "The local rerank server returned invalid scores.", 503) from None
        if result.model != self.name:
            raise DocumentError("reranker_changed", "The local rerank server returned a different model. Check its configured model ID.", 409)
        scores = sorted((entry.index, entry.relevance_score) for entry in result.results)
        if [index for index, _ in scores] != list(range(len(passages))):
            raise DocumentError("reranker_response", "The local rerank server must return one score for every passage index.", 503)
        return [score for _, score in scores]