import asyncio
from collections.abc import Mapping
from contextlib import aclosing, asynccontextmanager, nullcontext
from typing import Annotated, Literal
from uuid import UUID

import httpx
import psycopg
from fastapi import Depends, FastAPI, Header, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, ConfigDict, Field
from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.middleware.trustedhost import TrustedHostMiddleware

from apps.api.cache import router as cache_router
from apps.api.documents import DocumentServices, router as documents_router
from apps.api.evaluations import router as evaluations_router
from apps.api.evaluations import validation_message as evaluation_validation_message
from apps.api.guides import router as guides_router
from apps.api.http import RESET_PATH, ResetGate, ResetMiddleware, event_frame, event_stream, local_origin, problem, problem_response
from apps.api.policies import router as policies_router
from apps.api.prompts import router as prompts_router
from apps.api.retrieval import router as retrieval_router
from apps.api.training import router as training_router
from apps.api.workflow_worker import supervise_workflows
from packages.caching.contracts import CacheError
from packages.caching.service import CacheService
from packages.caching.store import CacheStore
from packages.core.chat import ChatRequest
from packages.core.settings import ROOT, load_environment, number
from packages.documents.files import DocumentError, DocumentFiles
from packages.documents.store import DocumentStore
from packages.evaluation.contracts import EvaluationError
from packages.evaluation.store import EvaluationStore
from packages.governance.contracts import PolicyError
from packages.governance.store import PolicyStore
from packages.inference.chat import ChatService
from packages.inference.config import ConfigurationError, Provider, Selection, checked_url, select_provider
from packages.inference.runtime import ModelError, ModelInfo, ModelRuntime, OllamaRole
from packages.observability.contracts import ChatRunSummary, OperationsStatus, Problem, ReplayError, ReplayInput, Run, WorkflowDetail, WorkflowKind, WorkflowRun
from packages.observability.operations import otlp_trace, status as operations_status, workflow_detail
from packages.observability.reset import ResetBusy, reset_lab
from packages.observability.store import TraceStore
from packages.prompts.contracts import PromptError
from packages.prompts.store import PromptStore
from packages.retrieval.contracts import RerankerInfo
from packages.retrieval.runtime import RetrievalRuntime
from packages.retrieval.search import SearchService, configured_reranker
from packages.retrieval.store import IndexStore
from packages.training.contracts import TrainingError
from packages.training.runtime import TrainingRuntime
from packages.training.store import TrainingStore


class Check(BaseModel):
    name: str
    ready: bool
    detail: str


class ResetInput(BaseModel):
    model_config = ConfigDict(extra="forbid")

    confirmation: Literal["DELETE ALL"]


class Health(BaseModel):
    ready: bool
    checks: list[Check]


class Catalog(BaseModel):
    provider: Provider
    default_model: str
    models: list[ModelInfo]


class ModelAction(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model: str = Field(min_length=1, max_length=250)
    action: Literal["load", "unload"]


class LocalModelGroup(BaseModel):
    configured_model: str | None
    models: list[ModelInfo] = Field(default_factory=list)
    error: str | None = None


class LocalCatalog(BaseModel):
    schema_version: Literal[1] = 1
    chat: LocalModelGroup
    embedding: LocalModelGroup
    reranker: RerankerInfo
    rerankers: list[RerankerInfo]


class LocalModelAction(ModelAction):
    role: Literal["chat", "embedding", "reranker"]


class Services:
    def __init__(self, settings: Mapping[str, str]):
        self.settings = settings
        self.store = None
        self.prompts = None
        self.policies = None
        self.evaluations = None
        self.cache = None
        self.chat = None
        self.documents = None
        self.retrieval = None
        self.embedding_name = (settings.get("EMBEDDING_MODEL_NAME") or "").strip()
        self.reranker = configured_reranker(settings)
        self.retrieval_error = ""
        self.store_error = ""
        self.model_error = ""
        self.document_error = ""
        self.cache_error = ""
        self.training = None
        self.training_runtime = None
        try:
            self.store = TraceStore(settings)
        except ValueError as error:
            self.store_error = str(error)
        if self.store is not None:
            self.prompts = PromptStore(self.store)
            self.policies = PolicyStore(self.store)
            self.evaluations = EvaluationStore(self.store)
            self.training = TrainingStore(self.store)
            self.training_runtime = TrainingRuntime(self.training, settings)
            try:
                self.cache = CacheService(CacheStore(self.store, settings), settings)
            except ValueError as error:
                self.cache_error = str(error)
            try:
                self.documents = DocumentServices(DocumentStore(self.store), DocumentFiles(settings))
            except DocumentError as error:
                self.document_error = str(error)
        if not self.embedding_name:
            self.retrieval_error = "Set EMBEDDING_MODEL_NAME in the project-root .env to enable retrieval."
        elif self.store is None or self.documents is None:
            self.retrieval_error = self.document_error or self.store_error
        else:
            try:
                self.retrieval = SearchService(RetrievalRuntime(settings), IndexStore(self.store, self.documents.files), self.reranker)
            except DocumentError as error:
                self.retrieval_error = str(error)
        try:
            selection = select_provider(settings)
            device = (settings.get("MODEL_DEVICE") or "auto").strip() if selection.provider == "local" else "auto"
            if device not in {"auto", "cpu", "cuda"}:
                raise ConfigurationError("MODEL_DEVICE must be auto, cpu, or cuda.")
            capacity = number(settings, "MODEL_MAX_CONCURRENT", 1, 8)
            self.chat = ChatService(ModelRuntime(selection, cpu=device == "cpu"), self.store, capacity, device,
                                    self.retrieval, self.retrieval_error, self.cache, self.training_runtime)
        except ValueError as error:
            self.model_error = str(error)

    async def postgres(self) -> Check:
        if self.store is None:
            return Check(name="postgres", ready=False, detail=self.store_error)
        try:
            await asyncio.wait_for(self.store.check(), timeout=5)
            return Check(name="postgres", ready=True, detail="Trace schema reachable")
        except (psycopg.Error, asyncio.TimeoutError):
            return Check(name="postgres", ready=False, detail="Check PostgreSQL and run `make migrate`.")

    async def qdrant(self) -> Check:
        try:
            port = number(self.settings, "QDRANT_PORT", 6333)
            async with httpx.AsyncClient(timeout=3, trust_env=False) as client:
                response = await client.get(f"http://127.0.0.1:{port}/readyz")
                response.raise_for_status()
            return Check(name="qdrant", ready=True, detail="Readiness endpoint responded")
        except (ValueError, httpx.HTTPError):
            return Check(name="qdrant", ready=False, detail="Check the local Qdrant service and QDRANT_PORT.")

    async def policy_registry(self) -> Check:
        if self.policies is not None:
            try:
                active = await asyncio.wait_for(self.policies.active(), timeout=5)
                return Check(name="policies", ready=True, detail=f"Policy v{active.version.version} / revision {active.revision}")
            except (PolicyError, asyncio.TimeoutError):
                pass
        return Check(name="policies", ready=False, detail="Active policy unavailable. Check PostgreSQL and run make migrate.")

    async def prompt_registry(self) -> Check:
        if self.prompts is not None:
            try:
                if await asyncio.wait_for(self.prompts.catalog(), timeout=5):
                    return Check(name="prompts", ready=True, detail="Prompt registry reachable")
            except (psycopg.Error, asyncio.TimeoutError):
                pass
        return Check(name="prompts", ready=False, detail="Check PostgreSQL and run `make migrate` for the prompt registry.")

    async def evaluation_registry(self) -> Check:
        if self.evaluations is not None:
            try:
                if await asyncio.wait_for(self.evaluations.datasets(), timeout=5):
                    return Check(name="evaluations", ready=True, detail="Evaluation dataset registry reachable")
            except (psycopg.Error, asyncio.TimeoutError):
                pass
        return Check(name="evaluations", ready=False, detail="Check PostgreSQL and run `make migrate` for evaluations.")

    async def redis(self) -> Check:
        try:
            port = number(self.settings, "REDIS_PORT", 6379)
            async with Redis(host="127.0.0.1", port=port, socket_timeout=3, socket_connect_timeout=3) as client:
                if await asyncio.wait_for(client.ping(), timeout=4):
                    return Check(name="redis", ready=True, detail="Passed PING")
        except (ValueError, RedisError, OSError, asyncio.TimeoutError):
            pass
        return Check(name="redis", ready=False, detail="Check the local Redis service and REDIS_PORT.")

    async def model(self) -> Check:
        if self.chat is None:
            return Check(name="model", ready=False, detail=self.model_error)
        try:
            await self.chat.runtime.discover()
            return Check(name="model", ready=True, detail="Configured model is available")
        except ModelError as error:
            return Check(name="model", ready=False, detail=str(error))

    async def embeddings(self) -> Check:
        if self.retrieval is None:
            return Check(name="embeddings", ready=False, detail=self.retrieval_error)
        try:
            await asyncio.wait_for(self.retrieval.store.check(), timeout=5)
            await self.retrieval.runtime.identify()
            return Check(name="embeddings", ready=True, detail="Configured local embedding tag and retrieval schema are available")
        except DocumentError as error:
            return Check(name="embeddings", ready=False, detail=str(error))
        except (psycopg.Error, asyncio.TimeoutError):
            return Check(name="embeddings", ready=False, detail="Check PostgreSQL and run `make migrate` for retrieval.")

    async def reranker_check(self) -> Check:
        try:
            await asyncio.to_thread(self.reranker.check)
            return Check(name="reranker", ready=True, detail="Configured local reranker is available")
        except DocumentError as error:
            return Check(name="reranker", ready=False, detail=str(error))

    @asynccontextmanager
    async def ollama(self, role: OllamaRole):
        url_key, device_key = (("LOCAL_MODEL_BASE_URL", "MODEL_DEVICE") if role == "chat"
                               else ("EMBEDDING_MODEL_BASE_URL", "EMBEDDING_DEVICE"))
        try:
            endpoint = checked_url(self.settings.get(url_key, "").strip() or "http://127.0.0.1:11434", url_key, local=True)
        except ConfigurationError as error:
            raise ModelError("local_model_settings", str(error)) from None
        runtime = ModelRuntime(Selection("local", "", endpoint), cpu=self.settings.get(device_key, "cpu" if role == "embedding" else "auto").strip() == "cpu")
        try:
            yield runtime
        finally:
            await runtime.close()

    async def available_models(self, role: OllamaRole) -> LocalModelGroup:
        configured = self.embedding_name or None
        if role == "chat":
            configured = self.chat.runtime.selection.model if self.chat is not None and self.chat.runtime.local else None
        try:
            async with self.ollama(role) as runtime:
                return LocalModelGroup(configured_model=configured, models=await runtime.available(role))
        except ModelError as error:
            return LocalModelGroup(configured_model=configured, error=str(error))

    def require_model(self) -> ChatService:
        if self.chat is None:
            raise problem(503, "provider_configuration", self.model_error)
        return self.chat

    def require_store(self) -> TraceStore:
        if self.store is None:
            raise problem(503, "trace_store", self.store_error)
        return self.store

    @property
    def workflow_worker_on_demand(self) -> bool:
        return self.documents is not None and self.settings.get("WORKFLOW_WORKER_MODE") != "manual"


def create_app(environment: Mapping[str, str] | None = None) -> FastAPI:
    reset_gate = ResetGate()

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        services = application.state.lab = Services(load_environment() if environment is None else environment)
        workflow_worker = None
        if services.store is not None and services.workflow_worker_on_demand:
            workflow_worker = asyncio.create_task(supervise_workflows(services.store, services.settings, reset_gate))
        try:
            yield
        finally:
            if workflow_worker is not None:
                workflow_worker.cancel()
                await asyncio.gather(workflow_worker, return_exceptions=True)
            if application.state.lab.training_runtime is not None:
                await application.state.lab.training_runtime.close()
            if application.state.lab.chat is not None:
                await application.state.lab.chat.runtime.close()
            if application.state.lab.retrieval is not None:
                await application.state.lab.retrieval.runtime.close()
            if application.state.lab.cache is not None:
                await application.state.lab.cache.store.close()

    application = FastAPI(title="Local Agentic AI Lab", version="1.0.0", lifespan=lifespan)
    application.add_middleware(ResetMiddleware, gate=reset_gate)
    application.add_middleware(TrustedHostMiddleware, allowed_hosts=["localhost", "127.0.0.1"])
    application.include_router(cache_router)
    application.include_router(documents_router)
    application.include_router(evaluations_router)
    application.include_router(policies_router)
    application.include_router(prompts_router)
    application.include_router(retrieval_router)
    application.include_router(training_router)

    def lab(request: Request) -> Services:
        return request.app.state.lab

    Lab = Annotated[Services, Depends(lab)]

    @application.exception_handler(ModelError)
    async def model_failure(_: Request, error: ModelError):
        return problem_response(error.status, error.code, str(error))

    @application.exception_handler(DocumentError)
    async def document_failure(_: Request, error: DocumentError):
        return problem_response(error.status, error.code, str(error))

    @application.exception_handler(PromptError)
    async def prompt_failure(_: Request, error: PromptError):
        return problem_response(error.status, error.code, str(error))

    @application.exception_handler(EvaluationError)
    async def evaluation_failure(_: Request, error: EvaluationError):
        return problem_response(error.status, error.code, str(error))

    @application.exception_handler(PolicyError)
    async def policy_failure(_: Request, error: PolicyError):
        return problem_response(error.status, error.code, str(error))

    @application.exception_handler(CacheError)
    async def cache_failure(_: Request, error: CacheError):
        return problem_response(error.status, error.code, str(error))

    @application.exception_handler(TrainingError)
    async def training_failure(_: Request, error: TrainingError):
        return problem_response(error.status, error.code, str(error))

    @application.exception_handler(RequestValidationError)
    async def invalid_request(request: Request, error: RequestValidationError):
        if request.url.path.startswith("/api/prompts"):
            return problem_response(422, "invalid_prompt_request", "Check the prompt route, version, change metadata, and typed variables.")
        if request.url.path.startswith("/api/evaluations"):
            return problem_response(422, "invalid_evaluation_request", evaluation_validation_message(error.errors()))
        if request.url.path.startswith("/api/policies"):
            return problem_response(422, "invalid_policy_request", "Check the rule fields and detector settings, case labels, version ID, and Idempotency-Key.")
        if request.url.path.startswith("/api/training"):
            return problem_response(422, "invalid_training_request", "Check the recipe, input ranges, job or artifact ID, and Idempotency-Key.")
        return problem_response(422, "invalid_request", "Check the request fields, message length, and sampling settings.")

    @application.exception_handler(psycopg.Error)
    async def storage_failure(_: Request, __: psycopg.Error):
        return problem_response(503, "trace_store", "The trace store is unavailable. Check PostgreSQL and run `make migrate`.")

    application.include_router(guides_router)

    @application.get("/api/help/{guide}", response_class=PlainTextResponse, include_in_schema=False)
    def workflow_guide(guide: Literal["chat-and-traces", "infrastructure", "knowledge-base", "retrieval-lab", "model-and-training",
                                     "prompt-lab", "evaluations", "cache-lab", "governance", "operations"]):
        return (ROOT / "docs/workflows" / f"{guide}.md").read_text(encoding="utf-8")

    @application.get("/api/health", response_model=Health, responses={503: {"model": Health}})
    async def health(services: Lab, response: Response):
        probes = [
            services.postgres(), services.qdrant(), services.redis(), services.model(), services.prompt_registry(), services.evaluation_registry(),
            services.policy_registry(),
        ]
        if services.embedding_name:
            probes.append(services.embeddings())
        if services.reranker.configured:
            probes.append(services.reranker_check())
        checks = [Check(name="api", ready=True, detail="API responding"), *await asyncio.gather(*probes)]
        ready = all(check.ready for check in checks)
        if not ready:
            response.status_code = 503
        return Health(ready=ready, checks=checks)

    @application.get("/api/models", response_model=Catalog)
    async def models(services: Lab):
        chat = services.require_model()
        runtime = chat.runtime
        available = await runtime.discover()
        if runtime.local and services.training is not None:
            available.extend(chat.trained_model(artifact, merged=merged) for artifact in await services.training.approved_chat_artifacts()
                             for merged in (True, False))
        return Catalog(provider=runtime.selection.provider, default_model=runtime.selection.model, models=available)

    @application.post("/api/models/state", status_code=204, dependencies=[Depends(local_origin)])
    async def update_model(body: ModelAction, services: Lab):
        await services.require_model().change_model_state(body.model, body.action == "load")

    @application.get("/api/models/local", response_model=LocalCatalog)
    async def local_models(services: Lab):
        chat, embedding, (reranker, rerankers) = await asyncio.gather(
            services.available_models("chat"), services.available_models("embedding"), asyncio.to_thread(services.reranker.catalog),
        )
        return LocalCatalog(chat=chat, embedding=embedding, reranker=reranker, rerankers=rerankers)

    @application.post("/api/models/local/state", status_code=204, dependencies=[Depends(local_origin)])
    async def update_local_model(body: LocalModelAction, services: Lab):
        loaded = body.action == "load"
        if body.role == "reranker":
            await asyncio.to_thread(services.reranker.set_loaded, body.model, loaded)
            return
        guard = services.chat.reserve() if body.role == "chat" and services.chat is not None and services.chat.runtime.local else nullcontext()
        with guard:
            async with services.ollama(body.role) as runtime:
                capability = "completion" if body.role == "chat" else "embedding"
                if body.model not in await runtime.installed() or capability not in await runtime.capabilities(body.model):
                    raise ModelError("unknown_local_model", "Choose an installed Ollama model that supports this role.", 422)
                await runtime.set_loaded(body.model, loaded, role=body.role)

    @application.post("/api/chat", response_class=StreamingResponse, dependencies=[Depends(local_origin)])
    async def chat(body: ChatRequest, services: Lab):
        runner = services.require_model()
        services.require_store()

        async def frames():
            async with aclosing(runner.stream(body)) as updates:
                async for name, data in updates:
                    yield event_frame(name, data)

        return event_stream(frames())

    @application.get("/api/runs", response_model=list[ChatRunSummary], dependencies=[Depends(local_origin)])
    async def recent_policy_runs(services: Lab):
        return await services.require_store().recent_policy_runs()

    @application.get("/api/operations/runs", response_model=list[WorkflowRun], dependencies=[Depends(local_origin)])
    async def workflows(services: Lab, kind: WorkflowKind | None = None, document_id: UUID | None = None):
        return await services.require_store().workflows(kind, document_id)

    @application.get("/api/operations/status", response_model=OperationsStatus, dependencies=[Depends(local_origin)])
    async def workflow_status(services: Lab):
        traces = services.require_store()
        backend = await services.training.backend()
        status = await operations_status(traces, backend.ready)
        return status.model_copy(update={"workflow_worker_on_demand": services.workflow_worker_on_demand})

    @application.post(RESET_PATH, status_code=204, dependencies=[Depends(local_origin)])
    async def reset(_: ResetInput, services: Lab):
        with reset_gate.exclusive():
            try:
                await reset_lab(services.require_store(), services.settings)
            except ResetBusy as error:
                raise problem(409, "reset_busy", str(error)) from None
            except (OSError, ValueError, psycopg.Error, RedisError, CacheError, DocumentError, TrainingError):
                raise problem(503, "reset_failed", "Reset did not complete. Some managed data may already be removed. Keep workers stopped, check the local stores, and retry.") from None

    @application.get("/api/operations/runs/{run_id}", response_model=WorkflowDetail, dependencies=[Depends(local_origin)])
    async def operations_run(run_id: UUID, services: Lab):
        detail = await workflow_detail(services.require_store(), run_id)
        if detail is None:
            raise problem(404, "unknown_run", "This workflow run was not found.")
        return detail

    @application.get("/api/operations/runs/{run_id}/otlp", response_model=dict, dependencies=[Depends(local_origin)])
    async def operations_export(run_id: UUID, response: Response, services: Lab):
        detail = await workflow_detail(services.require_store(), run_id)
        if detail is None:
            raise problem(404, "unknown_run", "This workflow run was not found.")
        exported = otlp_trace(detail)
        if not exported["resourceSpans"]:
            raise problem(409, "no_measured_spans", "No completed span has recorded start and end times. Use the JSON event export instead.")
        response.headers["Content-Disposition"] = f'attachment; filename="trace-{run_id}.otlp.json"'
        response.headers["Cache-Control"] = "no-store"
        return exported

    @application.get("/api/runs/{run_id}", response_model=Run)
    async def run_details(run_id: UUID, services: Lab):
        run = await services.require_store().get(run_id)
        if run is None:
            raise problem(404, "unknown_run", "This run was not found.")
        return run

    @application.post("/api/runs/{run_id}/replay", response_class=StreamingResponse, dependencies=[Depends(local_origin)])
    async def replay(run_id: UUID, body: ReplayInput, services: Lab, idempotency_key: Annotated[UUID, Header()]):
        runner = services.require_model()
        services.require_store()
        try:
            request, plan = await runner.prepare_replay(run_id, body, idempotency_key)
        except ReplayError as error:
            raise problem(error.status, error.code, str(error)) from None

        async def frames():
            async with aclosing(runner.stream(request, replay=plan)) as updates:
                async for name, data in updates:
                    if name in {"run", "span", "done", "problem"}:
                        yield event_frame(name, data)

        return event_stream(frames())

    @application.get("/api/runs/{run_id}/events", response_class=StreamingResponse)
    async def run_events(run_id: UUID, services: Lab, last_event_id: Annotated[int, Header(ge=0, le=2**63 - 1)] = 0):
        store = services.require_store()
        if await store.get(run_id) is None:
            raise problem(404, "unknown_run", "This run was not found.")

        async def frames():
            after = last_event_id
            try:
                while True:
                    run = await store.get(run_id)
                    for event in await store.events(run_id, after):
                        after = event.sequence
                        yield event_frame("span", event)
                    if run is None or run.status != "running":
                        return
                    yield ": waiting for trace events\n\n"
                    await asyncio.sleep(1)
            except psycopg.Error:
                yield event_frame("problem", Problem(code="trace_store", message="The trace store is unavailable."))

        return event_stream(frames())

    return application


app = create_app()