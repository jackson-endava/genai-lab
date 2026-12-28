import asyncio
import re
from contextlib import aclosing
from time import perf_counter
from uuid import UUID

from packages.core.chat import ChatRequest, Message
from packages.documents.files import DocumentError
from packages.evaluation.contracts import (
    Arm, ArmResult, Case, CasePair, Dataset, EvaluationError, EvaluationRun, FrozenConfig, StageResult,
)
from packages.evaluation.scoring import SCORER_VERSION, score
from packages.evaluation.store import EvaluationStore
from packages.governance.contracts import BoundPolicy, PolicyError
from packages.inference.chat import ChatService, PinnedChat
from packages.inference.runtime import ModelError
from packages.observability.contracts import Problem
from packages.prompts.contracts import PromptError, PromptTrial, PromptVersion, render
from packages.retrieval.contracts import RETRIEVAL_VERSION, Citation, ModelIdentity, RetrievalEvidence, SearchOptions, SearchResult
from packages.retrieval.grounding import GROUNDING_VERSION, excerpts


OUTPUT_LIMIT = 8000
SECRET = re.compile(
    r"(?i)\b(?:api[_ -]?key|password|secret(?:[_ -]?key)?|access[_ -]?token)\s*[:=]\s*[^\s,;]+"
    r"|\bBearer\s+[A-Za-z0-9._~+/-]+=*|\b(?:AKIA|ASIA)[A-Z0-9]{16}\b|\bsk-[A-Za-z0-9_-]{12,}\b"
)


def redact(text: str) -> str:
    return SECRET.sub("[redacted]", text)[:OUTPUT_LIMIT]


def pair_change(baseline: ArmResult, candidate: ArmResult):
    if baseline.scores is None or candidate.scores is None:
        return "error"
    if baseline.scores.passed != candidate.scores.passed:
        return "regression" if baseline.scores.passed else "improvement"
    return "unchanged"


class EvaluationWorker:
    def __init__(self, store: EvaluationStore, chat: ChatService | None, unavailable: str = ""):
        self.store = store
        self.chat = chat
        self.unavailable = unavailable

    def local_chat(self) -> ChatService:
        if self.chat is None or self.chat.prompts is None or self.chat.policies is None or not self.chat.runtime.local:
            raise EvaluationError("evaluation_local_model", self.unavailable or "Evaluations require a configured local Ollama model in the worker.", 503)
        return self.chat

    async def document_id(self, dataset: Dataset) -> UUID | None:
        if dataset.fixture_sha256 is None:
            return dataset.document_id
        async with await self.store.traces.connect() as connection:
            rows = await (await connection.execute(
                "SELECT d.document_id FROM lab_documents d JOIN lab_document_versions v "
                "ON v.version_id = d.active_version_id WHERE d.scope = 'local' AND d.state = 'ready' AND v.sha256 = %s "
                "ORDER BY d.document_id LIMIT 2", (dataset.fixture_sha256,),
            )).fetchall()
        if len(rows) != 1:
            raise EvaluationError("evaluation_fixture", "Index exactly one unmodified copy of the bundled Bedrock study note, then retry.", 409)
        return rows[0]["document_id"]

    async def freeze(self, run: EvaluationRun, dataset: Dataset) -> FrozenConfig:
        chat = self.local_chat()
        settings = run.request.settings
        policy = await chat.policies.active()
        model = await chat.resolve_model(settings.model)
        if not model.version:
            raise EvaluationError("evaluation_model_digest", "The local model did not report a digest. Evaluation cannot pin the model.", 503)
        snapshot = FrozenConfig(model=ModelIdentity(name=model.name, digest=model.version), device=chat.model_device(model.name),
                                temperature=model.generation_temperature(settings.temperature, deterministic=True),
                                max_tokens=model.generation_budget(settings.max_tokens, fallback=192, fallback_maximum=512,
                                                                   grounded=dataset.route == "document-selection"),
                                repetitions=settings.repetitions, scorer_version=SCORER_VERSION, policy=policy.stamp)
        if dataset.route == "chat":
            return snapshot
        search = chat.retrieval
        if search is None or not search.runtime.model:
            raise EvaluationError("evaluation_embeddings", "Configure the worker's local embedding model for document evaluations.", 503)
        document_id = settings.document_scope.document_id if settings.document_scope is not None else await self.document_id(dataset)
        mode = await search.store.chunk_mode()
        options = SearchOptions(document_id=document_id, mode=mode, rerank=settings.rerank)
        embedding = await search.runtime.identify()
        active = await search.store.active(options, embedding)
        if not active:
            raise EvaluationError("evaluation_index", "No compatible active index in the evaluation scope. Index a source, then retry.", 409)
        reranker = None
        if options.rerank:
            info = await search.reranker.status()
            if not info.enabled or not info.available or not info.revision:
                raise EvaluationError("evaluation_reranker", info.error or "Configure the cached reranker in the worker.", 503)
            reranker = ModelIdentity(name=info.name, digest=info.revision)
        return snapshot.model_copy(update={
            "grounding_version": GROUNDING_VERSION, "retrieval_version": RETRIEVAL_VERSION, "retrieval": options,
            "embedding": embedding, "embedding_device": search.runtime.device, "reranker": reranker,
            "indexes": {index.info.index_id: index.info.version_id for index in active},
        })

    async def check_snapshot(self, snapshot: FrozenConfig) -> BoundPolicy:
        chat = self.local_chat()
        policy = await chat.policies.active()
        if policy.stamp != snapshot.policy:
            raise EvaluationError("evaluation_policy_changed", "The active policy changed or was not pinned. Start a new evaluation.", 409)
        if snapshot.device != chat.model_device(snapshot.model.name) or snapshot.scorer_version != SCORER_VERSION:
            raise EvaluationError("evaluation_config_changed", "The worker device or scorer changed. Start a new evaluation to compare with the new setup.", 409)
        model = await chat.resolve_model(snapshot.model.name)
        if model.version != snapshot.model.digest:
            raise EvaluationError("evaluation_model_changed", "The local model digest changed. Start a new evaluation.", 409)
        if snapshot.retrieval is None:
            return policy
        search = chat.retrieval
        if (search is None or snapshot.embedding is None or snapshot.embedding_device != search.runtime.device or
                snapshot.grounding_version != GROUNDING_VERSION or snapshot.retrieval_version != RETRIEVAL_VERSION):
            raise EvaluationError("evaluation_config_changed", "The worker retrieval setup changed. Start a new evaluation.", 409)
        embedding = await search.runtime.identify()
        active = await search.store.active(snapshot.retrieval, embedding)
        if embedding != snapshot.embedding or {index.info.index_id: index.info.version_id for index in active} != snapshot.indexes:
            raise EvaluationError("evaluation_index_changed", "The document index or embedding digest changed. Start a new evaluation.", 409)
        if snapshot.reranker is not None:
            info = await search.reranker.status()
            if not info.enabled or not info.available or (info.name, info.revision) != (snapshot.reranker.name, snapshot.reranker.digest):
                raise EvaluationError("evaluation_reranker_changed", "The reranker revision changed. Start a new evaluation.", 409)
        return policy

    async def evidence(self, case: Case, snapshot: FrozenConfig, policy: BoundPolicy) -> SearchResult | None:
        if snapshot.retrieval is None:
            return None
        _, checked = await asyncio.to_thread(policy.check, "input", [case.question])
        if checked is None:
            return None
        search = self.local_chat().retrieval
        result = await search.search(checked[0], snapshot.retrieval)
        if (set(result.index_ids) != snapshot.indexes.keys() or result.embedding != snapshot.embedding or
                (snapshot.reranker and (result.reranker_model, result.reranker_revision) != (snapshot.reranker.name, snapshot.reranker.digest))):
            raise EvaluationError("evaluation_evidence_changed", "Retrieval did not match the frozen evaluation context.", 409)
        return result

    async def execute_arm(self, run: EvaluationRun, dataset: Dataset, case: Case, version: PromptVersion,
                          snapshot: FrozenConfig, evidence: SearchResult | None, arm: Arm, repetition: int,
                          system_prompt: PromptVersion | None = None) -> ArmResult:
        await self.store.progress(run.run_id, arm, "running", case_key=case.key, repetition=repetition)
        started = perf_counter()
        chat = self.local_chat()
        request = ChatRequest(messages=[Message(role="user", content=case.question)], model=snapshot.model.name,
                              temperature=snapshot.temperature, max_tokens=snapshot.max_tokens, retrieval=snapshot.retrieval,
                              prompt_trial=PromptTrial(version_id=version.version_id))
        chunks = []
        amount = 0
        spans = {}
        problem = grounded = run_id = None
        done = False
        system_rendered = False
        pinned = PinnedChat(snapshot.model, evidence, snapshot.seed, system_prompt, snapshot.policy)
        async with aclosing(chat.stream(request, pinned=pinned)) as events:
            async for kind, value in events:
                if kind == "run":
                    run_id = value.run_id
                elif kind == "span":
                    spans[value.stage] = value
                elif kind == "delta":
                    amount += len(value.text)
                    if amount <= OUTPUT_LIMIT:
                        chunks.append(value.text)
                elif kind == "grounded":
                    grounded = value
                elif kind == "problem":
                    problem = value
                elif kind == "done":
                    done = True
                    system_rendered = value.config_snapshot.system_prompt is not None

        if not done and problem is None:
            problem = Problem(code="evaluation_stream", message="The chat run ended without completing.")
        if problem is None and amount > OUTPUT_LIMIT:
            problem = Problem(code="evaluation_output_limit", message="The response exceeded the evaluation output limit.")
        output = "".join(chunks)
        citations = grounded.citations if grounded is not None else []
        outcome = (grounded.status if grounded else "answer") if problem is None else None
        options = [item.citation for item in excerpts(case.question, evidence)] if evidence is not None else []
        scores = None
        if outcome is not None:
            relevant = set(case.expected_source_ids)
            if self.fixture_scope(run, dataset) and case.expected == "cited" and snapshot.retrieval and snapshot.retrieval.document_id:
                relevant.add(snapshot.retrieval.document_id)
            ranked = sorted((item for item in evidence.candidates if item.final_rank is not None),
                            key=lambda item: item.final_rank) if evidence is not None else []
            cited = {item.document_id for item in citations}
            scores = score(case, output, outcome, ranked=[item.document_id for item in ranked], cited=cited,
                           citation_valid=all(item in options and snapshot.indexes.get(item.index_id) == item.version_id for item in citations),
                           generated=grounded is not None and grounded.answer_kind == "generated", relevant=relevant)
        await self.store.progress(run.run_id, arm, "failed" if problem else "succeeded", case_key=case.key,
                                  repetition=repetition, reason=problem.code if problem else None)
        template = redact(render(version, {}, model=snapshot.model.name)) if spans.get("prompt") and spans["prompt"].prompt else None
        system_template = redact(render(system_prompt, {}, model=snapshot.model.name)) if system_prompt and system_rendered else None
        private_document = dataset.route == "document-selection" and not self.fixture_scope(run, dataset)
        return ArmResult(chat_run_id=run_id, output=None if private_document or not output else redact(output),
                         rendered_template=template, rendered_system_template=system_template,
                         outcome=outcome, answer_kind=grounded.answer_kind if grounded else None,
                         citations=citations, evidence=options, retrieval=RetrievalEvidence.from_result(evidence) if evidence is not None else None,
                         stages=[StageResult(stage=event.stage, status=event.status, duration_ms=event.duration_ms) for event in spans.values()],
                         usage=spans["generation"].usage if "generation" in spans else None, scores=scores, problem=problem,
                         elapsed_ms=(perf_counter() - started) * 1000, output_redacted=private_document or bool(SECRET.search(output)))

    @staticmethod
    def fixture_scope(run: EvaluationRun, dataset: Dataset) -> bool:
        return dataset.fixture_sha256 is not None and run.request.settings.document_scope is None

    async def process(self, run: EvaluationRun) -> None:
        stage = "freeze"
        try:
            await self.store.progress(run.run_id, stage, "running")
            dataset, completed, failed = await self.store.checkpoint_state(run)
            snapshot = run.snapshot or await self.freeze(run, dataset)
            await self.check_snapshot(snapshot)
            chat = self.local_chat()
            baseline = await chat.prompts.resolve(run.route, run.request.baseline_version_id)
            candidate = await chat.prompts.resolve(run.route, run.request.candidate_version_id)
            system = run.request.settings.system_prompts
            baseline_system = await chat.prompts.resolve("chat", system.baseline_version_id) if system and system.baseline_version_id else None
            candidate_system = await chat.prompts.resolve("chat", system.candidate_version_id) if system and system.candidate_version_id else None
            await self.store.freeze(run.run_id, snapshot)
            stage = "score"
            for case in dataset.cases:
                for repetition in range(1, snapshot.repetitions + 1):
                    if (case.key, repetition) in completed:
                        continue
                    policy = await self.check_snapshot(snapshot)
                    evidence = await self.evidence(case, snapshot, policy)
                    left = await self.execute_arm(run, dataset, case, baseline, snapshot, evidence, "baseline", repetition, baseline_system)
                    right = await self.execute_arm(run, dataset, case, candidate, snapshot, evidence, "candidate", repetition, candidate_system)
                    change = pair_change(left, right)
                    await self.store.checkpoint(run.run_id, CasePair(case_key=case.key, repetition=repetition,
                                                baseline=left, candidate=right, change=change))
                    failed = failed or change == "error"
                    await self.check_snapshot(snapshot)
            problem = Problem(code="evaluation_case_error", message="One or more cases failed to execute. Inspect the saved results.") if failed else None
        except (EvaluationError, ModelError, DocumentError, PromptError, PolicyError) as error:
            problem = Problem(code=error.code, message=str(error))
            await self.store.progress(run.run_id, stage, "failed", reason=error.code)
        await self.store.finish(run.run_id, problem)

    async def run(self, *, drain: bool = False) -> None:
        while True:
            await self.store.schedule()
            run = await self.store.claim()
            if run is None:
                if drain:
                    return
                await asyncio.sleep(0.75)
            else:
                await self.process(run)