import asyncio
from collections.abc import AsyncIterator, Iterator
from contextlib import aclosing, contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from time import perf_counter
from uuid import UUID, uuid4

import psycopg
from anyio import Semaphore, WouldBlock, move_on_after
from pydantic import BaseModel, ValidationError

from packages.caching.contracts import Decision, ProbeRequest, ProbeResult, PromptVersions
from packages.caching.service import CACHE_FAILURES, CacheService, Lookup, namespace_for
from packages.core.chat import ChatRequest, Message, PromptChoice, Usage
from packages.documents.files import DocumentError
from packages.governance.contracts import BoundPolicy, PolicyDecision, PolicyError, PolicyStamp
from packages.governance.policy import STOP
from packages.governance.store import PolicyStore
from packages.inference.runtime import Chunk, ModelError, ModelInfo, ModelRuntime
from packages.observability.contracts import Event, GroundingTrace, Problem, ReplayError, ReplayFault, ReplayInput, Run, Snapshot, Span, SpanStatus, Stage
from packages.observability.store import TraceStore
from packages.prompts.contracts import ROLES, PromptError, PromptName, PromptUse, PromptVersion, render
from packages.prompts.store import PromptStore
from packages.retrieval.contracts import Citation, GroundedResult, ModelIdentity, RetrievalEvidence, SearchResult
from packages.retrieval.grounding import ABSTAIN, GROUNDED_SYSTEM, GROUNDING_VERSION, answer_prompt, answer_schema, cited_answer, excerpts, matching_excerpt, verified_answer
from packages.retrieval.search import SearchService
from packages.training.contracts import TRAINED_MODEL_PREFIX, Artifact, TrainingError
from packages.training.runtime import TrainingRuntime


COMPLETION_REASONS = {
    "stop": "The provider reported a stop condition.",
    "length": "The provider reached an output token limit.",
}
UNINDEXED = "The matching documents have no searchable index. In Knowledge Base, select the source, choose Reindex, then Run."
MAX_CHECKED_ANSWER = 64000


def permits_cache(decision: PolicyDecision) -> bool:
    return decision.action in {"allow", "log"} and not any(match.detector == "pii" for match in decision.matches)


def policy_problem(decision: PolicyDecision) -> Problem | None:
    if decision.action == "block":
        return Problem(code="policy_blocked", message=f"The active policy blocked this {decision.stage}.")
    if decision.action == "human_review":
        return Problem(code="policy_review_required", message=f"The active policy withheld this {decision.stage} for review.")
    return None


async def check_output(policy: BoundPolicy, answer: str, citations: list[Citation]) -> tuple[PolicyDecision, str | None]:
    fields = [answer, *(value for citation in citations for value in (citation.name, citation.section) if value)]
    decision, checked = await asyncio.to_thread(policy.check, "output", fields)
    if citations and decision.action == "redact":
        return decision.model_copy(update={"action": "human_review", "reason": "Redaction would alter a cited response."}), None
    return decision, checked[0] if checked is not None else None


class Delta(BaseModel):
    text: str


@dataclass(frozen=True)
class PinnedChat:
    model: ModelIdentity
    evidence: SearchResult | None
    seed: int
    system_prompt: PromptVersion | None = None
    policy: PolicyStamp | None = None


@dataclass(frozen=True)
class Replay:
    run: Run
    evidence: RetrievalEvidence | None
    key: UUID
    fault: ReplayFault | None

    def check_retrieval(self, current: RetrievalEvidence) -> None:
        expected = self.evidence
        def ranks(evidence: RetrievalEvidence):
            return [(item.index_id, item.chunk_id, item.parent_id, item.final_rank) for item in evidence.candidates]

        if (expected is None or current.config_version != expected.config_version or current.embedding != expected.embedding
                or current.dimension != expected.dimension or set(current.index_ids) != set(expected.index_ids)
                or (current.reranker_model, current.reranker_revision) != (expected.reranker_model, expected.reranker_revision)
                or ranks(current) != ranks(expected)):
            raise ModelError("replay_evidence_changed", "The recorded retrieval versions or ranked evidence are no longer available.", 409)


class ChatTrace:
    def __init__(self, store: TraceStore, snapshot: Snapshot):
        self.store = store
        self.run = Run(run_id=uuid4(), trace_id=uuid4(), request_id=uuid4(),
                       started_at=datetime.now(timezone.utc), config_snapshot=snapshot)
        stages: tuple[Stage, ...] = ("request", "input_policy", "provider")
        if snapshot.cache_requested:
            stages += ("cache",)
        stages += ("retrieval", "prompt", "generation", "grounding") if snapshot.retrieval is not None else ("prompt", "generation")
        stages += ("output_policy",)
        self.ids = {stage: uuid4() for stage in stages}
        self.starts: dict[Stage, float] = {}
        self.finished: set[Stage] = set()

    async def record(self, stage: Stage, status: SpanStatus, *, usage: Usage | None = None,
                     problem: Problem | None = None, reason: str | None = None,
                     snapshot: Snapshot | None = None, retrieval: RetrievalEvidence | None = None,
                     prompt: PromptUse | None = None, cache: Decision | None = None, policy: PolicyDecision | None = None,
                     grounding: GroundingTrace | None = None) -> Event:
        now = perf_counter()
        if status == "running":
            self.starts[stage] = now
        duration = (now - self.starts[stage]) * 1000 if status != "running" and stage in self.starts else None
        span = Span(run_id=self.run.run_id, trace_id=self.run.trace_id, request_id=self.run.request_id,
                    span_id=self.ids[stage], parent_span_id=None if stage == "request" else self.ids["request"],
                    stage=stage, status=status, timestamp=datetime.now(timezone.utc), duration_ms=duration,
                    usage=usage, problem=problem, reason=reason, retrieval=retrieval, prompt=prompt, cache=cache, policy=policy, grounding=grounding)
        event = await self.store.append(span, snapshot)
        if status != "running":
            self.finished.add(stage)
        return event

    async def record_policy(self, stage: Stage, decision: PolicyDecision, snapshot: Snapshot | None = None,
                            grounded: GroundedResult | None = None) -> Event:
        problem = policy_problem(decision)
        return await self.record(stage, "failed" if problem else "succeeded", policy=decision, problem=problem, snapshot=snapshot,
                                 grounding=GroundingTrace.from_result(grounded) if not problem else None)

    async def interrupted(self) -> None:
        if "request" in self.finished:
            return
        with move_on_after(3, shield=True):
            try:
                for stage in self.ids:
                    if stage != "request" and stage not in self.finished:
                        if stage in self.starts:
                            await self.record(stage, "cancelled", reason="The chat stream was interrupted.")
                        else:
                            await self.record(stage, "skipped", reason="The chat ended before this stage started.")
                await self.record("request", "cancelled", reason="The chat stream was interrupted.")
            except psycopg.Error:
                return


class ChatService:
    def __init__(self, runtime: ModelRuntime, store: TraceStore | None, capacity: int, device,
                 retrieval: SearchService | None = None, retrieval_error: str = "", cache: CacheService | None = None,
                 training: TrainingRuntime | None = None):
        self.runtime = runtime
        self.store = store
        self.prompts = PromptStore(store) if store is not None else None
        self.policies = PolicyStore(store) if store is not None else None
        self.gate = Semaphore(capacity)
        self.device = device
        self.retrieval = retrieval
        self.retrieval_error = retrieval_error
        self.cache = cache
        self.training = training

    @staticmethod
    def trained_model(artifact: Artifact, *, merged: bool = False) -> ModelInfo:
        name = artifact.display_name or f"{artifact.recipe.base_model} v{artifact.version}"
        return ModelInfo(name=artifact.merged_model_name if merged else artifact.chat_model_name,
                         version=artifact.digest, placement="CPU", artifact_id=artifact.artifact_id,
                         default_max_tokens=artifact.recipe.completion_limit, max_output_tokens=artifact.recipe.completion_limit,
                         max_grounded_output_tokens=artifact.recipe.grounded_completion_limit,
                         label=f"{name} / {'Trained model' if merged else 'LoRA adapter'}")

    async def resolve_model(self, requested: str | None) -> ModelInfo:
        if not requested or not requested.startswith(TRAINED_MODEL_PREFIX):
            return await self.runtime.resolve_model(requested)
        if not self.runtime.local or self.training is None:
            raise ModelError("adapter_local_required", "Trained models require a configured local provider and training environment.", 422)
        try:
            artifact = await self.training.resolve_chat_model(requested)
        except TrainingError as error:
            raise ModelError(error.code, str(error), error.status) from None
        return self.trained_model(artifact, merged=requested == artifact.merged_model_name)

    def model_device(self, name: str) -> str:
        return "cpu" if name.startswith(TRAINED_MODEL_PREFIX) else self.device

    @contextmanager
    def reserve(self) -> Iterator[None]:
        try:
            self.gate.acquire_nowait()
        except WouldBlock:
            raise ModelError("model_busy", "The model is busy. Wait for the active request to finish.", 429) from None
        try:
            yield
        finally:
            self.gate.release()

    async def change_model_state(self, model: str, loaded: bool) -> None:
        with self.reserve():
            if model.startswith(TRAINED_MODEL_PREFIX):
                raise ModelError("adapter_on_demand", "Trained models load from disk for each request.", 422)
            if self.runtime.local:
                await self.runtime.resolve_model(model)
            await self.runtime.set_loaded(model, loaded)

    async def stream_trained(self, model: ModelInfo, request: ChatRequest, *, system: str | None,
                             sources: dict[int, str], seed: int | None) -> AsyncIterator[Chunk]:
        completion = await self.training.generate(model.artifact_id, model.version, request, merged=model.name.endswith(":merged"),
                                                  system=system, sources=sources, seed=seed)
        yield Chunk(text=completion.text, finished=True, usage=completion.usage, finish_reason=completion.finish_reason)

    async def resolve_prompt_choice(self, name: PromptName, selected: PromptChoice | None) -> PromptVersion | None:
        if selected is None:
            return None
        version = await self.prompts.resolve(name, None if selected == "active" else selected)
        if version.state != "active" and not version.has_served:
            raise PromptError("prompt_not_served", "Choose an active or previously promoted prompt version. Use Prompt Lab to try candidates.")
        return version

    async def lookup_cache(self, request: ChatRequest, model: ModelInfo, default_layout: bool, input_policy: PolicyDecision | None,
                           *, pinned: bool = False, prompts: PromptVersions | None = None) -> Lookup:
        options = request.retrieval
        namespace = namespace_for(options)
        if input_policy is not None and (input_policy.policy.revision is None or not permits_cache(input_policy)):
            reason = "policy_input_not_cacheable"
        elif self.cache is None or not self.cache.enabled:
            reason = "cache_disabled"
        elif not self.runtime.local:
            reason = "local_model_required"
        elif options is not None and self.retrieval is None:
            reason = "local_retrieval_required"
        elif pinned or request.prompt_trial is not None:
            reason = "pinned_prompt_or_evaluation"
        elif len(request.messages) != 1:
            reason = "conversation_context"
        elif request.temperature != 0:
            reason = "temperature_not_zero"
        elif not model.version:
            reason = "model_digest_unavailable"
        else:
            identity = ModelIdentity(name=model.name, digest=model.version)
            lookup = await self.cache.lookup(self.retrieval, request.messages[-1].content, options, identity,
                                             self.model_device(model.name), request.max_tokens, default_layout,
                                             policy_revision=input_policy.policy.revision if input_policy is not None else None,
                                             prompts=prompts)
            if lookup.entry is None:
                return lookup
            try:
                if ((await self.resolve_model(model.name)).version == identity.digest and await asyncio.wait_for(
                    self.cache.fresh(self.retrieval, lookup.entry.lineage), timeout=5) and await self.cache.still_cached(lookup.entry)):
                    return lookup
            except (ModelError, *CACHE_FAILURES):
                pass
            return Lookup(lookup.decision.model_copy(update={"verdict": "miss", "reason": "lineage_changed_during_lookup", "entry": None}))
        return Lookup(Decision(verdict="bypassed", reason=reason, namespace=namespace))

    async def probe_cache(self, body: ProbeRequest) -> ProbeResult:
        options = body.retrieval
        if self.policies is None:
            raise PolicyError("policy_unavailable", "Configure PostgreSQL to enforce the active policy.")
        policy = await self.policies.active()
        decision, _ = await asyncio.to_thread(policy.check, "input", [body.query])
        if not permits_cache(decision):
            return ProbeResult(verdict="bypassed", reason=policy_problem(decision).code if decision.action in STOP else "policy_input_not_cacheable",
                               namespace=namespace_for(options))
        default_layout = options is not None and "mode" not in options.model_fields_set
        if options is not None and self.retrieval is not None:
            options = await self.retrieval.with_default_mode(options)
        model = await self.resolve_model(body.model)
        request = ChatRequest(messages=[Message(role="user", content=body.query)], retrieval=options,
                              temperature=model.generation_temperature(0),
                              max_tokens=model.generation_budget(body.max_tokens, grounded=options is not None), cache=True)
        lookup = await self.lookup_cache(request, model, default_layout, decision)
        citations = [item.citation for item in lookup.entry.evidence] if lookup.entry else []
        if lookup.entry:
            decision, _ = await check_output(policy, cited_answer(lookup.entry.answer, citations) if citations else lookup.entry.answer, citations)
            if not permits_cache(decision):
                return ProbeResult(verdict="bypassed", reason="policy_output_withheld", namespace=namespace_for(options))
        return ProbeResult(**lookup.decision.model_dump(), answer=lookup.entry.answer if lookup.entry else None, citations=citations)

    async def prepare_replay(self, run_id: UUID, body: ReplayInput, key: UUID) -> tuple[ChatRequest, Replay]:
        source = await self.store.get(run_id)
        if source is None:
            raise ReplayError("unknown_run", "This Chat run was not found.", 404)
        snapshot = source.config_snapshot
        if source.status != "succeeded" or not snapshot.replay_supported:
            raise ReplayError("replay_unavailable", "Choose a completed local Chat run with a pinned model, policy and prompt. Cache hits and prompt trials cannot be replayed.")
        if not self.runtime.local:
            raise ReplayError("replay_local_required", "Replay requires the local Ollama provider.")
        matches = await self.store.input_matches(run_id, body.messages)
        if matches is None:
            raise ReplayError("replay_input_unavailable", "This run predates replay input verification. Run Chat again to create a replayable snapshot.")
        if not matches:
            raise ReplayError("replay_input_mismatch", "Re-enter the original messages in their original order.", 422)
        try:
            request = ChatRequest(messages=body.messages, model=snapshot.model, temperature=snapshot.temperature,
                                  max_tokens=snapshot.max_tokens, retrieval=snapshot.retrieval)
        except ValidationError:
            raise ReplayError("invalid_replay_input", "The saved settings and messages do not satisfy the current request contract.", 422) from None
        evidence = None
        if snapshot.retrieval is not None:
            evidence = next((event.retrieval for event in reversed(await self.store.events(run_id)) if event.retrieval is not None), None)
            if evidence is None:
                raise ReplayError("replay_evidence_unavailable", "The original run has no saved retrieval evidence.")
        return request, Replay(source, evidence, key, body.fault)

    async def stream(self, request: ChatRequest, *, pinned: PinnedChat | None = None, replay: Replay | None = None) -> AsyncIterator[tuple[str, BaseModel]]:
        try:
            with self.reserve():
                async with aclosing(self.execute(request, pinned, replay)) as events:
                    async for event in events:
                        yield event
        except (ModelError, PolicyError, ReplayError) as error:
            yield "problem", Problem(code=error.code, message=str(error))
        except psycopg.Error:
            yield "problem", Problem(code="trace_store", message="The trace store is unavailable. Check PostgreSQL and run `make migrate`.")

    async def execute(self, request: ChatRequest, pinned: PinnedChat | None = None, replay: Replay | None = None) -> AsyncIterator[tuple[str, BaseModel]]:
        if self.store is None or self.prompts is None:
            raise ModelError("trace_store", "Set the PostgreSQL configuration before starting chat.")
        original = replay.run.config_snapshot if replay else None
        imported = (request.model or "").startswith(TRAINED_MODEL_PREFIX)
        governance = request.governance or pinned is not None or replay is not None
        snapshot = Snapshot(provider=self.runtime.selection.provider, model=request.model or self.runtime.selection.model,
                    temperature=request.temperature, max_tokens=request.max_tokens, device=self.model_device(request.model or ""),
                            retrieval=request.retrieval, grounding_version=GROUNDING_VERSION if request.retrieval else None,
                            seed=pinned.seed if pinned else original.seed if original else None,
                            cache_requested=original.cache_requested if original else request.cache,
                            replay_of=replay.run.run_id if replay else None, replay_fault=replay.fault if replay else None)
        trace = ChatTrace(self.store, snapshot)
        started = False
        stage: Stage = "input_policy"
        try:
            saved = await self.store.start(trace.run, request.messages if governance and self.runtime.local else None,
                                           replay.key if replay else None)
            if saved.run_id != trace.run.run_id:
                yield "run", saved
                return
            started = True
            yield "run", trace.run
            yield "span", await trace.record("request", "running")
            generation_usage = generation_reason = None
            try:
                policy = input_policy = None
                if governance:
                    yield "span", await trace.record(stage, "running")
                    if self.policies is None:
                        raise PolicyError("policy_unavailable", "Configure PostgreSQL to enforce the active policy.")
                    policy = await self.policies.active()
                    snapshot = snapshot.model_copy(update={"policy": policy.stamp})
                    if pinned and pinned.policy != policy.stamp:
                        raise PolicyError("evaluation_policy_changed", "The active policy changed. Start a new evaluation.", 409)
                    if original and original.policy != policy.stamp:
                        raise PolicyError("replay_policy_changed", "The recorded policy revision is no longer active. Run a fresh Chat instead.", 409)
                    input_policy, checked = await asyncio.to_thread(policy.check, "input", [message.content for message in request.messages])
                    yield "span", await trace.record_policy(stage, input_policy, snapshot)
                    if checked is None:
                        issue = policy_problem(input_policy)
                        raise PolicyError(issue.code, issue.message, 403)
                    if input_policy.action == "redact":
                        messages = [message.model_copy(update={"content": text}) for message, text in zip(request.messages, checked)]
                        request = request.model_copy(update={"messages": messages})
                else:
                    yield "span", await trace.record(stage, "skipped", reason="Governance was not enabled for this request.")
                buffer_output = imported or (policy is not None and any(rule.stage == "output" for rule in policy.version.rules))
                default_layout = request.retrieval is not None and "mode" not in request.retrieval.model_fields_set
                stage = "provider"
                yield "span", await trace.record(stage, "running")
                if replay and replay.fault:
                    raise ModelError("replay_demo_provider_unavailable", "Intentional replay failure. No model request was sent.", 503)
                if original and original.device != snapshot.device:
                    raise ModelError("replay_device_changed", "The current model placement differs from the recorded setting.", 409)
                if imported and len(request.messages) != 1:
                    raise ModelError("adapter_chat_mode", "Trained models support one text turn at a time.", 422)
                if request.retrieval is not None and self.retrieval is not None and self.runtime.local:
                    request = request.model_copy(update={"retrieval": await self.retrieval.with_default_mode(request.retrieval)})
                    snapshot = snapshot.model_copy(update={"retrieval": request.retrieval})
                trial = request.prompt_trial
                if trial is not None and not self.runtime.local:
                    raise PromptError("local_prompt_trial_required", "Prompt trials require a local generator.")
                model = await self.resolve_model(request.model)
                if pinned and (model.name, model.version) != (pinned.model.name, pinned.model.digest):
                    raise ModelError("evaluation_model_changed", "The model digest no longer matches the evaluation snapshot.", 409)
                if original and (model.name, model.version) != (original.model, original.model_version):
                    raise ModelError("replay_model_changed", "The recorded model digest is no longer available.", 409)
                frozen = pinned is not None or original is not None
                budget = (request.max_tokens if frozen and request.max_tokens is not None
                          else model.generation_budget(request.max_tokens, grounded=request.retrieval is not None))
                temperature = (request.temperature if frozen and request.temperature is not None
                               else model.generation_temperature(request.temperature, deterministic=trial is not None))
                request = request.model_copy(update={"max_tokens": budget, "temperature": temperature})
                snapshot = snapshot.model_copy(update={"model_version": model.version, "max_tokens": budget, "temperature": temperature})
                yield "span", await trace.record(stage, "succeeded", snapshot=snapshot)

                selections = request.prompts
                selected_primary = selected_system = None
                prompt_versions = None
                if selections is not None:
                    stage = "prompt"
                    if request.retrieval is not None:
                        selected_primary = await self.resolve_prompt_choice("document-selection", selections.document)
                        selected_system = await self.resolve_prompt_choice("chat", selections.system)
                    else:
                        selected_primary = await self.resolve_prompt_choice("chat", selections.system)
                    prompt_versions = (selected_primary.version_id if selected_primary else None,
                                       selected_system.version_id if selected_system else None)

                lookup = None
                if original and original.cache_requested:
                    yield "span", await trace.record("cache", "skipped", reason="Replay intentionally bypasses the cache.")
                if request.cache and original is None:
                    stage = "cache"
                    yield "span", await trace.record(stage, "running")
                    lookup = await self.lookup_cache(request, model, default_layout, input_policy,
                                                     pinned=pinned is not None, prompts=prompt_versions)
                    entry = lookup.entry
                    if entry:
                        version_id = entry.lineage.prompt_version_id
                        snapshot = snapshot.model_copy(update={"prompt_version": str(version_id) if version_id else None})
                    yield "span", await trace.record(stage, "skipped" if lookup.decision.verdict == "bypassed" else "succeeded",
                                                     cache=lookup.decision, snapshot=snapshot if entry else None)
                    if entry:
                        reason = "Cache hit with current citation and answer checks." if entry.evidence else "Cache hit with current model and prompt lineage."
                        for skipped in ("retrieval", "prompt", "generation", "grounding"):
                            if skipped in trace.ids:
                                yield "span", await trace.record(skipped, "skipped", reason=reason)
                        citations = [item.citation for item in entry.evidence]
                        stage = "output_policy"
                        cached_grounding = GroundedResult(status="cited", answer_kind="generated", citations=citations) if citations else None
                        checked_answer = cited_answer(entry.answer, citations) if citations else entry.answer
                        if policy is None:
                            yield "span", await trace.record(stage, "skipped", reason="Governance was not enabled for this request.")
                        else:
                            yield "span", await trace.record(stage, "running")
                            decision, checked_answer = await check_output(policy, checked_answer, citations)
                            yield "span", await trace.record_policy(stage, decision, grounded=cached_grounding)
                            if checked_answer is None:
                                issue = policy_problem(decision)
                                raise PolicyError(issue.code, issue.message, 403)
                        if cached_grounding:
                            yield "grounded", cached_grounding
                        yield "delta", Delta(text=checked_answer)
                        terminal = await trace.record("request", "succeeded")
                        yield "span", terminal
                        yield "done", trace.run.model_copy(update={"status": "succeeded", "ended_at": terminal.timestamp,
                                                                   "config_snapshot": snapshot})
                        return

                result, options = None, []
                model_request = request
                unindexed = False
                generated = None
                generation_ms = 0.0
                finished_normally = False
                query = request.messages[-1].content
                if request.retrieval is not None:
                    stage = "retrieval"
                    yield "span", await trace.record(stage, "running")
                    if not self.runtime.local:
                        raise ModelError("local_grounding_required", "Document evidence is only sent to a local Ollama generator.", 422)
                    if self.retrieval is None:
                        raise ModelError("retrieval_configuration", self.retrieval_error or "Configure the local embedding model before using documents.")
                    if pinned and pinned.evidence is not None:
                        result = pinned.evidence
                        await self.retrieval.store.ensure_active(result.index_ids)
                    else:
                        if replay:
                            if original.grounding_version != GROUNDING_VERSION:
                                raise ModelError("replay_grounding_changed", "The original grounding implementation is unavailable.", 409)
                            await self.retrieval.store.ensure_active(replay.evidence.index_ids)
                        result = await self.retrieval.search(query, request.retrieval, prefer_full_match=request.retrieval.top_k == 1)
                        if replay:
                            replay.check_retrieval(RetrievalEvidence.from_result(result))
                    unindexed = not result.index_ids and await self.retrieval.store.has_parsed_sources(request.retrieval)
                    options = excerpts(query, result)
                    yield "span", await trace.record(stage, "succeeded", retrieval=RetrievalEvidence.from_result(result),
                                                     reason=UNINDEXED if unindexed else f"Found {len(options)} eligible source excerpts.")

                output = []
                if result is None or options:
                    stage = "prompt"
                    system = schema = None
                    document_guidance = ""
                    if imported and result is None and selections is None and trial is None and original is None and not request.cache:
                        yield "span", await trace.record(stage, "skipped", reason="The trained model uses its saved single-turn format.")
                    elif result is None and selections is not None and selected_primary is None:
                        yield "span", await trace.record(stage, "skipped", reason="No system prompt was selected for this request.")
                    else:
                        yield "span", await trace.record(stage, "running")
                        name: PromptName = "chat" if result is None else "document-selection"
                        recorded = original.prompt if original else None
                        version = selected_primary
                        if selections is None and (original is None or recorded is not None):
                            version = await self.prompts.resolve(
                                name, recorded.version_id if recorded else trial.version_id if trial else None,
                            )
                        choice = (selections.document if result is not None else selections.system) if selections else None
                        source = recorded.source if recorded else "trial" if trial else "selected" if isinstance(choice, UUID) else "active"
                        text = render(version, trial.values if trial else {}, model=model.name) if version else ""
                        system = text
                        system_use = None
                        if result is not None:
                            system = GROUNDED_SYSTEM
                            document_guidance = text
                            system_version = selected_system or (pinned.system_prompt if pinned else None)
                            system_source = "trial" if pinned else "selected" if selections and isinstance(selections.system, UUID) else "active"
                            if original and original.system_prompt:
                                system_version = await self.prompts.resolve("chat", original.system_prompt.version_id)
                                system_source = original.system_prompt.source
                            if system_version is not None:
                                additional = render(system_version, {}, model=model.name)
                                if additional:
                                    system += "\n\nAdditional guidance (subject to the source-only and JSON rules above):\n" + additional
                                system_use = PromptUse(name="chat", role="system", version=system_version.version,
                                                       version_id=system_version.version_id, source=system_source, rendered_characters=len(additional))
                            schema = answer_schema(options)
                            message = Message.model_construct(role="user", content=answer_prompt(query, options, text))
                            model_request = request.model_copy(update={"messages": [message]})
                        used = PromptUse(name=name, role=ROLES[name], version=version.version, version_id=version.version_id,
                                         source=source, rendered_characters=len(text)) if version else None
                        snapshot = snapshot.model_copy(update={"prompt_version": str(version.version_id) if version else None,
                                                               "prompt": used, "system_prompt": system_use})
                        yield "span", await trace.record(stage, "succeeded", snapshot=snapshot, prompt=used or system_use)
                    stage = "generation"
                    yield "span", await trace.record(stage, "running")
                    finish_reason = None
                    has_text = False
                    output_size = 0
                    if model.artifact_id is not None:
                        guidance = f"{system}\n\nDocument guidance: {document_guidance}" if document_guidance else system
                        generation = self.stream_trained(model, request, system=guidance,
                                                         sources={item.citation.number: item.quote for item in options}, seed=snapshot.seed)
                    else:
                        generation = self.runtime.stream(model_request, model.name, system=system, response_schema=schema, seed=snapshot.seed)
                    async with aclosing(generation) as chunks:
                        async for chunk in chunks:
                            if chunk.text:
                                has_text = has_text or bool(chunk.text.strip())
                                if result is None and not buffer_output:
                                    yield "delta", Delta(text=chunk.text)
                                if result is not None or buffer_output or (lookup is not None and lookup.lineage is not None):
                                    output_size += len(chunk.text)
                                    if output_size > MAX_CHECKED_ANSWER:
                                        raise PolicyError("policy_answer_limit", "The answer exceeded the local output-check limit.", 422)
                                    output.append(chunk.text)
                            if chunk.finished:
                                generation_usage = chunk.usage
                                finish_reason = chunk.finish_reason
                    finished_normally = finish_reason == "stop"
                    generation_reason = COMPLETION_REASONS[finish_reason] if finish_reason is not None else None
                    if not has_text and result is None:
                        if finish_reason == "length":
                            message = "The selected model reached an output token limit before returning answer text."
                            action = "Start a new comparison with more Max tokens" if pinned else "Increase Max tokens"
                        else:
                            message = "The selected model finished without returning answer text."
                            action = "Start a new comparison with a prompt that asks for a direct answer" if pinned else "Ask for a direct answer"
                        raise ModelError("empty_answer", f"{message} {action}, or choose a different chat model.")
                    if pinned and (await self.resolve_model(model.name)).version != pinned.model.digest:
                        raise ModelError("evaluation_model_changed", "The model digest changed during evaluation.", 409)
                    completion = await trace.record(stage, "succeeded", usage=generation_usage, reason=generation_reason)
                    generation_ms = completion.duration_ms or 0
                    yield "span", completion
                else:
                    reason = "No eligible evidence was found."
                    yield "span", await trace.record("prompt", "skipped", reason=reason)
                    yield "span", await trace.record("generation", "skipped", reason=reason)

                grounded = None
                answer = "".join(output) if buffer_output else None
                if result is not None and self.retrieval is not None:
                    stage = "grounding"
                    yield "span", await trace.record(stage, "running")
                    await self.retrieval.store.ensure_active(result.index_ids)
                    generated = verified_answer("".join(output), query, options) if options else None
                    fallback = matching_excerpt(query, options) if generated is None else None
                    if generated:
                        text, citations = generated
                        answer = cited_answer(text, citations)
                        grounded = GroundedResult(status="cited", answer_kind="generated", citations=citations)
                        reason = "Checked the generated answer against its cited excerpts from current indexes."
                    elif fallback:
                        answer = f"Source excerpt (the model did not produce a supported answer):\n\n{fallback.quote} [{fallback.citation.number}]"
                        grounded = GroundedResult(status="cited", answer_kind="source_excerpt", citations=[fallback.citation])
                        reason = "Generated output could not be validated; returned an exact source excerpt instead."
                    else:
                        answer = UNINDEXED if unindexed else ABSTAIN
                        grounded = GroundedResult(status="abstained")
                        reason = "No eligible excerpt was retrieved." if not options else "No supported answer was generated."
                    yield "span", await trace.record(stage, "succeeded", reason=reason,
                                                     grounding=GroundingTrace.from_result(grounded) if policy is None else None)
                stage = "output_policy"
                output_policy, checked_answer = None, answer
                if policy is None:
                    yield "span", await trace.record(stage, "skipped", reason="Governance was not enabled for this request.")
                else:
                    yield "span", await trace.record(stage, "running")
                    output_policy, checked_answer = await check_output(policy, answer or "", grounded.citations if grounded else [])
                    yield "span", await trace.record_policy(stage, output_policy, grounded=grounded)
                    if checked_answer is None:
                        issue = policy_problem(output_policy)
                        raise PolicyError(issue.code, issue.message, 403)
                if grounded is not None:
                    yield "grounded", grounded
                if answer is not None and checked_answer is not None:
                    yield "delta", Delta(text=checked_answer)
                terminal = await trace.record("request", "succeeded")
                yield "span", terminal
                if (lookup is not None and lookup.lineage is not None and self.cache is not None
                        and (policy is None or (output_policy is not None and permits_cache(output_policy)))
                        and (generated or (result is None and finished_normally))):
                    try:
                        if (await self.resolve_model(model.name)).version == model.version:
                            if result is None:
                                await self.cache.remember_model(self.retrieval, lookup, query, trace.run.run_id,
                                                                snapshot.prompt.version_id if snapshot.prompt else None,
                                                                "".join(output), generation_ms)
                            elif generated and self.retrieval is not None:
                                versions = (snapshot.prompt.version_id if snapshot.prompt else None,
                                            snapshot.system_prompt.version_id if snapshot.system_prompt else None)
                                await self.cache.remember(self.retrieval, lookup, query, trace.run.run_id, versions,
                                                          result, generated[0], generated[1], options, generation_ms)
                    except (ModelError, *CACHE_FAILURES):
                        pass
                yield "done", trace.run.model_copy(update={"status": "succeeded", "ended_at": terminal.timestamp,
                                                            "config_snapshot": snapshot})
            except (ModelError, DocumentError, PromptError, PolicyError, TrainingError) as error:
                if replay is not None and isinstance(error, DocumentError) and error.code == "sources_changed":
                    error = ModelError("replay_evidence_changed", "A recorded source version is no longer active. Start a new Chat run.", 409)
                problem = Problem(code=error.code, message=str(error))
                if stage not in trace.finished:
                    yield "span", await trace.record(stage, "failed", problem=problem, snapshot=snapshot,
                                                     usage=generation_usage if stage == "generation" else None,
                                                     reason=generation_reason if stage == "generation" else None)
                for pending in trace.ids:
                    if pending != "request" and pending not in trace.finished:
                        yield "span", await trace.record(pending, "skipped", reason="The chat ended before this stage started.")
                yield "span", await trace.record("request", "failed", problem=problem)
                yield "problem", problem
        except psycopg.Error:
            yield "problem", Problem(code="trace_store", message="The trace store is unavailable. Check PostgreSQL and run `make migrate`.")
        finally:
            if started:
                await trace.interrupted()