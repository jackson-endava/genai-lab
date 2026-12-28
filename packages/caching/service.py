import asyncio
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import timedelta
from json import dumps
from math import isfinite
from uuid import UUID

import psycopg
from redis.exceptions import RedisError

from packages.caching.contracts import CacheError, CacheEvidence, CacheStats, CandidateCheck, Decision, Entry, EntryRemoval, Lineage, Namespace, PromptVersions
from packages.caching.eligibility import EQUIVALENCE_VERSION, equivalence, model_answer_ok, model_question, private_text, signature
from packages.caching.store import CacheStore, digest, entry_id, exact_key, now
from packages.core.settings import number
from packages.documents.files import DocumentError
from packages.retrieval.contracts import RETRIEVAL_VERSION, Citation, ModelIdentity, SearchOptions, SearchResult
from packages.retrieval.grounding import ANSWER_FRAMING, GROUNDING_VERSION, QUESTION_FRAMING, Excerpt, evidence_terms, grounding_terms, verified_answer
from packages.retrieval.runtime import RetrievalRuntime
from packages.retrieval.search import SearchService


MINIMUM_SIMILARITY = 0.90
CACHE_FAILURES = (CacheError, DocumentError, RedisError, psycopg.Error, asyncio.TimeoutError, ValueError)


def namespace_for(options: SearchOptions | None) -> Namespace:
    if options is None:
        return "chat:local"
    if options.document_id is not None:
        return f"rag:document:{options.document_id}"
    return f"rag:source:{options.source}" if options.source else "rag:all"


def query_frame(question: str) -> tuple[str, str] | None:
    frame = signature(question)
    return (frame[0], digest(frame[1])) if frame else None


def mismatches(current: Lineage, stored: Lineage) -> list[str]:
    changed = [name for name in Lineage.model_fields if name != "revisions" and getattr(current, name) != getattr(stored, name)]
    return changed + [f"revision:{name}" for name in sorted(current.revisions.keys() | stored.revisions.keys())
                      if current.revisions.get(name) != stored.revisions.get(name)]


@dataclass(frozen=True)
class Lookup:
    decision: Decision
    lineage: Lineage | None = None
    vector: list[float] | None = None
    entry: Entry | None = None


class CacheService:
    def __init__(self, store: CacheStore, environment: Mapping[str, str]):
        enabled = (environment.get("CACHE_ENABLED") or "0").strip()
        if enabled not in {"0", "1"}:
            raise ValueError("CACHE_ENABLED must be 0 or 1.")
        self.enabled = enabled == "1"
        self.ttl = number(environment, "CACHE_TTL_SECONDS", 900, 86400)
        self.capacity = number(environment, "CACHE_MAX_ENTRIES", 128, 512)
        self.qdrant_port = environment.get("QDRANT_PORT") or "6333"
        self.store = store

    async def context(self, search: SearchService | None, options: SearchOptions | None, model: ModelIdentity,
                      device: str, max_tokens: int, default_layout: bool, prompts: PromptVersions | None = None,
                      *, governed: bool = True) -> Lineage | None:
        namespace = namespace_for(options)
        route = "chat" if options is None else "document-selection"
        revision_route = "chat" if prompts is not None and prompts[0] is None else route
        instance, active_prompt, mode, revisions = await self.store.state(
            namespace, default_layout, revision_route, system_prompt=bool(prompts and prompts[1]),
        )
        if not governed:
            revisions.pop("policy:active", None)
        prompt, system = prompts if prompts is not None else (active_prompt, None)
        if options is None:
            embedding = None
            if search is not None:
                try:
                    embedding = await asyncio.wait_for(search.runtime.identify(), timeout=3)
                except (DocumentError, asyncio.TimeoutError):
                    pass
            return Lineage(instance_id=instance, namespace=namespace, prompt_version_id=prompt, model=model, model_device=device,
                           temperature=0, max_tokens=max_tokens, route="chat", access="local-model-v1", policy="phase-07-model-answer-v1",
                           embedding=embedding, embedding_device=search.runtime.device if embedding and search else None,
                           revisions=revisions, equivalence_version=EQUIVALENCE_VERSION)
        if search is None:
            return None
        if default_layout and mode != options.mode:
            raise CacheError("cache_layout_changed", "The default chunk layout changed during cache lookup.")
        embedding = await search.runtime.identify()
        indexes = await search.store.active(options, embedding)
        if not indexes:
            return None
        reranker = None
        if options.rerank:
            info = await search.reranker.status()
            if not info.enabled or not info.available or not info.revision:
                raise CacheError("cache_reranker_unavailable", "The selected reranker is unavailable.")
            reranker = ModelIdentity(name=info.name, digest=info.revision)
        return Lineage(instance_id=instance, namespace=namespace, prompt_version_id=prompt, model=model, model_device=device,
                       system_prompt_version_id=system, policy="phase-07-local-grounded-v1",
                       temperature=0, max_tokens=max_tokens, retrieval=options, embedding=embedding,
                       embedding_device=search.runtime.device, reranker=reranker,
                       indexes={index.info.index_id: index.info.version_id for index in indexes},
                       revisions=revisions,
                       grounding_version=GROUNDING_VERSION, retrieval_version=RETRIEVAL_VERSION, equivalence_version=EQUIVALENCE_VERSION)

    async def fresh(self, search: SearchService | None, lineage: Lineage) -> bool:
        current = await self.context(search, lineage.retrieval, lineage.model, lineage.model_device,
                                     lineage.max_tokens, "rag:default-layout" in lineage.revisions,
                                     (lineage.prompt_version_id, lineage.system_prompt_version_id),
                                     governed="policy:active" in lineage.revisions)
        return current == lineage

    async def still_cached(self, entry: Entry) -> bool:
        current = await self.store.read(entry.lineage.instance_id, [entry.entry_id])
        return current.get(entry.entry_id) == entry

    async def delete_entry(self, identifier: UUID) -> EntryRemoval:
        instance = await self.store.instance()
        try:
            cutoff = await self.store.remove_entry(instance, identifier)
        except RedisError:
            raise CacheError("cache_unavailable", "Redis is unavailable; the cache entry could not be removed.") from None
        cleaned = False
        try:
            runtime = RetrievalRuntime({"QDRANT_PORT": self.qdrant_port})
            try:
                await asyncio.wait_for(self.store.remove_candidates(runtime, instance, identifier, cutoff), timeout=8)
                cleaned = True
            finally:
                await runtime.close()
        except (CacheError, DocumentError, asyncio.TimeoutError):
            pass
        return EntryRemoval(entry_id=identifier, semantic_cleanup_complete=cleaned)

    async def valid(self, search: SearchService | None, query: str, entry: Entry, *, semantic: bool) -> bool:
        if (private_text(entry.answer) or entry.entry_id != entry_id(entry.exact_key) or
                entry.namespace != entry.lineage.namespace or entry.expires_at <= now()):
            return False
        if entry.lineage.route == "chat":
            return not entry.evidence and model_answer_ok(query, entry.answer, semantic=semantic)
        if search is None or not entry.evidence:
            return False
        options = []
        for item in entry.evidence:
            citation = item.citation
            if entry.lineage.indexes.get(citation.index_id) != citation.version_id:
                return False
            quote = await search.store.citation_text(citation)
            if quote is None or digest(quote) != item.quote_hash or private_text(quote):
                return False
            options.append(Excerpt(quote, citation, item.field))
        raw = dumps({"answer": entry.answer, "citations": [item.citation.number for item in entry.evidence]})
        validated = verified_answer(raw, query, options)
        return validated is not None and validated[1] == [item.citation for item in entry.evidence]

    async def lookup(self, search: SearchService | None, query: str, options: SearchOptions | None, model: ModelIdentity,
                     device: str, max_tokens: int, default_layout: bool, *, policy_revision: int | None,
                     prompts: PromptVersions | None = None) -> Lookup:
        namespace = namespace_for(options)
        if not self.enabled or len(query) > 480 or private_text(query):
            reason = "cache_disabled" if not self.enabled else "private_or_oversized_input"
            return Lookup(Decision(verdict="bypassed", reason=reason, namespace=namespace))
        try:
            return await asyncio.wait_for(self.search(search, query, options, model, device, max_tokens, default_layout, policy_revision, prompts), timeout=12)
        except CACHE_FAILURES as error:
            reason = error.code if isinstance(error, CacheError) else "cache_unavailable"
            return Lookup(Decision(verdict="miss", reason=reason, namespace=namespace))

    async def search(self, search: SearchService | None, query: str, options: SearchOptions | None, model: ModelIdentity,
                     device: str, max_tokens: int, default_layout: bool, policy_revision: int | None, prompts: PromptVersions | None) -> Lookup:
        lineage = await self.context(search, options, model, device, max_tokens, default_layout, prompts,
                                     governed=policy_revision is not None)
        if lineage is None:
            return Lookup(Decision(verdict="miss", reason="no_current_index", namespace=namespace_for(options)))
        if lineage.revisions.get("policy:active") != policy_revision:
            return Lookup(Decision(verdict="bypassed", reason="policy_changed_during_lookup", namespace=lineage.namespace))
        key = exact_key(query, lineage)
        identifier = entry_id(key)
        checks: list[CandidateCheck] = []
        frame = query_frame(query) if options is not None or model_question(query) else None

        def result(verdict, reason, *, vector=None, entry=None):
            return Lookup(Decision(verdict=verdict, reason=reason, namespace=lineage.namespace, exact_key=key,
                                   candidates=checks, entry=entry.info() if entry else None), lineage, vector, entry)

        async def inspect(candidate: Entry | None, candidate_id: UUID, similarity: float | None) -> str:
            if candidate is None:
                checks.append(CandidateCheck(entry_id=candidate_id, similarity=similarity, verdict="expired_or_missing"))
                return "expired_or_missing"
            changed = mismatches(lineage, candidate.lineage)
            reason = "eligible"
            if changed:
                reason = "incompatible_lineage"
            elif similarity is None and candidate.exact_key != key:
                reason = "invalid_exact_key"
            elif similarity is not None and (not isfinite(similarity) or similarity < MINIMUM_SIMILARITY):
                reason = "below_similarity_threshold"
            elif similarity is not None and (match := equivalence(frame, candidate.frame)) != "equivalent_frame":
                reason = match
            elif not await self.valid(search, query, candidate, semantic=similarity is not None):
                reason = "citation_or_output_invalid"
            elif not await self.fresh(search, lineage) or candidate.expires_at <= now():
                reason = "lineage_changed_during_lookup"
            elif not await self.still_cached(candidate):
                reason = "entry_removed_during_lookup"
            checks.append(CandidateCheck(entry_id=candidate_id, similarity=similarity if similarity is None or isfinite(similarity) else None,
                                         verdict=reason, mismatches=changed, remaining_seconds=max(0, int((candidate.expires_at - now()).total_seconds()))))
            return reason

        exact = (await self.store.read(lineage.instance_id, [identifier])).get(identifier)
        if exact is not None and await inspect(exact, identifier, None) == "eligible":
            return result("exact_hit", "exact_key_and_current_model" if options is None else "exact_key_and_current_evidence", entry=exact)
        if frame is None:
            return result("miss", "no_equivalent_question_frame")
        if search is None or lineage.embedding is None:
            return result("miss", "no_exact_answer_semantic_unavailable")
        try:
            vector, = await search.runtime.embed([query], timeout=5)
            points = [(point, score) for point, score in await self.store.nearest(search.runtime, lineage, vector) if point != identifier]
        except (CacheError, DocumentError):
            return result("miss", "semantic_search_unavailable")
        entries = await self.store.read(lineage.instance_id, [point for point, _ in points])
        for point, score in points:
            candidate = entries.get(point)
            if await inspect(candidate, point, score) == "eligible":
                return result("semantic_hit", "equivalent_frame_and_current_model" if options is None else "equivalent_frame_and_current_evidence",
                              entry=candidate)
        return result("miss", "no_eligible_candidate" if checks else "no_cached_answer", vector=vector)

    async def remember(self, search: SearchService, lookup: Lookup, query: str, run_id: UUID, prompts: PromptVersions,
                       result: SearchResult, answer: str, citations: list[Citation], options: list[Excerpt], generation_ms: float) -> None:
        lineage = lookup.lineage
        if lineage is None or prompts != (lineage.prompt_version_id, lineage.system_prompt_version_id) or private_text(answer):
            return
        if (set(result.index_ids) != lineage.indexes.keys() or result.embedding != lineage.embedding or
                result.config != lineage.retrieval or (lineage.reranker and
                    (result.reranker_model, result.reranker_revision) != (lineage.reranker.name, lineage.reranker.digest))):
            return
        if any(lineage.indexes.get(item.citation.index_id) != item.citation.version_id or private_text(item.quote) for item in options):
            return
        excerpts = {item.citation.number: item for item in options}
        cited = [excerpts[item.number] for item in citations]
        if not cited:
            return
        source_terms = grounding_terms("\n".join(item.quote for item in cited))
        if (not evidence_terms(query) <= source_terms or
            grounding_terms(answer) - grounding_terms(query) - source_terms - QUESTION_FRAMING - ANSWER_FRAMING):
            return
        evidence = [CacheEvidence(citation=item.citation, quote_hash=digest(item.quote), field=item.field) for item in cited]
        await self.save(search, lookup, lineage, query, run_id, answer, generation_ms, evidence)

    async def remember_model(self, search: SearchService | None, lookup: Lookup, query: str, run_id: UUID, prompt_version: UUID | None,
                             answer: str, generation_ms: float) -> None:
        lineage = lookup.lineage
        if (lineage is not None and lineage.route == "chat" and prompt_version == lineage.prompt_version_id and
                1 <= len(answer.strip()) <= 4000 and model_answer_ok(query, answer)):
            await self.save(search, lookup, lineage, query, run_id, answer, generation_ms, [])

    async def save(self, search: SearchService | None, lookup: Lookup, lineage: Lineage, query: str, run_id: UUID,
                   answer: str, generation_ms: float, evidence: list[CacheEvidence]) -> None:
        created = now()
        key = exact_key(query, lineage)
        entry = Entry(entry_id=entry_id(key), exact_key=key, namespace=lineage.namespace, origin_run_id=run_id,
                      lineage=lineage, created_at=created, expires_at=created + timedelta(seconds=self.ttl),
                      generation_ms=generation_ms, answer=answer, frame=query_frame(query), evidence=evidence)

        async def persist():
            if (await self.fresh(search, lineage) and await self.store.write(entry, self.ttl, self.capacity) and
                    lookup.vector is not None and search is not None):
                await self.store.index(search.runtime, entry, lookup.vector)

        try:
            await asyncio.wait_for(persist(), timeout=8)
        except CACHE_FAILURES:
            return

    async def stats(self) -> CacheStats:
        invalidations, recent = await self.store.history()
        error = None
        try:
            entries = [item.info() for item in await self.store.entries(self.capacity)]
        except (RedisError, ValueError):
            entries, error = [], "The local Redis cache is unavailable. Chat can still run without cache reuse."
        counts = {name: sum(item.decision.verdict == name for item in recent) for name in ("exact_hit", "semantic_hit", "miss", "bypassed")}
        return CacheStats(enabled=self.enabled, ttl_seconds=self.ttl, minimum_similarity=MINIMUM_SIMILARITY, capacity=self.capacity,
                          saved_generation_ms=sum(item.decision.entry.generation_ms for item in recent if item.decision.entry),
                          exact_hits=counts["exact_hit"], semantic_hits=counts["semantic_hit"], misses=counts["miss"],
                          bypasses=counts["bypassed"], entries=entries, invalidations=invalidations, recent=recent, error=error)