import resource
import sys
from datetime import datetime, timedelta, timezone
from uuid import UUID

from packages.caching.contracts import Invalidation
from packages.observability.contracts import OperationsStatus, Snapshot, TraceFields, WorkflowDetail, WorkflowEvent, WorkflowRun
from packages.observability.store import WORKFLOW_RUNS, TraceStore


EVENT_LIMIT = 200


async def status(traces: TraceStore, training_ready: bool) -> OperationsStatus:
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return OperationsStatus(document_worker=await traces.worker_heartbeat(), training_ready=training_ready,
                            api_cpu_seconds=usage.ru_utime + usage.ru_stime,
                            api_peak_rss_bytes=usage.ru_maxrss * 1024 if sys.platform == "linux" else None)


def otlp_trace(detail: WorkflowDetail) -> dict:
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    microsecond = timedelta(microseconds=1)
    starts = {event.span_id: event.timestamp for event in detail.events if event.span_id and event.status == "running"}
    spans = []
    for event in detail.events:
        if detail.run.trace_id is None or event.span_id not in starts or event.status not in {"succeeded", "failed", "cancelled"}:
            continue
        start = starts[event.span_id]
        if event.timestamp < start:
            continue
        attributes = {"workflow.kind": detail.run.kind, "workflow.run_id": str(detail.run.run_id), "workflow.status": event.status}
        if event.problem_code:
            attributes["error.type"] = event.problem_code
        span = {"traceId": detail.run.trace_id.hex, "spanId": event.span_id.hex[:16], "name": event.stage, "kind": 1,
                "startTimeUnixNano": str((start - epoch) // microsecond * 1000),
                "endTimeUnixNano": str((event.timestamp - epoch) // microsecond * 1000),
                "attributes": [{"key": key, "value": {"stringValue": value}} for key, value in attributes.items()],
                "status": {"code": 1 if event.status == "succeeded" else 2 if event.status == "failed" else 0}}
        if event.parent_span_id:
            span["parentSpanId"] = event.parent_span_id.hex[:16]
        spans.append(span)
    return {"resourceSpans": [{"resource": {"attributes": [{"key": "service.name", "value": {"stringValue": "genai-lab"}}]},
                               "scopeSpans": [{"scope": {"name": "genai.lab.operations", "version": "1"}, "spans": spans}]}]} if spans else {"resourceSpans": []}


def fields(**values) -> TraceFields:
    return {key: str(value) if isinstance(value, UUID) else value for key, value in values.items() if value is not None}


def policy_fields(policy: dict | None) -> TraceFields:
    if not policy:
        return {}
    return fields(policy_version_id=policy.get("version_id"), policy_version=policy.get("version"), policy_revision=policy.get("revision"))


def workflow_event(sequence: int, payload: dict, documents: set[UUID], index_ids: set[UUID]) -> WorkflowEvent:
    metadata = payload.get("metadata") or {}
    retrieval = payload.get("retrieval") or {}
    cache = payload.get("cache") or {}
    entry = cache.get("entry") or {}
    lineage = entry.get("lineage") or {}
    indexes = lineage.get("indexes") or {}
    decision = payload.get("policy") or {}
    usage = payload.get("usage") or {}
    grounding = payload.get("grounding") or {}
    delivered = grounding.get("citations") or []
    progress = payload.get("progress") or {}
    citations = retrieval.get("candidates") or []
    documents.update(UUID(candidate["document_id"]) for candidate in citations)
    documents.update(UUID(citation["document_id"]) for citation in delivered)
    index_ids.update(UUID(index) for index in indexes)
    scope = (lineage.get("retrieval") or {}).get("document_id")
    if scope:
        documents.add(UUID(scope))
    if payload.get("document_id"):
        documents.add(UUID(payload["document_id"]))
    values = fields(
        document_id=payload.get("document_id"), before_version_id=payload.get("before_version_id"),
        after_version_id=payload.get("after_version_id"), attempted_version_id=payload.get("attempted_version_id"),
        content_sha256=metadata.get("sha256"), previous_sha256=metadata.get("previous_sha256"),
        index_ids=metadata.get("index_ids") or retrieval.get("index_ids"), outcome=payload.get("outcome"),
        embedding_digest=metadata.get("embedding_digest") or (retrieval.get("embedding") or {}).get("digest"),
        reranker_revision=retrieval.get("reranker_revision"), retrieval_config=retrieval.get("config_version"),
        source_versions=sorted({candidate["version_id"] for candidate in citations}) or None,
        parent_chunks=sorted({candidate["parent_id"] for candidate in citations if candidate.get("parent_id")}) or None,
        retrieval_timings=[f"{name}: {elapsed:.2f} ms" for name, elapsed in sorted((retrieval.get("timings_ms") or {}).items())] or None,
        grounding=grounding.get("status"), answer_kind=grounding.get("answer_kind"),
        delivered_citations=[f"{item['version_id']} / {item['index_id']} / {item['chunk_id']}:{item['start_offset']}-{item['end_offset']}"
                     for item in delivered] or None,
        cache_verdict=cache.get("verdict"), cache_namespace=cache.get("namespace"), cache_origin_run_id=entry.get("origin_run_id"),
        cache_entry_id=entry.get("entry_id"), cached_indexes=sorted(indexes) or None, cached_versions=sorted(set(indexes.values())) or None,
        cache_revisions=[f"{name}: {revision}" for name, revision in sorted((lineage.get("revisions") or {}).items())] or None,
        prompt_version_id=(payload.get("prompt") or {}).get("version_id"), policy_action=decision.get("action"),
        matched_rules=[match["key"] for match in decision.get("matches", [])] or None,
        input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
        loss=progress.get("loss"), epoch=progress.get("epoch"), series=progress.get("series"),
        repetition=payload.get("repetition"),
    ) | policy_fields(decision.get("policy"))
    return WorkflowEvent(sequence=sequence, stage=payload["stage"], status=payload["status"], timestamp=payload["timestamp"],
                         span_id=payload.get("span_id"), parent_span_id=payload.get("parent_span_id"),
                         duration_ms=payload.get("duration_ms"), problem_code=(payload.get("problem") or {}).get("code"), fields=values)


async def workflow_detail(traces: TraceStore, run_id: UUID) -> WorkflowDetail | None:
    documents: set[UUID] = set()
    index_ids: set[UUID] = set()
    async with await traces.connect() as connection:
        row = await (await connection.execute(WORKFLOW_RUNS + "WHERE run_id = %s", (run_id,))).fetchone()
        if row is None:
            return None
        run = WorkflowRun.model_validate(row)
        replay_available = False
        if run.kind == "evaluation":
            source = await (await connection.execute(
                "SELECT route, dataset_version_id, baseline_version_id, candidate_version_id, snapshot, retry_of, problem "
                "FROM lab_evaluation_runs WHERE run_id = %s", (run_id,),
            )).fetchone()
            snapshot = source["snapshot"] or {}
            indexes = snapshot.get("indexes", {})
            index_ids.update(UUID(index) for index in indexes)
            scope = (snapshot.get("retrieval") or {}).get("document_id")
            if scope:
                documents.add(UUID(scope))
            values = fields(route=source["route"], dataset_version_id=source["dataset_version_id"],
                            baseline_version_id=source["baseline_version_id"], candidate_version_id=source["candidate_version_id"],
                            index_versions=[f"{index}: {version}" for index, version in sorted(indexes.items())] or None,
                            model_digest=(snapshot.get("model") or {}).get("digest"), scorer_version=snapshot.get("scorer_version"),
                            problem_code=(source["problem"] or {}).get("code")) | policy_fields(snapshot.get("policy"))
            payloads = [(record["sequence"], record) for record in await (await connection.execute(
                "SELECT sequence, stage, status, timestamp, repetition FROM lab_evaluation_events WHERE run_id = %s "
                "ORDER BY sequence DESC LIMIT %s", (run_id, EVENT_LIMIT + 1),
            )).fetchall()]
        else:
            source = await (await connection.execute(
                "SELECT r.config_snapshot AS snapshot, d.operation, d.retry_of, a.artifact_id, i.run_id IS NOT NULL AS input_recorded FROM lab_runs r "
                "LEFT JOIN lab_document_jobs d USING (run_id) LEFT JOIN lab_training_artifacts a ON a.training_run_id = r.run_id "
                "LEFT JOIN lab_chat_replay_inputs i USING (run_id) "
                "WHERE r.run_id = %s", (run_id,),
            )).fetchone()
            snapshot = source["snapshot"]
            replay_available = (run.kind == "chat" and run.status == "succeeded" and source["input_recorded"]
                                and Snapshot.model_validate(snapshot).replay_supported)
            recipe, dataset = snapshot.get("recipe") or {}, snapshot.get("dataset") or {}
            values = fields(operation=source["operation"] or snapshot.get("operation"), model=snapshot.get("model"),
                            provider=snapshot.get("provider"), model_digest=snapshot.get("model_version"), device=snapshot.get("device"),
                            temperature=snapshot.get("temperature"), max_tokens=snapshot.get("max_tokens"),
                            prompt_version_id=snapshot.get("prompt_version"), grounding_version=snapshot.get("grounding_version"),
                            replay_fault=snapshot.get("replay_fault"),
                            seed=snapshot.get("seed") if run.kind == "chat" else recipe.get("seed"),
                            dataset_digest=dataset.get("digest"), recipe=recipe.get("revision"), base_model=recipe.get("base_model"),
                            artifact_id=source["artifact_id"] or snapshot.get("source_artifact_id")) | policy_fields(snapshot.get("policy"))
            payloads = [(record["sequence"], record["payload"]) for record in await (await connection.execute(
                "SELECT sequence, payload FROM lab_trace_events WHERE run_id = %s ORDER BY sequence DESC LIMIT %s", (run_id, EVENT_LIMIT + 1),
            )).fetchall()]
        invalidations = [Invalidation.model_validate(record) for record in await (await connection.execute(
            "SELECT * FROM lab_cache_invalidations WHERE origin_run_id = %s AND hidden_at IS NULL ORDER BY sequence DESC LIMIT 50", (run_id,),
        )).fetchall()]
        events = [workflow_event(sequence, payload, documents, index_ids) for sequence, payload in reversed(payloads[:EVENT_LIMIT])]
        if index_ids:
            indexes = await (await connection.execute(
                "SELECT DISTINCT document_id FROM lab_retrieval_indexes WHERE index_id = ANY(%s)", (list(index_ids),),
            )).fetchall()
            documents.update(record["document_id"] for record in indexes)
    documents.update(UUID(event.namespace.removeprefix("rag:document:")) for event in invalidations if event.namespace.startswith("rag:document:"))
    return WorkflowDetail(run=run, fields=values, document_ids=sorted(documents), events=events,
                          older_events=len(payloads) > EVENT_LIMIT, invalidations=invalidations,
                          retry_of=source["retry_of"] or (snapshot.get("retry_of") if run.kind == "training" else None),
                          replay_of=snapshot.get("replay_of"), replay_available=replay_available)