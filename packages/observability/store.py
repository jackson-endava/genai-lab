from collections.abc import Mapping
from hmac import compare_digest, digest
from json import dumps
from uuid import UUID

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb
from pydantic import BaseModel

from packages.core.chat import Message
from packages.core.settings import ROOT, number
from packages.observability.contracts import ChatRunSummary, Event, ReplayError, Run, Snapshot, Span, SpanIdentity, WorkerHeartbeat, WorkflowKind, WorkflowRun


WORKFLOW_RUNS = (
    "SELECT * FROM (SELECT r.run_id, r.trace_id, r.kind, CASE WHEN r.status = 'running' AND "
    "((r.kind = 'document_sync' AND d.processing_at IS NULL) OR (r.kind = 'training' AND t.claimed_at IS NULL)) "
    "THEN 'queued' ELSE r.status END AS status, r.started_at AS recorded_at, r.ended_at FROM lab_runs r "
    "LEFT JOIN lab_document_jobs d USING (run_id) LEFT JOIN lab_training_jobs t USING (run_id) "
    "UNION ALL SELECT run_id, NULL, 'evaluation', status, created_at, ended_at FROM lab_evaluation_runs) history "
)


class TraceStore:
    def __init__(self, environment: Mapping[str, str]):
        password = environment.get("POSTGRES_PASSWORD")
        if not password:
            raise ValueError("Set POSTGRES_PASSWORD in the project-root .env.")
        self.connection_parameters = dict(
            host="127.0.0.1", port=number(environment, "POSTGRES_PORT", 5432),
            dbname=environment.get("POSTGRES_DB") or "genai", user=environment.get("POSTGRES_USER") or "genai",
            password=password, connect_timeout=3,
        )

    async def connect(self):
        return await psycopg.AsyncConnection.connect(**self.connection_parameters, row_factory=dict_row)

    async def migrate(self) -> None:
        async with await self.connect() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(72459012)")
            await self.apply_migrations(connection)

    @staticmethod
    async def apply_migrations(connection) -> None:
        paths = sorted((ROOT / "infra/migrations").glob("[0-9][0-9][0-9][0-9]_*.sql"))
        await connection.execute("CREATE TABLE IF NOT EXISTS lab_migrations (version text PRIMARY KEY)")
        result = await connection.execute("SELECT version FROM lab_migrations")
        applied = {row["version"] for row in await result.fetchall()}
        if applied - {path.name for path in paths}:
            raise ValueError("PostgreSQL has a different migration history. Use an empty lab database or restore the matching migration files.")
        for path in paths:
            if path.name not in applied:
                await connection.execute(path.read_text(encoding="utf-8"))
                await connection.execute("INSERT INTO lab_migrations (version) VALUES (%s)", (path.name,))

    async def check(self) -> None:
        async with await self.connect() as connection:
            await connection.execute("SELECT 1 FROM lab_runs LIMIT 1")

    async def record_worker_heartbeat(self, lease_pid: int, evaluations_configured: bool) -> None:
        async with await self.connect() as connection:
            await connection.execute(
                "INSERT INTO lab_workflow_worker (lease_pid, seen_at, evaluations_configured) VALUES (%s, clock_timestamp(), %s) "
                "ON CONFLICT (singleton) DO UPDATE SET lease_pid = excluded.lease_pid, seen_at = excluded.seen_at, "
                "evaluations_configured = excluded.evaluations_configured", (lease_pid, evaluations_configured),
            )

    async def worker_heartbeat(self) -> WorkerHeartbeat:
        async with await self.connect() as connection:
            row = await (await connection.execute(
                "SELECT seen_at, evaluations_configured, seen_at > clock_timestamp() - interval '20 seconds' AND EXISTS ("
                "SELECT 1 FROM pg_locks WHERE locktype = 'advisory' AND classid = 0 AND objid = 72459013 AND objsubid = 1 "
                "AND granted AND pid = lease_pid AND database = (SELECT oid FROM pg_database WHERE datname = current_database())"
                ") AS ready FROM lab_workflow_worker",
            )).fetchone()
        return WorkerHeartbeat.model_validate(row) if row is not None else WorkerHeartbeat(ready=False)

    async def workflow_worker_needed(self) -> bool:
        async with await self.connect() as connection:
            lease = await (await connection.execute("SELECT pg_try_advisory_xact_lock(72459013) AS free")).fetchone()
            if not lease["free"]:
                return False
            row = await (await connection.execute(
                "SELECT EXISTS (SELECT 1 FROM lab_document_jobs JOIN lab_runs USING (run_id) WHERE status = 'running') "
                "OR EXISTS (SELECT 1 FROM lab_evaluation_runs WHERE status IN ('queued', 'running')) "
                "OR EXISTS (SELECT 1 FROM lab_prompt_events e WHERE e.payload->>'evaluation' IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM lab_evaluation_runs r WHERE r.event_id = e.event_id)) AS pending",
            )).fetchone()
        return row["pending"]

    def input_verifier(self, messages: list[Message]) -> bytes:
        payload = dumps([message.model_dump() for message in messages], sort_keys=True, separators=(",", ":")).encode()
        return digest(self.connection_parameters["password"].encode(), b"genai-chat-replay-v1\0" + payload, "sha256")

    async def input_matches(self, run_id: UUID, messages: list[Message]) -> bool | None:
        async with await self.connect() as connection:
            row = await (await connection.execute(
                "SELECT input_verifier FROM lab_chat_replay_inputs WHERE run_id = %s", (run_id,),
            )).fetchone()
        return compare_digest(row["input_verifier"], self.input_verifier(messages)) if row is not None else None

    async def start(self, run: Run, messages: list[Message] | None, replay_key: UUID | None = None) -> Run:
        snapshot = run.config_snapshot
        verifier = self.input_verifier(messages) if messages is not None else None
        async with await self.connect() as connection:
            if replay_key is not None:
                await connection.execute("SELECT pg_advisory_xact_lock(72459044, hashtext(%s))", (str(replay_key),))
                existing = await (await connection.execute(
                    "SELECT r.*, i.input_verifier FROM lab_chat_replay_inputs i JOIN lab_runs r USING (run_id) WHERE i.replay_key = %s",
                    (replay_key,),
                )).fetchone()
                if existing is not None:
                    saved = Run.model_validate(existing)
                    if (saved.config_snapshot.replay_of != snapshot.replay_of or saved.config_snapshot.replay_fault != snapshot.replay_fault
                            or not compare_digest(existing["input_verifier"], verifier)):
                        raise ReplayError("idempotency_conflict", "This key was already used for a different replay.")
                    return saved
            await connection.execute(
                "INSERT INTO lab_runs (run_id, trace_id, request_id, kind, status, config_snapshot, started_at) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s)",
                (run.run_id, run.trace_id, run.request_id, run.kind, run.status, Jsonb(snapshot.model_dump(mode="json")), run.started_at),
            )
            if verifier is not None:
                await connection.execute("INSERT INTO lab_chat_replay_inputs (run_id, input_verifier, replay_key) VALUES (%s, %s, %s)",
                                         (run.run_id, verifier, replay_key))
        return run

    async def append(self, span: Span, snapshot: Snapshot | None = None) -> Event:
        sequence = await self.append_span(span, terminal=span.stage == "request" and span.status != "running", snapshot=snapshot)
        return Event.model_validate(span.model_dump() | {"sequence": sequence})

    async def append_span(self, span: SpanIdentity, *, terminal: bool = False, snapshot: BaseModel | None = None) -> int:
        payload = span.model_dump(mode="json")
        async with await self.connect() as connection:
            result = await connection.execute(
                "INSERT INTO lab_trace_events (run_id, payload) VALUES (%s, %s) RETURNING sequence",
                (span.run_id, Jsonb(payload)),
            )
            if snapshot is not None:
                await connection.execute("UPDATE lab_runs SET config_snapshot = %s WHERE run_id = %s",
                                         (Jsonb(snapshot.model_dump(mode="json")), span.run_id))
            if terminal:
                await connection.execute("UPDATE lab_runs SET status = %s, ended_at = %s WHERE run_id = %s",
                                         (span.status, span.timestamp, span.run_id))
            return (await result.fetchone())["sequence"]

    async def get(self, run_id: UUID) -> Run | None:
        row = await self.run_record(run_id, ("chat",))
        return Run.model_validate(row) if row is not None else None

    async def recent_policy_runs(self) -> list[ChatRunSummary]:
        async with await self.connect() as connection:
            result = await connection.execute(
                "SELECT run_id, started_at, status FROM lab_runs WHERE kind = 'chat' AND config_snapshot->>'policy' IS NOT NULL "
                "ORDER BY started_at DESC, run_id DESC LIMIT 20",
            )
            return [ChatRunSummary.model_validate(row) for row in await result.fetchall()]

    async def workflows(self, kind: WorkflowKind | None, document_id: UUID | None = None) -> list[WorkflowRun]:
        filters, parameters = [], []
        if kind is not None:
            filters.append("kind = %s")
            parameters.append(kind)
        if document_id is not None:
            filters.append("""(
                EXISTS (SELECT 1 FROM lab_trace_events e WHERE e.run_id = history.run_id AND (
                    e.payload->>'document_id' = %s OR e.payload#>'{retrieval,candidates}' @> %s OR
                    e.payload#>>'{cache,entry,lineage,retrieval,document_id}' = %s OR
                    EXISTS (SELECT 1 FROM lab_retrieval_indexes i WHERE i.document_id = %s
                        AND e.payload#>'{cache,entry,lineage,indexes}' ? i.index_id::text))) OR
                EXISTS (SELECT 1 FROM lab_evaluation_runs e WHERE e.run_id = history.run_id AND (
                    e.snapshot#>>'{retrieval,document_id}' = %s OR EXISTS (SELECT 1 FROM lab_retrieval_indexes i
                        WHERE i.document_id = %s AND e.snapshot->'indexes' ? i.index_id::text))) OR
                EXISTS (SELECT 1 FROM lab_cache_invalidations i WHERE i.origin_run_id = history.run_id AND i.namespace = %s)
            )""")
            document = str(document_id)
            parameters.extend((document, Jsonb([{"document_id": document}]), document, document_id,
                               document, document_id, f"rag:document:{document}"))
        where = "WHERE " + " AND ".join(filters) if filters else ""
        async with await self.connect() as connection:
            result = await connection.execute(
                WORKFLOW_RUNS + f"{where} ORDER BY recorded_at DESC, run_id DESC LIMIT 50", parameters,
            )
            return [WorkflowRun.model_validate(row) for row in await result.fetchall()]

    async def run_record(self, run_id: UUID, kinds: tuple[str, ...]) -> dict | None:
        async with await self.connect() as connection:
            result = await connection.execute("SELECT * FROM lab_runs WHERE run_id = %s AND kind = ANY(%s)", (run_id, list(kinds)))
            return await result.fetchone()

    async def events(self, run_id: UUID, after: int = 0) -> list[Event]:
        return [Event.model_validate(row["payload"] | {"sequence": row["sequence"]}) for row in await self.event_records(run_id, after)]

    async def event_records(self, run_id: UUID, after: int = 0) -> list[dict]:
        async with await self.connect() as connection:
            result = await connection.execute(
                "SELECT sequence, payload FROM lab_trace_events WHERE run_id = %s AND sequence > %s ORDER BY sequence",
                (run_id, after),
            )
            return await result.fetchall()