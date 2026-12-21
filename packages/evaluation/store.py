from difflib import unified_diff
from uuid import UUID, uuid4

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from packages.evaluation.contracts import (
    AUTO_DATASETS, CasePair, CreateRun, Dataset, DatasetInput, DefaultDataset, EvaluationDetail, EvaluationError,
    EvaluationRun, FrozenConfig, Settings, WorkflowEvent, WorkflowStage,
)
from packages.observability.contracts import Problem, SpanStatus
from packages.observability.store import TraceStore
from packages.prompts.contracts import EvaluationRequested, PromptName


RUNS = """
    SELECT r.*, counts.*, d.name AS dataset_name, d.version AS dataset_version, b.version AS baseline_version,
           c.version AS candidate_version, jsonb_array_length(d.cases) * (r.settings->>'repetitions')::int AS total_pairs
    FROM lab_evaluation_runs r
    JOIN lab_evaluation_datasets d USING (dataset_version_id)
    JOIN lab_prompt_versions b ON b.version_id = r.baseline_version_id
    JOIN lab_prompt_versions c ON c.version_id = r.candidate_version_id
    CROSS JOIN LATERAL (
        SELECT count(*) AS completed_pairs,
               count(*) FILTER (WHERE p.baseline->'scores'->>'passed' = 'true') AS baseline_passes,
               count(*) FILTER (WHERE p.candidate->'scores'->>'passed' = 'true') AS candidate_passes,
               count(*) FILTER (WHERE p.change = 'regression') AS regressions,
               count(*) FILTER (WHERE p.change = 'improvement') AS improvements,
               count(*) FILTER (WHERE p.change = 'error') AS errors
        FROM lab_evaluation_pairs p WHERE p.run_id = r.run_id
    ) counts
"""


def public_run(row) -> EvaluationRun:
    request = CreateRun.model_validate({name: row[name] for name in CreateRun.model_fields})
    return EvaluationRun.model_validate(row | {"request": request})


def public_pair(row) -> CasePair:
    pair = CasePair.model_validate(row)
    if pair.baseline.output is not None and pair.candidate.output is not None:
        pair.output_diff = list(unified_diff(pair.baseline.output.splitlines(), pair.candidate.output.splitlines(),
                                            fromfile="Baseline", tofile="Candidate", lineterm=""))
    return pair


class EvaluationStore:
    def __init__(self, traces: TraceStore):
        self.traces = traces

    async def datasets(self) -> list[Dataset]:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(
                "SELECT * FROM lab_evaluation_datasets ORDER BY name, version DESC",
            )).fetchall()
        return [Dataset.model_validate(row) for row in rows]

    async def defaults(self) -> list[DefaultDataset]:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(
                "SELECT p.route, p.dataset_version_id, d.name, d.version FROM lab_evaluation_defaults p "
                "JOIN lab_evaluation_datasets d USING (dataset_version_id) ORDER BY p.route",
            )).fetchall()
        return [DefaultDataset.model_validate(row) for row in rows]

    async def set_default(self, route: PromptName, dataset_id: UUID) -> DefaultDataset:
        async with await self.traces.connect() as connection:
            dataset = await self.dataset(connection, dataset_id)
            if dataset.route != route:
                raise EvaluationError("dataset_route", "The default dataset must match the prompt route.", 409)
            await connection.execute(
                "UPDATE lab_evaluation_defaults SET dataset_version_id = %s WHERE route = %s", (dataset_id, route),
            )
        return DefaultDataset(route=route, dataset_version_id=dataset_id, name=dataset.name, version=dataset.version)

    async def dataset(self, connection: AsyncConnection, version_id: UUID) -> Dataset:
        row = await (await connection.execute(
            "SELECT * FROM lab_evaluation_datasets WHERE dataset_version_id = %s", (version_id,),
        )).fetchone()
        if row is None:
            raise EvaluationError("unknown_dataset", "This dataset version was not found.", 404)
        return Dataset.model_validate(row)

    async def register(self, body: DatasetInput, key: UUID) -> Dataset:
        if body.name in AUTO_DATASETS.values():
            raise EvaluationError("reserved_dataset", "Choose a name other than the built-in datasets.", 409)
        async with await self.traces.connect() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(72459017, hashtext(%s))", (str(key),))
            previous = await (await connection.execute(
                "SELECT * FROM lab_evaluation_datasets WHERE request_key = %s", (key,),
            )).fetchone()
            if previous is not None:
                if DatasetInput.model_validate({name: previous[name] for name in DatasetInput.model_fields}) != body:
                    raise EvaluationError("idempotency_conflict", "This key was already used for a different dataset.", 409)
                return Dataset.model_validate(previous)
            await connection.execute("SELECT pg_advisory_xact_lock(72459018, hashtext(%s))", (body.name,))
            latest = await (await connection.execute(
                "SELECT route, version FROM lab_evaluation_datasets WHERE name = %s ORDER BY version DESC LIMIT 1", (body.name,),
            )).fetchone()
            if latest and latest["route"] != body.route:
                raise EvaluationError("dataset_route", "A dataset name cannot change routes between versions.", 409)
            if body.document_id is not None:
                active = await (await connection.execute(
                    "SELECT 1 FROM lab_documents WHERE scope = 'local' AND document_id = %s AND state = 'ready'",
                    (body.document_id,),
                )).fetchone()
                if active is None:
                    raise EvaluationError("dataset_document", "Choose an active document for the dataset.", 409)
            row = await (await connection.execute(
                "INSERT INTO lab_evaluation_datasets (dataset_version_id, name, version, route, description, document_id, cases, request_key) "
                "VALUES (%s, %s, %s, %s, %s, %s, %s, %s) RETURNING *",
                (uuid4(), body.name, latest["version"] + 1 if latest else 1, body.route, body.description,
                 body.document_id, Jsonb(body.model_dump(mode="json")["cases"]), key),
            )).fetchone()
            return Dataset.model_validate(row)

    async def run(self, connection: AsyncConnection, run_id: UUID) -> EvaluationRun:
        row = await (await connection.execute(RUNS + "WHERE r.run_id = %s", (run_id,))).fetchone()
        if row is None:
            raise EvaluationError("unknown_evaluation", "This evaluation run was not found.", 404)
        return public_run(row)

    async def runs(self, event_id: UUID | None = None) -> list[EvaluationRun]:
        async with await self.traces.connect() as connection:
            where, arguments = ("WHERE r.event_id = %s ", (event_id,)) if event_id else ("", ())
            rows = await (await connection.execute(RUNS + where + "ORDER BY r.created_at DESC, r.run_id LIMIT 50", arguments)).fetchall()
            return [public_run(row) for row in rows]

    async def event(self, connection: AsyncConnection, run_id: UUID, stage: WorkflowStage, status: SpanStatus,
                    *, case_key: str | None = None, repetition: int | None = None, reason: str | None = None) -> None:
        await connection.execute(
            "INSERT INTO lab_evaluation_events (run_id, stage, status, case_key, repetition, reason) VALUES (%s, %s, %s, %s, %s, %s)",
            (run_id, stage, status, case_key, repetition, reason),
        )

    async def insert(self, connection: AsyncConnection, dataset: Dataset, body: CreateRun, *,
                     event_id: UUID | None = None, key: UUID | None = None, retry: EvaluationRun | None = None) -> EvaluationRun:
        system = body.settings.system_prompts
        if dataset.route == "chat" and (body.settings.rerank or body.settings.document_scope is not None or system is not None):
            raise EvaluationError("evaluation_scope", "Use the main System prompt pair for Chat. Document settings apply only to RAG evaluations.")
        versions = {body.baseline_version_id, body.candidate_version_id}
        rows = await (await connection.execute(
            "SELECT version_id FROM lab_prompt_versions WHERE name = %s AND version_id = ANY(%s)",
            (dataset.route, list(versions)),
        )).fetchall()
        if len(rows) != len(versions):
            raise EvaluationError("evaluation_prompt_route", "Both prompt versions must belong to the dataset route.", 409)
        if system is not None:
            system_ids = {system.baseline_version_id, system.candidate_version_id} - {None}
            rows = await (await connection.execute(
                "SELECT version_id FROM lab_prompt_versions WHERE name = 'chat' AND version_id = ANY(%s::uuid[])", (list(system_ids),),
            )).fetchall()
            if len(rows) != len(system_ids):
                raise EvaluationError("evaluation_system_prompt", "RAG System prompt selections must be saved Chat versions.", 409)
        run_id = uuid4()
        snapshot = Jsonb(retry.snapshot.model_dump(mode="json")) if retry is not None and retry.snapshot is not None else None
        await connection.execute(
            "INSERT INTO lab_evaluation_runs (run_id, route, dataset_version_id, baseline_version_id, candidate_version_id, "
            "settings, trigger, event_id, request_key, retry_of, snapshot) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)",
            (run_id, dataset.route, dataset.dataset_version_id, body.baseline_version_id, body.candidate_version_id,
             Jsonb(body.settings.model_dump(mode="json")), "retry" if retry else "candidate" if event_id else "manual",
             event_id, key, retry.run_id if retry else None, snapshot),
        )
        await self.event(connection, run_id, "queue", "succeeded")
        return await self.run(connection, run_id)

    async def enqueue(self, key: UUID, body: CreateRun | None = None, *, retry_id: UUID | None = None) -> EvaluationRun:
        async with await self.traces.connect() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(72459019, hashtext(%s))", (str(key),))
            previous = await (await connection.execute(RUNS + "WHERE r.request_key = %s", (key,))).fetchone()
            if previous is not None:
                run = public_run(previous)
                if run.retry_of != retry_id or (body is not None and run.request != body):
                    raise EvaluationError("idempotency_conflict", "This key was already used for a different run.", 409)
                return run
            retry = await self.run(connection, retry_id) if retry_id else None
            if retry is not None:
                if retry.status != "failed":
                    raise EvaluationError("evaluation_not_failed", "Only a failed evaluation can be retried.", 409)
                body = retry.request
            if body is None:
                raise ValueError("An evaluation request or retry ID is required.")
            dataset = await self.dataset(connection, body.dataset_version_id)
            return await self.insert(connection, dataset, body, key=key, retry=retry)

    async def schedule(self) -> EvaluationRun | None:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                "SELECT e.payload->'evaluation' AS comparison, e.evaluation_dataset_version_id FROM lab_prompt_events e "
                "WHERE e.payload->>'evaluation' IS NOT NULL "
                "AND NOT EXISTS (SELECT 1 FROM lab_evaluation_runs r WHERE r.event_id = e.event_id) "
                "ORDER BY e.sequence LIMIT 1 FOR UPDATE OF e SKIP LOCKED",
            )).fetchone()
            if row is None:
                return None
            event = EvaluationRequested.model_validate(row["comparison"])
            dataset = await self.dataset(connection, row["evaluation_dataset_version_id"])
            return await self.insert(connection, dataset, CreateRun(dataset_version_id=dataset.dataset_version_id,
                                     baseline_version_id=event.baseline_version_id, candidate_version_id=event.candidate_version_id,
                                     settings=Settings()), event_id=event.event_id)

    async def claim(self) -> EvaluationRun | None:
        async with await self.traces.connect() as connection:
            row = await (await connection.execute(
                "SELECT run_id, status FROM lab_evaluation_runs WHERE status IN ('queued', 'running') "
                "ORDER BY (status = 'running') DESC, created_at, run_id LIMIT 1 FOR UPDATE",
            )).fetchone()
            if row is None:
                return None
            if row["status"] == "queued":
                await connection.execute("UPDATE lab_evaluation_runs SET status = 'running', started_at = clock_timestamp() WHERE run_id = %s",
                                         (row["run_id"],))
            return await self.run(connection, row["run_id"])

    async def freeze(self, run_id: UUID, snapshot: FrozenConfig) -> None:
        async with await self.traces.connect() as connection:
            await connection.execute("UPDATE lab_evaluation_runs SET snapshot = %s WHERE run_id = %s AND snapshot IS NULL",
                                     (Jsonb(snapshot.model_dump(mode="json")), run_id))
            await self.event(connection, run_id, "freeze", "succeeded")

    async def progress(self, run_id: UUID, stage: WorkflowStage, status: SpanStatus, **fields) -> None:
        async with await self.traces.connect() as connection:
            await self.event(connection, run_id, stage, status, **fields)

    async def checkpoint(self, run_id: UUID, pair: CasePair) -> None:
        async with await self.traces.connect() as connection:
            await connection.execute(
                "INSERT INTO lab_evaluation_pairs (run_id, case_key, repetition, baseline, candidate, change) VALUES (%s, %s, %s, %s, %s, %s)",
                (run_id, pair.case_key, pair.repetition, Jsonb(pair.baseline.model_dump(mode="json")),
                 Jsonb(pair.candidate.model_dump(mode="json")), pair.change),
            )
            await self.event(connection, run_id, "score", "failed" if pair.change == "error" else "succeeded",
                             case_key=pair.case_key, repetition=pair.repetition)

    async def finish(self, run_id: UUID, problem: Problem | None) -> None:
        status = "failed" if problem is not None else "succeeded"
        async with await self.traces.connect() as connection:
            await connection.execute("UPDATE lab_evaluation_runs SET status = %s, problem = %s, ended_at = clock_timestamp() WHERE run_id = %s",
                                     (status, Jsonb(problem.model_dump(mode="json")) if problem is not None else None, run_id))
            await self.event(connection, run_id, "complete", status, reason=problem.message if problem else None)

    async def checkpoint_state(self, run: EvaluationRun) -> tuple[Dataset, set[tuple[str, int]], bool]:
        async with await self.traces.connect() as connection:
            dataset = await self.dataset(connection, run.request.dataset_version_id)
            rows = await (await connection.execute(
                "SELECT case_key, repetition, change FROM lab_evaluation_pairs WHERE run_id = %s", (run.run_id,),
            )).fetchall()
            return dataset, {(row["case_key"], row["repetition"]) for row in rows}, any(row["change"] == "error" for row in rows)

    async def detail(self, run_id: UUID) -> EvaluationDetail:
        async with await self.traces.connect() as connection:
            await connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            run = await self.run(connection, run_id)
            dataset = await self.dataset(connection, run.request.dataset_version_id)
            pairs = await (await connection.execute(
                "SELECT case_key, repetition, baseline, candidate, change FROM lab_evaluation_pairs WHERE run_id = %s ORDER BY case_key, repetition",
                (run_id,),
            )).fetchall()
            events = await (await connection.execute(
                "SELECT * FROM lab_evaluation_events WHERE run_id = %s ORDER BY sequence", (run_id,),
            )).fetchall()
        return EvaluationDetail(run=run, dataset=dataset, pairs=[public_pair(row) for row in pairs],
                                events=[WorkflowEvent.model_validate(row) for row in events])