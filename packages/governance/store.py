import asyncio
from datetime import datetime, timezone
from hashlib import sha256
from time import perf_counter
from uuid import UUID, uuid4

import psycopg
from psycopg.types.json import Jsonb
from pydantic import ValidationError

from packages.governance.contracts import (
    Activation, BoundPolicy, CaseResult, Catalog, Comparison, Metrics, PolicyError, PolicyTest, PolicyVersion,
    PromotePolicy, RegressionDataset, SavePolicy,
)
from packages.observability.store import TraceStore


VERSION_FIELDS = "version_id, version, note, rules, created_at"
ACTIVATION_FIELDS = "revision, version_id, previous_version_id, comparison_id, activated_at"


def compare_rules(baseline: BoundPolicy, candidate: BoundPolicy, dataset: RegressionDataset, digest: str) -> Comparison:
    started_at, start = datetime.now(timezone.utc), perf_counter()
    cases = [CaseResult(key=case.key, expected=case.expected, baseline=baseline.check(case.stage, [case.text])[0],
                        candidate=candidate.check(case.stage, [case.text])[0]) for case in dataset.cases]
    return Comparison(comparison_id=uuid4(), baseline=baseline.stamp, candidate=candidate.stamp, dataset=dataset.name,
                      dataset_digest=digest, started_at=started_at, duration_ms=(perf_counter() - start) * 1000,
                      cases=cases, baseline_metrics=Metrics.summarize(cases, "baseline"), candidate_metrics=Metrics.summarize(cases, "candidate"),
                      ready_to_promote=all(case.candidate.action == case.expected and case.candidate.reason is None for case in cases))


class PolicyStore:
    def __init__(self, traces: TraceStore):
        self.traces = traces

    @staticmethod
    async def read_active(connection, *, lock: bool = False) -> BoundPolicy:
        row = await (await connection.execute(
            "SELECT v.version_id, v.version, v.note, v.rules, v.created_at, a.revision FROM lab_policy_active a "
            "JOIN lab_policy_versions v USING (version_id) WHERE a.singleton" + (" FOR UPDATE OF a" if lock else ""),
        )).fetchone()
        if row is None:
            raise PolicyError("policy_unavailable", "No active policy is registered. Run `make migrate`.")
        revision = row.pop("revision")
        return BoundPolicy(PolicyVersion.model_validate(row), revision)

    async def active(self) -> BoundPolicy:
        try:
            async with await self.traces.connect() as connection:
                return await self.read_active(connection)
        except (OSError, psycopg.Error, ValidationError):
            raise PolicyError("policy_unavailable", "Cannot verify the active policy. Check PostgreSQL and migrations.") from None

    @staticmethod
    async def read_version(connection, version_id: UUID) -> PolicyVersion:
        row = await (await connection.execute(
            f"SELECT {VERSION_FIELDS} FROM lab_policy_versions WHERE version_id = %s", (version_id,),
        )).fetchone()
        if row is None:
            raise PolicyError("policy_not_found", "The policy version was not found.", 404)
        return PolicyVersion.model_validate(row)

    async def catalog(self) -> Catalog:
        async with await self.traces.connect() as connection:
            await connection.execute("SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY")
            active = await self.read_active(connection)
            rows = await (await connection.execute(f"SELECT {VERSION_FIELDS} FROM lab_policy_versions ORDER BY version DESC")).fetchall()
            activation = await (await connection.execute(
                f"SELECT {ACTIVATION_FIELDS} FROM lab_policy_activations WHERE revision = %s", (active.revision,),
            )).fetchone()
        return Catalog(active=active.stamp, versions=[PolicyVersion.model_validate(row) for row in rows],
                       last_activation=Activation.model_validate(activation) if activation else None)

    async def save(self, body: SavePolicy, key: UUID) -> PolicyVersion:
        async with await self.traces.connect() as connection:
            rules = body.model_dump(mode="json", exclude_none=True)["rules"]
            row = await (await connection.execute(
                f"INSERT INTO lab_policy_versions (note, rules, request_key) VALUES (%s, %s, %s) "
                f"ON CONFLICT (request_key) DO NOTHING RETURNING {VERSION_FIELDS}", (body.note, Jsonb(rules), key),
            )).fetchone()
            if row is None:
                row = await (await connection.execute(
                    f"SELECT {VERSION_FIELDS} FROM lab_policy_versions WHERE request_key = %s", (key,),
                )).fetchone()
                previous = PolicyVersion.model_validate(row)
                if (previous.note, previous.rules) != (body.note, body.rules):
                    raise PolicyError("idempotency_conflict", "This key was already used for a different policy draft.", 409)
                return previous
        return PolicyVersion.model_validate(row)

    async def test(self, body: PolicyTest):
        async with await self.traces.connect() as connection:
            policy = await self.read_active(connection)
            if body.version_id is not None and body.version_id != policy.version.version_id:
                policy = BoundPolicy(await self.read_version(connection, body.version_id))
        decision, _ = await asyncio.to_thread(policy.check, body.stage, [body.text])
        return decision

    async def comparisons(self, version_id: UUID) -> list[Comparison]:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(
                "SELECT report FROM lab_policy_comparisons WHERE version_id = %s ORDER BY created_at DESC LIMIT 20", (version_id,),
            )).fetchall()
        return [Comparison.model_validate(row["report"]) for row in rows]

    async def compare(self, version_id: UUID, body: RegressionDataset, key: UUID) -> Comparison:
        digest = sha256(body.model_dump_json().encode()).hexdigest()
        async with await self.traces.connect() as connection:
            existing = await (await connection.execute("SELECT report FROM lab_policy_comparisons WHERE request_key = %s", (key,))).fetchone()
            baseline = await self.read_active(connection) if existing is None else None
            candidate = await self.read_version(connection, version_id) if existing is None else None
        if existing is not None:
            report = Comparison.model_validate(existing["report"])
        else:
            report = await asyncio.to_thread(compare_rules, baseline, BoundPolicy(candidate), body, digest)
            async with await self.traces.connect() as connection:
                result = await connection.execute(
                    "INSERT INTO lab_policy_comparisons (comparison_id, version_id, baseline_revision, request_key, report) "
                    "VALUES (%s, %s, %s, %s, %s) ON CONFLICT (request_key) DO NOTHING",
                    (report.comparison_id, version_id, report.baseline.revision, key, Jsonb(report.model_dump(mode="json"))),
                )
                if not result.rowcount:
                    row = await (await connection.execute("SELECT report FROM lab_policy_comparisons WHERE request_key = %s", (key,))).fetchone()
                    report = Comparison.model_validate(row["report"])
        if report.candidate.version_id != version_id or report.dataset_digest != digest:
            raise PolicyError("idempotency_conflict", "This key was already used for a different policy comparison.", 409)
        return report

    async def promote(self, version_id: UUID, body: PromotePolicy, key: UUID) -> Activation:
        async with await self.traces.connect() as connection:
            active = await self.read_active(connection, lock=True)
            previous = await (await connection.execute(
                f"SELECT {ACTIVATION_FIELDS} FROM lab_policy_activations WHERE request_key = %s", (key,),
            )).fetchone()
            if previous:
                if (previous["version_id"], previous["comparison_id"]) != (version_id, body.comparison_id):
                    raise PolicyError("idempotency_conflict", "This key was already used for a different activation.", 409)
                return Activation.model_validate(previous)
            if version_id == active.version.version_id:
                raise PolicyError("policy_already_active", "This version is already active.", 409)
            row = await (await connection.execute(
                "SELECT report FROM lab_policy_comparisons WHERE comparison_id = %s AND version_id = %s",
                (body.comparison_id, version_id),
            )).fetchone()
            if row is None:
                raise PolicyError("policy_comparison_required", "Run a comparison for this version before activating it.", 409)
            report = Comparison.model_validate(row["report"])
            if report.baseline != active.stamp:
                raise PolicyError("policy_baseline_changed", "The active policy changed. Compare against it again.", 409)
            if not report.ready_to_promote:
                raise PolicyError("policy_regression", "All candidate cases must pass without detector errors before activation.", 409)
            await self.read_version(connection, version_id)
            invalidation = await (await connection.execute(
                "SELECT revision FROM lab_cache_invalidate('policy:active', 'policy_activated')",
            )).fetchone()
            revision = invalidation["revision"]
            await connection.execute("UPDATE lab_policy_active SET version_id = %s, revision = %s WHERE singleton", (version_id, revision))
            row = await (await connection.execute(
                f"INSERT INTO lab_policy_activations (revision, version_id, previous_version_id, comparison_id, request_key) "
                f"VALUES (%s, %s, %s, %s, %s) RETURNING {ACTIVATION_FIELDS}",
                (revision, version_id, active.version.version_id, body.comparison_id, key),
            )).fetchone()
        return Activation.model_validate(row)