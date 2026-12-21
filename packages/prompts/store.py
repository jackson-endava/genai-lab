from contextlib import asynccontextmanager
from datetime import datetime, timezone
from hashlib import sha256
from json import dumps
from typing import Literal
from uuid import UUID, uuid4

from psycopg import AsyncConnection
from psycopg.types.json import Jsonb

from packages.observability.store import TraceStore
from packages.prompts.contracts import (
    ROLES, DecidePrompt, Decision, EvaluationRequested, PromptComparison, PromptDetail, PromptError, PromptEvent,
    PromptName, PromptState, PromptSummary, PromptVersion, SavePrompt, SubmitPrompt, Values, compare, render, validate_content,
)


VERSION_FIELDS = "version_id, version, state, approved_revision, has_served, created_at, content"


def summary(row) -> PromptSummary:
    return PromptSummary.model_validate(row | {"role": ROLES[row["name"]]})


def prompt_version(row) -> PromptVersion:
    return PromptVersion.model_validate({key: value for key, value in row.items() if key != "content"} | row["content"])


class PromptStore:
    def __init__(self, traces: TraceStore):
        self.traces = traces

    async def current(self, connection: AsyncConnection, name: PromptName, *, lock: Literal["SHARE", "UPDATE"]) -> PromptSummary:
        row = await (await connection.execute(
            "SELECT name, active_version_id, active_revision FROM lab_prompts WHERE name = %s AND scope = 'local' FOR " + lock,
            (name,),
        )).fetchone()
        if row is None:
            raise PromptError("prompt_not_found", "This prompt is not registered.", 404)
        return summary(row)

    async def version(self, connection: AsyncConnection, name: PromptName, version_id: UUID) -> PromptVersion:
        row = await (await connection.execute(
            f"SELECT {VERSION_FIELDS} FROM lab_prompt_versions WHERE name = %s AND version_id = %s", (name, version_id),
        )).fetchone()
        if row is None:
            raise PromptError("prompt_version_not_found", "This version was not found for the prompt route.", 404)
        return prompt_version(row)

    async def catalog(self) -> list[PromptSummary]:
        async with await self.traces.connect() as connection:
            rows = await (await connection.execute(
                "SELECT name, active_version_id, active_revision FROM lab_prompts WHERE scope = 'local' ORDER BY name",
            )).fetchall()
            return [summary(row) for row in rows]

    async def detail(self, name: PromptName) -> PromptDetail:
        async with await self.traces.connect() as connection:
            current = await self.current(connection, name, lock="SHARE")
            rows = await (await connection.execute(
                f"SELECT {VERSION_FIELDS} FROM lab_prompt_versions WHERE name = %s ORDER BY version DESC", (name,),
            )).fetchall()
            events = await (await connection.execute(
                "SELECT payload FROM lab_prompt_events WHERE name = %s ORDER BY sequence DESC LIMIT 50", (name,),
            )).fetchall()
            return PromptDetail(**current.model_dump(), versions=[prompt_version(row) for row in rows],
                                events=[PromptEvent.model_validate(row["payload"]) for row in events])

    async def resolve(self, name: PromptName, selected: UUID | None) -> PromptVersion:
        async with await self.traces.connect() as connection:
            current = await self.current(connection, name, lock="SHARE")
            return await self.version(connection, name, selected or current.active_version_id)

    async def comparison(self, name: PromptName, version_id: UUID, values: Values) -> PromptComparison:
        async with await self.traces.connect() as connection:
            current = await self.current(connection, name, lock="SHARE")
            active = await self.version(connection, name, current.active_version_id)
            selected = active if version_id == active.version_id else await self.version(connection, name, version_id)
        return compare(active, selected, current.active_revision, values)

    @asynccontextmanager
    async def change(self, name: PromptName, key: UUID, action: str, payload: dict):
        fingerprint = sha256(dumps([name, action, payload], sort_keys=True, separators=(",", ":")).encode()).hexdigest()
        async with await self.traces.connect() as connection:
            await connection.execute("SELECT pg_advisory_xact_lock(72459016, hashtext(%s))", (str(key),))
            current = await self.current(connection, name, lock="UPDATE")
            previous = await (await connection.execute(
                "SELECT fingerprint, payload FROM lab_prompt_events WHERE request_key = %s", (key,),
            )).fetchone()
            if previous is not None and previous["fingerprint"] != fingerprint:
                raise PromptError("idempotency_conflict", "This key was already used for a different action.", 409)
            yield connection, current, fingerprint, PromptEvent.model_validate(previous["payload"]) if previous else None

    async def record(self, connection: AsyncConnection, current: PromptSummary, version: PromptVersion,
                     action, key: UUID, fingerprint: str, *, state: PromptState, activate: bool = False,
                     request_evaluation: bool = False) -> PromptEvent:
        event_id, timestamp = uuid4(), datetime.now(timezone.utc)
        evaluation = EvaluationRequested(event_id=event_id, name=current.name, candidate_version_id=version.version_id,
                                         baseline_version_id=current.active_version_id, requested_at=timestamp) if request_evaluation else None
        event = PromptEvent(event_id=event_id, name=current.name, action=action, version_id=version.version_id,
                            version=version.version, state=state, before_active_version_id=current.active_version_id,
                            after_active_version_id=version.version_id if activate else current.active_version_id,
                            active_revision=current.active_revision + int(activate), timestamp=timestamp, evaluation=evaluation)
        await connection.execute(
            "INSERT INTO lab_prompt_events (event_id, request_key, fingerprint, name, version_id, payload) VALUES (%s, %s, %s, %s, %s, %s)",
            (event.event_id, key, fingerprint, current.name, version.version_id, Jsonb(event.model_dump(mode="json"))),
        )
        return event

    async def save(self, name: PromptName, body: SavePrompt, key: UUID) -> PromptEvent:
        validate_content(body.content)
        action = "save_candidate" if body.state == "candidate" else "save_draft"
        async with self.change(name, key, action, body.model_dump(mode="json")) as (connection, current, fingerprint, replay):
            if replay is not None:
                return replay
            row = await (await connection.execute(
                "INSERT INTO lab_prompt_versions (version_id, name, version, content, state) "
                "SELECT %s, %s, COALESCE(max(version), 0) + 1, %s, %s FROM lab_prompt_versions WHERE name = %s "
                f"RETURNING {VERSION_FIELDS}",
                (uuid4(), name, Jsonb(body.content.model_dump(mode="json")), body.state, name),
            )).fetchone()
            return await self.record(connection, current, prompt_version(row), action, key, fingerprint, state=body.state,
                                     request_evaluation=body.state == "candidate" and body.request_evaluation)

    async def transition(self, name: PromptName, version_id: UUID, action: Decision | Literal["submit"],
                         body: SubmitPrompt | DecidePrompt, key: UUID) -> PromptEvent:
        payload = body.model_dump(mode="json") | {"version_id": str(version_id)}
        async with self.change(name, key, action, payload) as (connection, current, fingerprint, replay):
            if replay is not None:
                return replay
            if isinstance(body, DecidePrompt) and current.active_revision != body.expected_revision:
                raise PromptError("stale_prompt_revision", "The active prompt changed. Refresh and compare before deciding.", 409)
            version = await self.version(connection, name, version_id)
            expected = "draft" if action == "submit" else "retired" if action == "rollback" else "candidate"
            if version.state != expected or (action == "rollback" and not version.has_served):
                raise PromptError("prompt_state", "This version is not eligible for the requested transition.", 409)
            if action == "promote" and version.approved_revision != current.active_revision:
                raise PromptError("prompt_approval_required", "Approve this candidate against the current active version first.", 409)
            next_state: PromptState = version.state
            approved = None
            activate = action in {"promote", "rollback"}
            if action == "submit":
                next_state = "candidate"
            elif action == "approve":
                render(version, {})
                approved = current.active_revision
            elif action == "reject":
                next_state = "retired"
            elif activate:
                render(version, {})
                await connection.execute("UPDATE lab_prompt_versions SET state = 'retired' WHERE version_id = %s",
                                         (current.active_version_id,))
                await connection.execute("UPDATE lab_prompts SET active_version_id = %s, active_revision = active_revision + 1 WHERE name = %s",
                                         (version_id, name))
                next_state = "active"
            await connection.execute(
                "UPDATE lab_prompt_versions SET state = %s, approved_revision = %s, has_served = has_served OR %s WHERE version_id = %s",
                (next_state, approved, activate, version_id),
            )
            return await self.record(connection, current, version, action, key, fingerprint, state=next_state, activate=activate,
                                     request_evaluation=isinstance(body, SubmitPrompt) and body.request_evaluation)