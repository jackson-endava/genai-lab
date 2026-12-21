from collections.abc import AsyncIterator
from contextlib import contextmanager
from typing import Annotated
from urllib.parse import urlsplit

from fastapi import Header, HTTPException
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel
from starlette.types import ASGIApp, Receive, Scope, Send

from packages.inference.config import LOOPBACK
from packages.observability.contracts import Problem


def problem(status: int, code: str, message: str) -> HTTPException:
    return HTTPException(status, detail=Problem(code=code, message=message).model_dump())


def problem_response(status: int, code: str, message: str) -> JSONResponse:
    return JSONResponse({"detail": Problem(code=code, message=message).model_dump()}, status_code=status)


def local_origin(origin: Annotated[str | None, Header()] = None) -> None:
    if origin is None:
        return
    try:
        parsed = urlsplit(origin)
        if parsed.scheme in {"http", "https"} and parsed.hostname in LOOPBACK and parsed.username is None:
            return
    except ValueError:
        pass
    raise problem(403, "untrusted_origin", "Open the workbench on a loopback address.")


RESET_PATH = "/api/operations/reset"


class ResetGate:
    def __init__(self):
        self.active = 0
        self.resetting = False

    @contextmanager
    def exclusive(self):
        if self.resetting or self.active:
            raise problem(409, "reset_busy", "Wait for active requests to finish and close other lab tabs, then retry.")
        self.resetting = True
        try:
            yield
        finally:
            self.resetting = False


class ResetMiddleware:
    def __init__(self, app: ASGIApp, gate: ResetGate):
        self.app, self.gate = app, gate

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        path = scope.get("path", "")
        if scope["type"] != "http" or not path.startswith("/api/") or (path == RESET_PATH and scope["method"] == "POST"):
            await self.app(scope, receive, send)
            return
        if self.gate.resetting:
            await problem_response(503, "reset_in_progress", "Lab reset is in progress. Try again after it completes.")(scope, receive, send)
            return
        self.gate.active += 1
        try:
            await self.app(scope, receive, send)
        finally:
            self.gate.active -= 1


def event_frame(name: str, data: BaseModel) -> str:
    sequence = getattr(data, "sequence", None)
    identity = f"id: {sequence}\n" if sequence is not None else ""
    return f"{identity}event: {name}\ndata: {data.model_dump_json()}\n\n"


def event_stream(events: AsyncIterator[str]) -> StreamingResponse:
    return StreamingResponse(events, media_type="text/event-stream", headers={
        "Cache-Control": "no-cache, no-store", "X-Accel-Buffering": "no",
    })