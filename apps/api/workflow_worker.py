import asyncio
import logging
import os
import sys
from collections.abc import Mapping

import psycopg

from apps.api.http import ResetGate
from packages.core.settings import ROOT
from packages.observability.store import TraceStore


logger = logging.getLogger(__name__)


async def supervise_workflows(traces: TraceStore, settings: Mapping[str, str], gate: ResetGate) -> None:
    process = None
    delay = 3
    try:
        while True:
            try:
                if not gate.resetting and await traces.workflow_worker_needed() and not gate.resetting:
                    process = await asyncio.create_subprocess_exec(
                        sys.executable, "-m", "apps.worker.main", "--drain", cwd=ROOT, stdin=asyncio.subprocess.DEVNULL,
                        env=os.environ | dict(settings),
                    )
                    status = await process.wait()
                    process = None
                    delay = 3 if status == 0 else min(30, delay * 2)
                else:
                    delay = 3
            except psycopg.Error:
                delay = min(30, delay * 2)
            except OSError:
                logger.warning("Could not start the local workflow worker.")
                delay = min(30, delay * 2)
            await asyncio.sleep(delay)
    finally:
        if process is not None and process.returncode is None:
            try:
                process.terminate()
                await asyncio.wait_for(process.wait(), 8)
            except asyncio.TimeoutError:
                process.kill()
                await process.wait()
            except ProcessLookupError:
                await process.wait()