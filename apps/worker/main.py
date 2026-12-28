import asyncio
import sys
from time import monotonic

import psycopg

from packages.core.settings import load_environment
from packages.documents.files import DocumentError, DocumentFiles
from packages.documents.store import DocumentStore
from packages.documents.worker import DocumentWorker
from packages.evaluation.store import EvaluationStore
from packages.evaluation.worker import EvaluationWorker
from packages.inference.chat import ChatService
from packages.inference.config import select_provider
from packages.inference.runtime import ModelRuntime
from packages.observability.store import TraceStore
from packages.retrieval.reranker import OllamaReranker
from packages.retrieval.runtime import RetrievalRuntime
from packages.retrieval.search import SearchService
from packages.retrieval.store import IndexStore
from packages.training.runtime import TrainingRuntime
from packages.training.store import TrainingStore


async def keep_heartbeat(traces: TraceStore, lease_pid: int, evaluations_configured: bool) -> None:
    while True:
        await traces.record_worker_heartbeat(lease_pid, evaluations_configured)
        await asyncio.sleep(5)


async def serve(environment: dict[str, str], files: DocumentFiles, traces: TraceStore, interval: int, *, drain: bool = False) -> int:
    control = await traces.connect()
    try:
        await control.set_autocommit(True)
        locked = await (await control.execute("SELECT pg_try_advisory_lock(72459013) AS locked, pg_backend_pid() AS lease_pid")).fetchone()
        if not locked["locked"]:
            print("A document worker is already running for this database.", file=sys.stderr)
            return 1
        await control.execute("SELECT 1 FROM lab_document_jobs LIMIT 1")
        await control.execute("SELECT 1 FROM lab_evaluation_runs LIMIT 0")
        retrieval = RetrievalRuntime(environment)
        search = SearchService(retrieval, IndexStore(traces, files), OllamaReranker(environment))
        runtime = None
        evaluation_chat = None
        reason = ""
        try:
            selection = select_provider(environment)
            if selection.provider != "local":
                raise ValueError("Set MODEL_PROVIDER=local and configure Ollama to run evaluations in the worker.")
            device = (environment.get("MODEL_DEVICE") or "auto").strip()
            if device not in {"auto", "cpu", "cuda"}:
                raise ValueError("MODEL_DEVICE must be auto, cpu, or cuda.")
            runtime = ModelRuntime(selection, cpu=device == "cpu")
            evaluation_chat = ChatService(runtime, traces, 1, device, search,
                                          training=TrainingRuntime(TrainingStore(traces), environment))
        except ValueError as error:
            reason = str(error)
        print("Document worker ready." if not interval else f"Document worker ready; inbox check every {interval}s.",
              flush=True)
        print("Evaluation worker ready." if evaluation_chat else "Evaluation jobs require local Ollama configuration.", flush=True)
        heartbeat = asyncio.create_task(keep_heartbeat(traces, locked["lease_pid"], evaluation_chat is not None))
        consumers = (
            asyncio.create_task(DocumentWorker(DocumentStore(traces, control), files, retrieval).run(interval, drain=drain)),
            asyncio.create_task(EvaluationWorker(EvaluationStore(traces), evaluation_chat, reason).run(drain=drain)),
        )
        work = asyncio.gather(*consumers)
        try:
            finished, _ = await asyncio.wait((heartbeat, work), return_when=asyncio.FIRST_COMPLETED)
            for task in finished:
                await task
        finally:
            heartbeat.cancel()
            for consumer in consumers:
                consumer.cancel()
            await asyncio.gather(heartbeat, work, *consumers, return_exceptions=True)
            if runtime is not None:
                await runtime.close()
            await search.reranker.close()
            await retrieval.close()
    finally:
        await control.close()
    return 0


async def run(*, drain: bool = False) -> int:
    environment = load_environment()
    try:
        interval = 0 if drain else int(environment.get("DOCUMENT_SCAN_INTERVAL_SECONDS") or "60")
        if not 0 <= interval <= 86400:
            raise ValueError
    except ValueError:
        print("DOCUMENT_SCAN_INTERVAL_SECONDS must be an integer from 0 through 86400.", file=sys.stderr)
        return 1

    try:
        files = DocumentFiles(environment)
        traces = TraceStore(environment)
        retries = 0
        while True:
            started = monotonic()
            try:
                return await serve(environment, files, traces, interval, drain=drain)
            except psycopg.OperationalError as error:
                state = error.sqlstate or ""
                if state and not (state.startswith("08") or state in {"57P01", "57P02", "57P03"}):
                    raise
                if monotonic() - started >= 20:
                    retries = 0
                if retries >= 5:
                    raise
                delay = min(2 ** retries, 8)
                retries += 1
                print(f"Document and evaluation workers lost PostgreSQL. Reconnecting in {delay}s ({retries}/5).",
                      file=sys.stderr, flush=True)
                await asyncio.sleep(delay)
    except DocumentError as error:
        print(str(error), file=sys.stderr)
    except psycopg.Error as error:
        print(f"Document worker stopped ({type(error).__name__}). Check PostgreSQL and run make migrate.", file=sys.stderr)
    except (OSError, ValueError):
        print("Document worker stopped. Check local configuration, PostgreSQL, and `make migrate`.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    try:
        raise SystemExit(asyncio.run(run(drain=sys.argv[1:] == ["--drain"])))
    except KeyboardInterrupt:
        print("Document worker stopped.")