import asyncio
import re
from collections.abc import Mapping
from pathlib import Path
from uuid import UUID

from psycopg import sql

from packages.caching.store import CacheStore
from packages.documents.contracts import PurgeCleanup, StepMetadata
from packages.documents.files import DocumentFiles
from packages.observability.store import TraceStore
from packages.retrieval.contracts import ModelIdentity
from packages.retrieval.runtime import RetrievalRuntime, collection_for
from packages.training.artifacts import artifact_root, remove_artifact
from packages.training.datasets import dataset_directory


LAB_TABLES = (
    "lab_runs", "lab_trace_events", "lab_documents", "lab_document_versions", "lab_document_jobs",
    "lab_retrieval_indexes", "lab_retrieval_chunks", "lab_knowledge_settings", "lab_document_purges",
    "lab_prompts", "lab_prompt_versions", "lab_prompt_events", "lab_evaluation_datasets", "lab_evaluation_runs",
    "lab_evaluation_pairs", "lab_evaluation_events", "lab_evaluation_defaults", "lab_cache_scope", "lab_cache_revisions",
    "lab_cache_invalidations", "lab_training_jobs", "lab_training_artifacts", "lab_training_worker", "lab_policy_versions",
    "lab_policy_active", "lab_policy_comparisons", "lab_policy_activations", "lab_chat_replay_inputs", "lab_workflow_worker", "lab_migrations",
)


class ResetBusy(RuntimeError):
    pass


def remove_files(files: DocumentFiles, training: Path, datasets: Path, keys: set[str], artifacts: list[str], staging: list[str]) -> None:
    files.discard_artifacts(keys)
    for name in artifacts + staging:
        remove_artifact(training / name)
    remove_artifact(datasets)


async def document_indexes(connection) -> set[tuple[str, UUID]]:
    registered = await (await connection.execute("SELECT collection, index_id FROM lab_retrieval_indexes")).fetchall()
    indexes = {(row["collection"], row["index_id"]) for row in registered}
    pending = await (await connection.execute("SELECT cleanup FROM lab_document_purges WHERE cleanup IS NOT NULL")).fetchall()
    for row in pending:
        indexes.update(PurgeCleanup.model_validate(row["cleanup"]).indexes)
    staged = await (await connection.execute(
        "SELECT DISTINCT e.payload->'metadata' AS metadata FROM lab_trace_events e JOIN lab_document_jobs j USING (run_id) "
        "WHERE e.payload->>'stage' = 'embed' AND e.payload->>'status' = 'succeeded' "
        "AND jsonb_typeof(e.payload->'metadata'->'index_ids') = 'array'",
    )).fetchall()
    for row in staged:
        metadata = StepMetadata.model_validate(row["metadata"])
        if metadata.embedding_model and metadata.embedding_digest and metadata.vector_dimension:
            collection = collection_for(ModelIdentity(name=metadata.embedding_model, digest=metadata.embedding_digest), metadata.vector_dimension)
            indexes.update((collection, index_id) for index_id in metadata.index_ids or [])
    if any(not re.fullmatch(r"lab_rag_[0-9a-f]{24}_[1-9][0-9]*", collection) for collection, _ in indexes):
        raise ValueError("Invalid managed vector collection.")
    return indexes


async def reset_lab(traces: TraceStore, settings: Mapping[str, str]) -> None:
    files = DocumentFiles(settings)
    training = artifact_root(settings)
    datasets = dataset_directory(training)
    paths = [location.resolve() for location in (files.blobs, files.inbox, training)]
    if training.is_symlink() or any(first.is_relative_to(second) for index, first in enumerate(paths)
                                    for other, second in enumerate(paths) if index != other):
        raise ValueError("Use separate data, artifact, and inbox locations.")

    async with await traces.connect() as connection:
        for lease in (72459012, 72459013, 72459042):
            locked = await (await connection.execute("SELECT pg_try_advisory_xact_lock(%s::bigint) AS locked", (lease,))).fetchone()
            if not locked["locked"]:
                raise ResetBusy("Stop document and training workers and wait for any migration before resetting.")
        keys = set(await asyncio.to_thread(files.artifact_keys))
        indexes = await document_indexes(connection)
        artifacts = [str(row["artifact_id"]) for row in await (await connection.execute("SELECT artifact_id FROM lab_training_artifacts")).fetchall()]
        staging = [f".pending-{row['run_id']}" for row in await (await connection.execute("SELECT run_id FROM lab_training_jobs")).fetchall()]
        row = await (await connection.execute("SELECT instance_id FROM lab_cache_scope WHERE scope = 'local'")).fetchone()
        instance = row["instance_id"]

        await connection.execute("DROP FUNCTION lab_cache_invalidate(text, text, uuid)")
        await connection.execute(sql.SQL("DROP TABLE {}").format(sql.SQL(", ").join(map(sql.Identifier, LAB_TABLES))))
        await connection.execute("DROP FUNCTION lab_cache_document_changed(), lab_cache_prompt_changed(), "
                                 "lab_cache_layout_changed(), lab_pin_evaluation_dataset()")
        await traces.apply_migrations(connection)
        await connection.execute("UPDATE lab_knowledge_settings SET inbox_paused = true WHERE scope = 'local'")

        vectors = RetrievalRuntime({"QDRANT_PORT": settings.get("QDRANT_PORT") or "6333"})
        cache = CacheStore(traces, settings)
        try:
            await cache.clear_instance(vectors, instance)
            for collection, index_id in sorted(indexes):
                await vectors.remove(collection, index_id)
            await asyncio.to_thread(remove_files, files, training, datasets, keys, artifacts, staging)
        finally:
            await vectors.close()
            await cache.close()