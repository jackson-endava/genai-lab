# Phase 04: Advanced RAG

**Goal:** Compare retrieval strategies and answer from current documents with inspectable citations. **Status:** The [local API and worker walkthrough](../../IMPLEMENTATION_STATUS.md) passed.

## Set Up

Finish [Phase 03](../03-document-sync/README.md) first. Use the same Ubuntu workspace, installed Python/web dependencies, Docker Compose, and running local Ollama. Run all commands from the project root (where the [Makefile](../../Makefile) is). The [Bedrock study note](../../examples/bedrock-study-note.md) is a small example you can upload; use only other documents you have permission to process.

Add the Phase 04 settings to the **project-root `.env`** before starting or restarting both the API and worker. Keep the existing database and document paths. Use your installed local generation tag; the example uses the small tag verified in [Phase 02](../02-local-inference-and-ui/README.md).

```dotenv
MODEL_PROVIDER=local
LOCAL_MODEL_BASE_URL=http://127.0.0.1:11434
LOCAL_MODEL_NAME=qwen2.5:0.5b
MODEL_DEVICE=cpu
EMBEDDING_MODEL_NAME=all-minilm:22m
EMBEDDING_MODEL_BASE_URL=http://127.0.0.1:11434
EMBEDDING_DEVICE=cpu
RERANKER_MODEL_NAME=Xenova/ms-marco-MiniLM-L-6-v2
RERANKER_CACHE_DIR=.local/reranker
```

```bash
ollama pull all-minilm:22m
make install-reranker
make fetch-reranker
make up migrate
```

`all-minilm:22m` is about 45 MB and produces 384-dimensional embeddings. On [Models](http://127.0.0.1:5173/models) it appears under **Embedding models**, not **Chat models**. `make fetch-reranker` downloads the MiniLM-L-6-v2 ONNX weights (about 80 MB) and tokenizer files once, without an account. Models lists compatible cached rerankers; load one to select it for live requests, or let a reranked search load the configured default on CPU. The [Models workflow](../../docs/workflows/model-and-training.md) shows how to list and explicitly provision alternatives. Inference uses only local weights. Leave `RERANKER_MODEL_NAME` blank and do not load a reranker in Models to use RRF only, or switch off **Rerank** for a single comparison. Leave `EMBEDDING_MODEL_NAME` blank to keep Phase 03 parse-only behavior.

**Optional GGUF scorer:** For an Ollama registry tag such as `qllama/bge-reranker-v2-m3:q8_0`, follow [Use a Local Rerank Server](../../docs/workflows/retrieval-lab.md#use-a-local-rerank-server). This replaces the optional FastEmbed scorer, not the Ollama embedding or chat model. Leave `RERANKER_API_BASE_URL` and `RERANKER_MODEL_REVISION` blank when using FastEmbed or RRF alone.

Stop any previous API and worker for this database, then run `make api` and `make web` in separate terminals. The API starts a worker for saved indexing jobs. Use `make worker` in manual mode or to watch the inbox continuously; keep embedding, reranker, and artifact settings the same as the API. Open [Retrieval Lab](http://127.0.0.1:5173/retrieval-lab). Verify **Local embeddings** and, if configured, **Local reranker** under Infrastructure, or run `curl -fsS http://127.0.0.1:8000/api/health`.

## What the Retrieval Controls Do

| Control or stage | Use it to | Expected result |
| --- | --- | --- |
| **Fixed**, **Semantic**, **Parent-child** | Compare predictable overlapping windows, grouping by meaning, and smaller matches linked to broader context. | Chunk boundaries can differ; all layouts retain version and text offsets. |
| **Document** and result count | Restrict the search to one source and control how many passages are returned. | A retired or unindexed source does not supply evidence. |
| Dense, BM25, and RRF ranks | See how embedding similarity and lexical matches contribute to the combined ranking. | A passage can rank differently in the individual lists and the fused list. |
| **Compare** and **Rerank** | Hold the query and scope fixed while comparing options. Reranking rescores the shortlist with a local cross-encoder. | Turn reranking off on one side to compare it with the original fused order. |
| **Expand parents** and **Chunk inspector** | View broader context around a matched child and inspect its offsets. | Expansion supplies a parent passage when available; the child match and its lineage remain visible. |
| **Use documents** in Chat | Generate from the selected evidence and verify citations. | Open a numbered citation to inspect the supporting span. Separate a validated generated answer from a labeled source excerpt or abstention. |

## Local Walkthrough

1. In **Knowledge Base**, upload the study note and click **Run**. In the job trace, check **Chunk**, **Embed**, **Stage index**, **Verify index**, then **Activate**. If the note already has a parsed-only version, select the source, click **Reindex active version**, then **Run**. Expect three layouts under **Retrieval indexes** with the same document version.
2. In **Retrieval Lab**, verify **Embedding model** shows `all-minilm:22m`. Ask `How do Amazon Bedrock Knowledge Bases use a vector store?` and select the note under **Document**. Turn on **Compare**. Use **Parent-child** and **Expand parents** for both sides, with **Rerank** off in A and on in B. Compare dense similarity, BM25, RRF, rerank scores, and final ranks. Open the selected candidate, its parent, and **Run metadata** for actual timings, model revision, and index IDs. Switch layouts to compare boundaries and inspect page/section, offsets, and estimated token counts in **Chunk inspector**.
3. In **Chat & traces**, check **Use documents** and, if available, **Rerank**. Keep the seeded prompt defaults; this exercise does not require creating templates. Ask `How do Amazon Bedrock Knowledge Bases use a vector store?` and follow the trace as described below.
4. Upload edited bytes under the same filename. Confirm the new version is active and only the revised excerpts appear in search. Delete the study note via **Delete source**, then **Run**. Ask again with **Use documents** on. With no other supporting source, chat abstains and **Generation** is skipped.

Use a disposable source for the replacement and deletion exercise.

## Use in Chat and Traces

**Use documents** sends the current question through local retrieval and uses the active indexes as evidence. **Rerank** rescores the candidates if the optional reranker is configured. Open a numbered citation to read the exact passage. In **Run trace**, select **Retrieval** for the ranking and index versions, then **Grounding** to see whether Chat used a generated answer, a labeled source excerpt, or an abstention. Do not expect a citation just because a file was uploaded: the active version must be indexed and support the question.

**Maintenance:** With the study note still indexed, check **Embedding inventory** under Knowledge Base. Each layout should show matching stored/expected vector counts. Change **Default chunking strategy**, confirm the rebuild, and click **Run**. The new default applies once the worker verifies the rebuilt indexes. On a disposable library, use **Flush Knowledge Base**, type `DELETE ALL`, then click **Run**. Expect no source rows, versions, chunks, or owned vectors, and no managed copies for purged documents. Chat runs and inbox originals remain. See the [Knowledge Base workflow](../../docs/workflows/knowledge-base.md) for recovery steps.

**Exit checklist:** The three layouts retain provenance; rerank-on and rerank-off return real scores; a Bedrock citation matches the active artifact; replacement and deletion exclude stale versions. See the [Retrieval Lab workflow](../../docs/workflows/retrieval-lab.md) for the routes and failure handling. Owners: [retrieval](../../packages/retrieval/) and [documents](../../packages/documents/).

**API:** `POST /api/retrieval/search` returns a ranked result without calling the generator. `POST /api/retrieval/compare` runs two retrieval configurations. `GET /api/retrieval/indexes/{index_id}/chunks` inspects stored passages. To see the generator and grounding stages, use `POST /api/chat` with retrieval enabled.

**Limits:** Grounded generation uses a small shortlist of passages, not the entire library. Citation and evidence checks reduce unsupported answers but cannot guarantee every inference is correct; open citations to verify important claims. Use a single, specific question; previous conversation is not supplied in document mode. Scanned PDFs require OCR outside the lab.

**Next:** [Phase 05](../05-prompt-lifecycle/README.md) explains Chat's prompt controls and how to revise the templates used with retrieved evidence. Before the bundled [Phase 06 RAG evaluation](../06-evaluations/README.md), restore exactly one active, unmodified copy of the study note; the dataset locates it by content, not filename. Leave `CACHE_ENABLED=0` until [Phase 07](../07-semantic-cache/README.md) so this walkthrough shows retrieval on each request.

## Coding

**Tools used:** Ollama embeddings, Qdrant, PostgreSQL, Python BM25 and reciprocal rank fusion (RRF), and either FastEmbed/ONNX Runtime or a compatible loopback HTTP service for optional reranking.

- **Build indexes:** [Chunking](../../packages/retrieval/chunking.py) produces fixed, semantic, and parent-child layouts with source offsets. The [index builder](../../packages/retrieval/index.py) embeds the chunks, stages their vectors, and verifies counts in Qdrant before the document worker activates the version.
- **Rank evidence:** The [search service](../../packages/retrieval/search.py) selects compatible active indexes, calls the [BM25 and RRF functions](../../packages/retrieval/ranking.py) to combine lexical and vector results, and optionally reranks the shortlist or expands parent chunks. The [HTTP reranker](../../packages/retrieval/reranker_http.py) checks the server's model ID and maps scores back to the original passage indexes.
- **Use and inspect evidence:** [Grounding](../../packages/retrieval/grounding.py) builds a bounded evidence prompt and validates the model's answer against the supplied citation options. The [retrieval API](../../apps/api/retrieval.py) and [Retrieval Lab](../../apps/web/src/retrieval.tsx) expose search comparisons without generating an answer.