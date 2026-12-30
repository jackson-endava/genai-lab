# Phase 04: Advanced RAG

**Goal:** Compare retrieval strategies and answer from current documents with inspectable citations. Retrieval-augmented generation (RAG) finds supporting passages before the model answers. **Status:** The [local API and worker walkthrough](../../IMPLEMENTATION_STATUS.md) passed.

## Set Up

Finish [Phase 03](../03-document-sync/README.md) first. Use the same Ubuntu workspace, installed Python/web dependencies, Docker Compose, and running local Ollama. Run all commands from the project root (where the [Makefile](../../Makefile) is). The [Bedrock study note](../../examples/bedrock-study-note.md) is a small example you can upload; use only other documents you have permission to process.

Add the Phase 04 settings to the **project-root `.env`** before starting or restarting both the API and worker. Keep the existing database and document paths. Use your installed local generation tag; the example uses the small tag verified in [Phase 02](../02-local-inference-and-ui/README.md).

```dotenv
MODEL_PROVIDER=local
LOCAL_MODEL_BASE_URL=http://127.0.0.1:11434
LOCAL_MODEL_NAME=qwen2.5:0.5b
EMBEDDING_MODEL_NAME=all-minilm:22m
EMBEDDING_MODEL_BASE_URL=http://127.0.0.1:11434
RERANKER_MODEL_NAME=
```

```bash
ollama pull all-minilm:22m
make up
make migrate
```

`all-minilm:22m` is about 45 MB and produces 384-dimensional embeddings. It appears under **Embedding models** in [Models](http://127.0.0.1:5173/models). Ollama chooses placement automatically: it uses the GPU when supported and falls back to CPU otherwise. **Models** shows the actual placement while loaded. Leave `EMBEDDING_MODEL_NAME` blank to keep Phase 03 parse-only behavior.

**Optional reranking:** Reuse `qwen2.5:0.5b` from Chat, or pull another supported Ollama text-generation tag. Choose it under **Models > Active reranker**. See [Select an Ollama Reranker](../../docs/workflows/retrieval-lab.md#select-an-ollama-reranker) and the [Models workflow](../../docs/workflows/model-and-training.md) for model and load controls. Set `RERANKER_MODEL_NAME` to the exact tag for a default shared by the API and worker. Leave it blank and don't load a reranker for RRF alone.

Stop any previous API and worker for this database, then run `make api` and `make web` in separate terminals. The API starts a worker for saved indexing jobs. Use `make worker` in manual mode or to watch the inbox continuously; keep embedding, reranker, and artifact settings the same as the API. Open [Retrieval Lab](http://127.0.0.1:5173/retrieval-lab). Verify **Local embeddings** and, if configured, **Local reranker** under Infrastructure, or run `curl -fsS http://127.0.0.1:8000/api/health`.

## What the Retrieval Controls Do

| Control or stage | Use it to | Expected result |
| --- | --- | --- |
| **Fixed**, **Semantic**, **Parent-child** | Compare predictable overlapping windows, grouping by meaning, and smaller matches linked to broader context. | Chunk boundaries can differ; all layouts retain version and text offsets. |
| **Source**, **Document**, **Results (top K)**, and **Candidate pool** | Scope the search, set the final result count, and control how many candidates each search can contribute. | Changing **Source** resets **Document**. The candidate pool must be at least as large as the result count. Only compatible active indexes supply evidence. |
| Dense, BM25, and RRF ranks | Compare embedding similarity (dense), keyword relevance (BM25), and reciprocal rank fusion (RRF), which combines the two rankings. | A passage can rank differently in each list. |
| **Compare** and **Rerank** | Hold the query and scope fixed while comparing options. The selected local reranker rescores the shortlist. | Turn reranking off on one side to compare it with the original fused order. |
| **Expand parents** and **Chunk inspector** | View broader context around a matched child and inspect its offsets. | Expansion supplies a parent passage when available; the child match and its lineage remain visible. |
| **Use documents** in Chat | Generate from the selected evidence and verify citations. | Open a numbered citation to inspect the supporting span. Separate a validated generated answer from a labeled source excerpt or abstention. |

## Limits and Defaults

- **The index must match the embedding model.** If the embedding tag, digest, or dimensions changed, reindex the active version before searching. Changing only the reranker does not require reindexing. A requested rerank that fails reports an error instead of silently returning the original ranking.
- **An empty result can mean a missing index.** Check **Chunk inspector** for the selected source and layout. If Knowledge Base shows **Parsed** but no **Retrieval indexes**, choose **Reindex active version**, click **Run**, and wait for success before searching again. If an index is present, try **All sources** and **All documents** to rule out an overly narrow filter.
- **Chat uses one passage.** Ask one specific question of at most 1,200 characters. Chat ranks a shortlist and selects one passage, preferring one that covers the full topic in its text when available. It uses only the current question, not earlier turns. Retrieval Lab and the search API still allow 1-8 results and default to 3.
- **A citation is not a guarantee.** Generation needs supporting evidence and enough output budget. Unsupported or incomplete generation can yield a labeled source excerpt; with no suitable evidence, Chat abstains. Open the citations to verify important claims, and check the **Retrieval** or **Grounding** span when the result is unexpected.

## Local Walkthrough

1. In **Knowledge Base**, upload the study note and click **Run**. In the job trace, check **Chunk**, **Embed**, **Stage index**, **Verify index**, then **Activate**. If the note already has a parsed-only version, select the source, click **Reindex active version**, then **Run**. Expect three layouts under **Retrieval indexes** with the same document version.
2. In **Retrieval Lab**, verify **Embedding model** shows `all-minilm:22m`. Ask `How do Amazon Bedrock Knowledge Bases use a vector store?` and select the note under **Document**. Turn on **Compare**. Use **Parent-child** and **Expand parents** on both sides. If you selected a reranker in Models, turn **Rerank** off in A and on in B; otherwise compare two chunk layouts. Inspect the dense, BM25, RRF, and final ranks, plus any rerank scores. Open **Run metadata** for timings, model revisions, and index IDs. **Chunk inspector** shows the page or section, offsets, and estimated token counts.
3. In **Chat & Traces**, check **Use documents** and, if available, **Rerank**. Keep **Use system prompt** on with the seeded defaults, and turn off **Use cache** to see retrieval on each request. Ask `How do Amazon Bedrock Knowledge Bases use a vector store?` and follow the trace as described below.
4. To verify retirement, use a disposable document and a question only that document answers. Upload edited bytes under the same filename and confirm that search returns the active version. Then choose **Delete source** and **Run**. Ask the same question again with **Use documents** on; if no supporting source remains, Chat abstains and **Generation** is skipped. Keep the original study note for Phase 06.

## Use in Chat and Traces

**Use documents** searches active indexes. **Rerank** rescores the candidates if the optional reranker is configured. From the selected passage (or its expanded parent), Chat gives the model one supporting excerpt and asks it to explain the answer. A validated reply shows the numbered source link above the explanation. Open it to see the exact cited text. In **Run trace**, select **Retrieval** for the shortlist and final rank, then **Grounding** to distinguish a generated answer from a labeled source excerpt or abstention. The active document version must be indexed and support the question.

**Maintenance:** With the study note still indexed, check **Embedding inventory** under Knowledge Base. Each layout should show matching stored/expected vector counts. Change **Default chunking strategy**, confirm the rebuild, and click **Run**. The new default applies once the worker verifies the rebuilt indexes. On a disposable library, use **Flush Knowledge Base**, type `DELETE ALL`, then click **Run**. Expect no source rows, versions, chunks, or owned vectors, and no managed copies for purged documents. Chat runs and inbox originals remain. See the [Knowledge Base workflow](../../docs/workflows/knowledge-base.md) for recovery steps.

**Exit checklist:** The three layouts retain provenance; rerank-on and rerank-off return real scores; a Bedrock citation matches the active artifact; replacement and deletion exclude stale versions. See the [Retrieval Lab workflow](../../docs/workflows/retrieval-lab.md) for the routes and failure handling. Owners: [retrieval](../../packages/retrieval/) and [documents](../../packages/documents/).

**API:** `POST /api/retrieval/search` ranks passages without generating an answer. `POST /api/retrieval/compare` runs two retrieval configurations. `GET /api/retrieval/indexes/{index_id}/chunks` inspects stored passages. To see answer generation and grounding, use `POST /api/chat` with retrieval enabled.

**Next:** [Phase 05](../05-prompt-lifecycle/README.md) explains Chat's prompt controls and how to revise the templates used with retrieved evidence. Before the bundled [Phase 06 RAG evaluation](../06-evaluations/README.md), restore exactly one active, unmodified copy of the study note; the dataset locates it by content, not filename. Leave `CACHE_ENABLED=0` until [Phase 07](../07-semantic-cache/README.md) so this walkthrough shows retrieval on each request.

## Coding

**Tools used:** Ollama embeddings, model inventory, and text scoring; Qdrant; PostgreSQL; and Python BM25 and reciprocal rank fusion (RRF).

- **Build indexes:** [Chunking](../../packages/retrieval/chunking.py) produces fixed, semantic, and parent-child layouts with source offsets. The [index builder](../../packages/retrieval/index.py) embeds the chunks, stages their vectors, and verifies counts in Qdrant before the document worker activates the version.
- **Rank evidence:** The [search service](../../packages/retrieval/search.py) selects compatible active indexes, calls [BM25 and RRF](../../packages/retrieval/ranking.py), and asks the [Ollama tag scorer](../../packages/retrieval/reranker.py) to judge the shortlist when selected. The scorer records the installed tag's revision and leaves the fused order intact for ties.
- **Use and inspect evidence:** [Grounding](../../packages/retrieval/grounding.py) builds a bounded evidence prompt and validates the model's answer against the supplied citation options. The [retrieval API](../../apps/api/retrieval.py) and [Retrieval Lab](../../apps/web/src/retrieval.tsx) expose search comparisons without generating an answer.