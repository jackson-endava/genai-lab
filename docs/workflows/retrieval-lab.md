# Retrieval Lab

The [Bedrock study note](../../examples/bedrock-study-note.md) provides a small source for the Knowledge Bases vector-store query in the lab.

**[Phase 04](../../phases/04-advanced-rag/README.md). Trigger:** Search in `/retrieval-lab`, compare two configurations for the same query and filters, or ask in Chat with **Use documents** checked. The header shows the configured **Embedding model**; the Knowledge Base inventory shows the dimensions and actual stored counts for its active indexes.

**Run a useful comparison:** Choose one active source and hold the question and result count constant. Change one option, such as **Rerank** or chunk layout, between sides. Inspect which chunk IDs moved, whether the winning passage supports the answer, and which measured stage took longer. Retrieval Lab ranks passages without generating an answer; open [Chat and Traces](chat-and-traces.md) to check grounding and citations.

**Chunking:** The worker builds overlapping fixed windows, semantic windows that group similar adjacent text units, and a hierarchy with longer parents and searchable children. Chunks preserve Markdown heading paths or PDF page numbers and offsets into the immutable extracted artifact. In **Chunk inspector**, open a parent or child to see its text, boundary, estimated tokens, and IDs. The inspector paginates 40 passages at a time.

**Ranking:** Apply the local source/document filters. Embed the query and search Qdrant by cosine similarity; run BM25 on the same active child corpus. Reciprocal Rank Fusion (RRF) sums reciprocal contributions from the two input ranks without comparing raw scores. The selected local Ollama model judges each query/passage pair in the fused shortlist. Passages judged relevant (`1`) come first, and equal scores keep their fused order. Only final selected children can expand to parents. **Run metadata** records stage times and the model, embedding digest, and reranker revision.

## Select an Ollama Reranker

1. Use a local text-generation tag already in `ollama list`, or choose from the [Ollama examples](../../README.md#reranking-models). For example:

	```bash
	ollama pull qwen2.5:0.5b
	```

	A successful pull does not verify scoring. Ollama chat models and supported [Qwen3 text rerankers](../../README.md#optional-qwen3-rerankers) are candidates; embedding models and encoder-only rerankers cannot score through this path. No model is downloaded when you open Models or select a tag.
2. In [Models](http://127.0.0.1:5173/models), click **Refresh** and select the tag in **Active reranker**, or use its **Load** button. It is valid for a tag to be in both Chat and Reranker models. Load probes its judgment before switching. **Unload** releases its Ollama memory, shared with Chat for the same tag, but keeps the selection for on-demand use.
3. If you want the same default after API restart or in a standalone worker, set `RERANKER_MODEL_NAME` in the root `.env` to the exact tag from `ollama list`. Restart the API and any standalone worker. The lab records the pulled model's digest automatically; no manual SHA or server URL is needed.
4. Compare the same indexed question with **Rerank** off and on in Retrieval Lab. Check scores and the revision on the reranked side. In Chat, turn on **Use documents** and **Rerank**, and turn off **Use cache** to see retrieval on every request.

**Upgrading:** Replace any FastEmbed model ID or BGE/Jina encoder tag in `RERANKER_MODEL_NAME` with a local Ollama text-generation tag. The lab does not run `llama-server` or open Ollama's weight files. See [Upgrade reranking](../../README.md#upgrade-reranking) for the previous error messages. `RERANKER_CACHE_DIR`, `RERANKER_API_BASE_URL`, `RERANKER_MODEL_REVISION`, and `EMBEDDING_DEVICE` are no longer used. Changing only the scorer does not require reindexing; changing the embedding tag or digest can.

**State and decisions:** PostgreSQL activates document versions with their verified index metadata. Search requires the active version, compatible chunker and embedding tag/digest, and matching vector dimension. Chat and searches without an explicit layout use the saved Knowledge Base default. Reindex stages the current model's layouts without creating another document version. Replaced and deleted versions stop contributing evidence even if their historical artifacts still exist. The worker removes their Qdrant points after the active pointer changes. Retrieval Lab runs searches directly; an eligible [answer cache](cache-lab.md) hit in Chat can skip retrieval altogether.

**Failures and retry:** Fix the embedding tag, Qdrant readiness, or the Ollama model issue reported by Models and Infrastructure. If scoring is slow, use fewer candidates or a smaller instruction model. An explicitly requested rerank fails rather than silently switching to RRF. Reindex if dimensions or Qdrant points do not match, or retry if sources changed while a search ran. The lab bounds `top_k` to 1-8, `candidate_k` to 1-24, and the filtered corpus to 5,000 indexed chunks.

**API:** `GET /api/retrieval/settings` reports the embedding model and current default layout. `GET /api/retrieval/inventory?offset=0` reads exact Qdrant counts for a page of compatible active indexes. `GET /api/retrieval/indexes` lists index metadata (`document_id` is optional); use `GET /api/retrieval/indexes/{index_id}/chunks?offset=0` to inspect one. `POST /api/retrieval/search` takes `query` and search options at the top level, and `POST /api/retrieval/compare` takes `query` and two option objects, `left` and `right`. Grounded requests to `POST /api/chat` set `retrieval` to an options object. Owners: [API](../../apps/api/retrieval.py) and [retrieval](../../packages/retrieval/). See [Chat and Traces](chat-and-traces.md) for answer validation.