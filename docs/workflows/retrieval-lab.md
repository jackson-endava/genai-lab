# Retrieval Lab

The [Bedrock study note](../../examples/bedrock-study-note.md) provides a small source for the Knowledge Bases vector-store query in the lab.

**[Phase 04](../../phases/04-advanced-rag/README.md). Trigger:** Search in `/retrieval-lab`, compare two configurations for the same query and filters, or ask in Chat with **Use documents** checked. The header shows the configured **Embedding model**; the Knowledge Base inventory shows the dimensions and actual stored counts for its active indexes.

**Run a useful comparison:** Choose one active source and hold the question and result count constant. Change one option, such as **Rerank** or chunk layout, between sides. Inspect which chunk IDs moved, whether the winning passage supports the answer, and which measured stage took longer. Retrieval Lab ranks passages without generating an answer; open [Chat and Traces](chat-and-traces.md) to check grounding and citations.

**Chunking:** The worker builds overlapping fixed windows, semantic windows that group similar adjacent text units, and a hierarchy with longer parents and searchable children. Chunks preserve Markdown heading paths or PDF page numbers and offsets into the immutable extracted artifact. In **Chunk inspector**, open a parent or child to see its text, boundary, estimated tokens, and IDs. The inspector paginates 40 passages at a time.

**Ranking:** Apply the local source/document filters. Embed the query and search Qdrant by cosine similarity; run BM25 on the same active child corpus. Reciprocal Rank Fusion (RRF) sums reciprocal contributions from the two input ranks without comparing raw scores. When enabled, a cached FastEmbed cross-encoder or a compatible loopback server scores each query/passage pair from the fused shortlist. Compare scores within a run; their scale depends on the model and runtime. Only final selected children can expand to parents. **Run metadata** shows measured stage times and the model, embedding digest, and reranker revision.

## Use a Local Rerank Server

The error `Choose a reranker supported by the installed FastEmbed runtime` means the configured name is not a FastEmbed ONNX model ID. For example, `qllama/bge-reranker-v2-m3:q8_0` is an Ollama registry tag for a quantized GGUF reranker, not a FastEmbed snapshot. Pulling it into Ollama does not expose a rerank API. Use cached MiniLM for the default FastEmbed path, or serve a compatible reranker separately:

1. Obtain a readable GGUF file and a reranking-capable [llama.cpp build](https://github.com/ggml-org/llama.cpp/releases). If the tag is already installed, `ollama show --modelfile qllama/bge-reranker-v2-m3:q8_0` normally lists its local `FROM` blob. Use that file if readable, or obtain the corresponding GGUF from a trusted source. Do not change Ollama's file permissions. Set `RERANKER_GGUF` in the shell to the absolute path of the existing model file.
2. From the project root, start a dedicated scoring server in its own terminal. This example serves the local file on CPU under an alias matching the Ollama tag:

	```bash
	llama-server --model "$RERANKER_GGUF" \
	  --alias 'qllama/bge-reranker-v2-m3:q8_0' \
	  --host 127.0.0.1 --port 8081 --reranking --n-gpu-layers 0 \
	  --ctx-size 2048 --batch-size 2048 --ubatch-size 2048 --parallel 1
	```

3. Check `curl -fsS http://127.0.0.1:8081/v1/models` for the exact served ID. Run `sha256sum "$RERANKER_GGUF"`. In the root `.env`, use the served ID and replace the placeholder with the checksum from that command:

	```dotenv
	RERANKER_MODEL_NAME=qllama/bge-reranker-v2-m3:q8_0
	RERANKER_API_BASE_URL=http://127.0.0.1:8081
	RERANKER_MODEL_REVISION=sha256:<64-character-checksum>
	```

	Keep the same model and scoring settings behind this ID. The lab records the checksum you supply; it cannot inspect the server's weights. Update the revision when replacing the weights, and use a new served ID when changing scoring settings. Do not send passages to a service that forwards requests off-machine.
4. Restart `make api` and any standalone `make worker` with the same settings. **Models** shows the configured ID as managed by the server; **Infrastructure** checks that it can score a short public example. In **Retrieval Lab**, compare the same indexed question with **Rerank** off and on. Look for scores and the pinned revision on the reranked side. In Chat, turn on **Use documents** and **Rerank**; leave **Use cache** off to see the retrieval stages on every request.

The lab accepts a loopback HTTP server that lists the exact model ID at `GET /v1/models` and returns that ID with one finite `{index, relevance_score}` entry per supplied passage from `POST /v1/rerank`. Chat-only and embedding-only models are not rerankers. To switch back to FastEmbed, clear both HTTP settings and set `RERANKER_MODEL_NAME` to a cached FastEmbed ID. Changing the scorer does not require reindexing; changing the embedding model can.

**State and decisions:** PostgreSQL activates document versions with their verified index metadata. Search requires the active version, compatible chunker and embedding tag/digest, and matching vector dimension. Chat and searches without an explicit layout use the saved Knowledge Base default. Reindex stages the current model's layouts without creating another document version. Replaced and deleted versions stop contributing evidence even if their historical artifacts still exist. The worker removes their Qdrant points after the active pointer changes. Retrieval Lab runs searches directly; an eligible [answer cache](cache-lab.md) hit in Chat can skip retrieval altogether.

**Failures and retry:** Fix the embedding tag, local Qdrant readiness, cached ONNX files, or local scoring server reported by Infrastructure. If the server lacks `POST /v1/rerank`, check the port and the `--reranking` flag. If a query/passage pair exceeds the scorer's context or batch size, adjust the local server's limits or use a shorter passage layout. An explicitly requested rerank fails rather than silently switching to RRF. Reindex if dimensions or Qdrant points do not match, or retry if sources changed while a search ran. The lab bounds `top_k` to 1-8, `candidate_k` to 1-24, and the filtered corpus to 5,000 indexed chunks.

**API:** `GET /api/retrieval/settings` reports the embedding model and current default layout. `GET /api/retrieval/inventory?offset=0` reads exact Qdrant counts for a page of compatible active indexes. `GET /api/retrieval/indexes` lists index metadata (`document_id` is optional); use `GET /api/retrieval/indexes/{index_id}/chunks?offset=0` to inspect one. `POST /api/retrieval/search` takes `query` and search options at the top level, and `POST /api/retrieval/compare` takes `query` and two option objects, `left` and `right`. Grounded requests to `POST /api/chat` set `retrieval` to an options object. Owners: [API](../../apps/api/retrieval.py) and [retrieval](../../packages/retrieval/). See [Chat and Traces](chat-and-traces.md) for answer validation.