# Phase 07: Semantic Cache

**Goal:** Reuse eligible local model and RAG answers without ignoring scope, intent, or versions. **Status:** The [local walkthrough](../../IMPLEMENTATION_STATUS.md) passed.

## Set Up

Finish [Phase 06](../06-evaluations/README.md) and keep the existing Ubuntu dependencies, local Ollama chat and embedding models, and database settings. From the project root (where the [Makefile](../../Makefile) is), configure the **root `.env`** before starting or restarting the API. No new package, model, or cloud account is required.

```dotenv
CACHE_ENABLED=1
CACHE_TTL_SECONDS=900
CACHE_MAX_ENTRIES=128
```

```bash
make up migrate
```

The [cache migration](../../infra/migrations/0008_semantic_cache.sql) adds revisions and invalidation history. The [cleanup migration](../../infra/migrations/0009_cache_cleanup.sql) allows removing history rows from view without reverting their revisions. Run `make api` and `make web` in separate terminals. The on-demand worker indexes saved jobs; use `make worker` if configured for manual mode or continuous inbox watching. Lookup is owned by the API. Keep embedding and artifact settings the same on the API and worker. `CACHE_ENABLED=0` (default) bypasses reuse.

`CACHE_TTL_SECONDS` bounds how long an entry can be reused, and `CACHE_MAX_ENTRIES` bounds storage. Redis stores exact answers; Qdrant proposes semantic matches; PostgreSQL tracks the revisions and invalidations used to decide whether an entry is still eligible.

## Cache Controls

| Action | What it does | How to use it |
| --- | --- | --- |
| **Model only** / **Document** | Chooses a cache scope. Document mode uses one active indexed source. | Keep model, source, prompt choices, and output budget the same when checking for a repeat hit. |
| **Ask with cache** | Returns a valid hit or generates on a miss. Only eligible results are stored. | Start here to warm the cache. Check the original run ID and decision when repeating a question. |
| **Lookup only** | Inspects reuse without generating. | Repeat the exact query, try an equivalent paraphrase, then add a qualifier to compare hit and miss reasons. |
| **Fixture audit** | Checks the labeled sample queries against current cache state. | Warm the sample first; the audit does not write answers or treat unrelated questions as scored examples. |
| **Invalidate document cache** / **Invalidate model cache** | Advances the selected scope's revision and makes its earlier answers ineligible. | Use the narrow scope you intend to change. Check **Invalidations**, then look up the old question again. |
| **Entries** and **Invalidations** | Inspect reuse and cleanup history. | Deleting one entry removes that answer. Hiding an invalidation row never reverses the revision. |

## Local Walkthrough

1. Open [Cache Lab](http://127.0.0.1:5173/cache-lab) and choose **Model only** as the answer source. For the default question `What does AWS Bedrock mean?`, **Lookup only** on an empty cache reports a miss without generating anything. Use **Ask with cache** to generate an eligible reply. If the completion reason reports a token limit, increase **Max output tokens** and ask again. Keep the same budget for lookup. Look up the same question for an **Exact hit**, then `What is AWS Bedrock?` for a **Semantic hit** when the embedding service is configured. Both return the saved reply without citations. A model-only hit reuses an answer; it does not fact-check it.
2. In [Knowledge Base](http://127.0.0.1:5173/knowledge-base), upload the unmodified [Bedrock Cache Lab fixture](../../examples/cache-bedrock-activities.md), click **Run**, and wait for its index. Select that document in Cache Lab, keep **Top passages** at `1` and **Rerank** off, and use the seeded Document selection prompt. Cache Lab follows the local model selection, including trained variants. For this fixture, choose `qwen2.5:0.5b` in Models. Click **Load fixture question** and **Ask with cache**. The first request for `What does the document say about Affected services?` misses, loads the generator if needed, and generates a cited answer listing Amazon Bedrock, Amazon OpenSearch Service, and AWS Lambda. An extractive fallback is not cached.
3. Use **Lookup only** on the exact question, then on `What do the documents say about Affected services?`. Both hits return the answer and original citations. Try `What does the document say about Affected services today?`; the time qualifier should cause a miss. **Fixture audit** checks these three labeled questions without warming the cache. Use **Ask with cache** on a hit to inspect its trace: retrieval and generation are skipped and the decision links to the original run.
4. Choose another indexed document and ask a specific question answered by that source. No hash approval is required. A validated generated answer can warm its own cache, separate from the fixture and model-only answers.
5. On a disposable setup, use **Invalidate document cache** and confirm the selected document now misses while the model-only answer still hits. **Invalidate model cache** affects only model answers. Check **Invalidations** for the recorded revisions. Replacing the document makes its old entries stale. Prompt promotion changes the lineage of answers using that role, including RAG answers that used a System prompt.

In [Chat](http://127.0.0.1:5173/chat), **Use governance** and **Use cache** start on for independent local questions at temperature `0`. Enable **Use documents** and **Use system prompt** to try library RAG. **Use document prompt** is optional and changes the cache lineage. All-library, single-document, and model-only cache namespaces do not share entries.

**Bypass and cleanup:** Active compatible indexes do not need source approval. The cache still checks governance, sensitivity patterns, and current citations. Turn off caching for questions or sources whose answers should not be retained. In **Cache activity**, **Entries** has a confirmed delete for one cached answer; **Invalidations** removes a row from history without undoing it.

**API:** `POST /api/cache/lookup` is read-only lookup; generate an answer via `POST /api/chat` with cache requested. `GET /api/cache/stats` reports activity. See [Cache Lab](../../docs/workflows/cache-lab.md) for what makes an entry eligible and why a request might bypass reuse.

## Exit Checklist

- [x] Real exact and semantic hits retained citations and skipped inference; a high-similarity qualifier change missed.
- [x] Source replacement and prompt version changes invalidated only affected lineages; unrelated scoped hits remained usable.
- [x] Redis TTL expiry, manual invalidation replay, and normal RAG with Redis unavailable were exercised locally.
- [x] The labeled fixture audit measured observed reuse correctness without silently counting unreviewed traffic as correct.
- [x] Model-only and single-document lookups returned their own saved answers, including an indexed upload outside the former allowlist. Invalidating one namespace left the other usable.

**Limits:** Phase 07 caches eligible governed single-turn local answers. RAG additionally requires a validated generated answer with current citations. Similarity plus a narrow question-frame rule is not general paraphrase understanding. Trials, evaluations, fallback excerpts, and requests rejected by sensitivity checks do not seed the cache. See the [Cache Lab workflow](../../docs/workflows/cache-lab.md), [cache implementation](../../packages/caching/), and [API routes](../../apps/api/cache.py) for scope, limits, and error handling. **Next:** [Phase 08](../08-fine-tuning/README.md) trains and compares local classifiers and adapters.