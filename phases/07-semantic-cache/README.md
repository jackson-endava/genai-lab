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
make up
make migrate
```

The [baseline schema](../../infra/migrations/0001_baseline.sql) tracks cache revisions and invalidation history. Hiding a history row does not revert its revision. Run `make api` and `make web` in separate terminals. The on-demand worker indexes saved jobs; use `make worker` if configured for manual mode or continuous inbox watching. Lookup is owned by the API. Keep embedding and artifact settings the same on the API and worker.

**Cache disabled with healthy Redis:** `make up` starts Redis but does not turn on answer caching in the API. `CACHE_ENABLED=0` or an unset value bypasses reuse. Set `CACHE_ENABLED=1` in the root `.env` and restart the API; an exported shell value overrides `.env`. `CACHE_ENABLED=1 make api` enables caching only for that launch. **Cache status unavailable** instead means the stats request failed; check the displayed error and refresh the view once it is resolved.

`CACHE_TTL_SECONDS` sets the time to live (TTL), and `CACHE_MAX_ENTRIES` bounds storage. Redis stores cached answers, Qdrant proposes semantic matches, and PostgreSQL tracks versions and invalidations.

An **exact hit** reuses an answer for the same cache key. A **semantic hit** reuses one for an equivalent question that passes the similarity and eligibility checks. A **miss** means lookup found no reusable answer; a **bypass** means lookup was skipped, for example because caching was disabled or the request was ineligible. See the [decision details](../../docs/workflows/cache-lab.md) for how scope and versions affect reuse.

Use **Lookup only** first if you are inspecting an existing lab without saving a new answer. Editing the question or request settings clears the previous result on screen, not the cache. Use **Cache activity** to inspect saved decisions or entries from earlier requests.

## Cache Controls

| Action | What it does | How to use it |
| --- | --- | --- |
| **Model only** / **Document** | Chooses a cache scope. Document mode uses one active indexed source. | Keep model, source, prompt choices, and output budget the same when checking for a repeat hit. |
| **Ask with cache** | Returns a valid hit or generates on a miss. Only eligible results are stored. | Start here to warm the cache. Check the original run ID and decision when repeating a question. |
| **Lookup only** | Inspects reuse without generating. | Repeat the exact query, try an equivalent paraphrase, then add a qualifier to compare hit and miss reasons. |
| **Fixture audit** | Checks the labeled sample queries against current cache state. | Warm the sample first; the audit does not write answers or treat unrelated questions as scored examples. |
| **Invalidate document cache** / **Invalidate model cache** | Advances the selected scope's revision and makes its earlier answers ineligible. | Use the narrow scope you intend to change. Check **Invalidations**, then look up the old question again. |
| **Entries** and **Invalidations** | Inspect reuse and cleanup history. | Deleting one entry removes that answer. Hiding an invalidation row never reverses the revision. |

## Limits and Defaults

- **Temperature must be `0`.** Cache Lab uses `0` automatically. In Chat, **Use cache** is available only for local generators that support `0`, and turning it on sets and locks the Temperature field to `0`. Turn it off to use a different temperature. An API request with a nonzero effective temperature bypasses the cache.
- **Governance is independent in Chat.** Turning **Use governance** off does not disable caching. Governed and ungoverned entries are kept separate, and the cache's sensitivity and citation checks still apply with governance off.
- **Not every reply can warm the cache.** Use a standalone question. A model-only reply that stops at the token limit is not stored; raise the budget and generate again. RAG needs a validated generated answer with current citations. Abstentions, extractive fallbacks, prompt trials, and evaluations do not seed the cache.
- **Keep the same scope and settings when checking a hit.** The model, output budget, prompt versions, and document scope affect reuse. Check **Lookup decision** and the saved **Cache** span before changing settings. Semantic matching also needs embeddings and a recognized equivalent question; similarity alone is not enough. See the [Cache Lab workflow](../../docs/workflows/cache-lab.md) for all eligibility rules.

## Local Walkthrough

1. Open [Cache Lab](http://127.0.0.1:5173/cache-lab) and check that the header shows **Cache enabled**. Choose **Model only** as the answer source. For the default question `What does AWS Bedrock mean?`, **Lookup only** on an empty cache reports a miss without generating anything. Use **Ask with cache** to generate an eligible reply. If the completion reason reports a token limit, increase **Max output tokens** and ask again. Keep the same budget for lookup. Look up the same question for an **Exact hit**, then `What is AWS Bedrock?` for a **Semantic hit** when the embedding service is configured. A model-only hit returns the saved answer without citations; it does not fact-check it.
2. In [Knowledge Base](http://127.0.0.1:5173/knowledge-base), upload the unmodified [Bedrock Cache Lab fixture](../../examples/cache-bedrock-activities.md), click **Run**, and wait for its index. Select that document in Cache Lab, keep **Top passages** at `1` and **Rerank** off, and use the seeded Document selection prompt. For this fixture, choose `qwen2.5:0.5b` in Models. Click **Load fixture question** and **Ask with cache**. The first request for `What does the document say about Affected services?` misses, loads the generator if needed, and generates a cited answer listing Amazon Bedrock, Amazon OpenSearch Service, and AWS Lambda. An extractive fallback is not cached.
3. Use **Lookup only** on the exact question, then on `What do the documents say about Affected services?`. Both hits return the answer and original citations. Try `What does the document say about Affected services today?`; the time qualifier should cause a miss. **Fixture audit** checks these three labeled questions without warming the cache. Use **Ask with cache** on a hit to inspect its trace: retrieval and generation are skipped and the decision links to the original run.
4. Choose another indexed document and ask a specific question answered by that source. No hash approval is required. A validated generated answer can warm its own cache, separate from the fixture and model-only answers.
5. On a disposable setup, use **Invalidate document cache** and confirm the selected document now misses while the model-only answer still hits. **Invalidate model cache** affects only model answers. Check **Invalidations** for the recorded revisions. Replacing the document makes its old entries stale. Prompt promotion changes the lineage of answers using that role, including RAG answers that used a System prompt.

## Use in Chat and Traces

1. After starting the API with `CACHE_ENABLED=1`, open [Chat](http://127.0.0.1:5173/chat) with a local generator and **Use cache** on. Check that the Temperature field shows `0`. Leave **Use governance** on to see policy checks in the trace, or turn it off to try the separate cache scope.
2. Ask a standalone question, then repeat it without changing the model, active prompts, or output budget. The first eligible answer can be stored; the repeat can show **Exact hit** in the **Cache** span, with a link to the origin run and **Generation** skipped. A **Miss** or **Bypass** shows why reuse was not possible.
3. For library RAG, turn on **Use documents** and keep **Use system prompt** on. Ask a question your indexed documents answer, then repeat it. A hit retains the original citations and skips retrieval as well as generation. Chat's all-library entries are separate from Cache Lab's single-document entries and from model-only answers, so warm each scope where you want to try reuse.
4. Turn off **Use cache** to compare temperatures, send previous model-only turns with Ollama, or avoid storing a new answer. A **Lookup only** request in Cache Lab never generates or stores an answer.

**Privacy and cleanup:** Active compatible indexes do not need source approval. Turn off caching for questions or sources whose answers should not be retained. In **Cache activity**, **Entries** has a confirmed delete for one cached answer; **Invalidations** removes a row from history without undoing it.

**API:** `POST /api/cache/lookup` is read-only lookup; generate an answer via `POST /api/chat` with cache requested. `GET /api/cache/stats` reports activity. See [Cache Lab](../../docs/workflows/cache-lab.md) for what makes an entry eligible and why a request might bypass reuse.

## Exit Checklist

- [x] Real exact and semantic hits retained citations and skipped inference; a high-similarity qualifier change missed.
- [x] Source replacement and prompt version changes invalidated only affected lineages; unrelated scoped hits remained usable.
- [x] Redis TTL expiry, manual invalidation replay, and normal RAG with Redis unavailable were exercised locally.
- [x] The labeled fixture audit measured observed reuse correctness without silently counting unreviewed traffic as correct.
- [x] Model-only and single-document lookups returned their own saved answers, including an indexed upload outside the former allowlist. Invalidating one namespace left the other usable.

**Next:** [Phase 08](../08-fine-tuning/README.md) adds approved model variants with distinct cache keys. [Phase 09](../09-guardrails/README.md) shows how activating a new policy revision prevents reuse of answers checked by the prior policy.

## Coding

**Tools used:** Redis for expiring answers, Qdrant and Ollama embeddings for candidate search, PostgreSQL for revisions, and FastAPI with React/TypeScript for Cache Lab.

- **Find and validate a hit:** The [cache service](../../packages/caching/service.py) tries an exact key before looking up semantic neighbors. [Eligibility rules](../../packages/caching/eligibility.py) check eligible question shapes and sensitive text. The service also checks scope, version lineage, and citation validity before allowing reuse.
- **Store and invalidate:** The [cache store](../../packages/caching/store.py) bounds the Redis entries and their lifetimes. The cache tables and functions in the [baseline schema](../../infra/migrations/0001_baseline.sql) track revisions by scope; advancing a revision makes earlier answers in that scope ineligible even before their TTL expires.
- **Explore decisions:** The [cache API](../../apps/api/cache.py) exposes lookup, statistics, and invalidation to [Cache Lab](../../apps/web/src/cache-lab.tsx). Lookup can inspect a miss without running inference.