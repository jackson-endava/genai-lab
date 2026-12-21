# Phase 09: Guardrails

**Goal:** Compare and activate versioned input and output policies, then inspect how they change Chat and cache decisions. See [implementation evidence](../../IMPLEMENTATION_STATUS.md).

## Set Up

Finish [Phase 08](../08-fine-tuning/README.md). From the project root, keep the existing PostgreSQL and local Ollama settings in the root `.env`. No new environment variables, language models, or service ports are required. To try cache invalidation, set `CACHE_ENABLED=1` there before starting the API, as in [Phase 07](../07-semantic-cache/README.md).

```bash
make install-api
make up
make migrate
```

Restart `make api` and any standalone `make worker` so serving and evaluation load the policy gate. Run `make web` if needed. The [migration](../../infra/migrations/0014_guardrails.sql) initializes one permissive policy; loading the demo alone does not activate anything. Presidio uses installed recognizers without downloading a spaCy model.

## Design and Review a Rule

| Detector | Use it for | What it can tell you |
| --- | --- | --- |
| Word, phrase, or topic | Match configured text in a request or answer. | Matches are case-insensitive. An exact exception permits that whole normalized text for that rule only. |
| Regex | Apply a bounded pattern to a known text format. | Invalid patterns are rejected. An exact exception is available, as with phrase rules. |
| PII | Detect supported emails, phone numbers, or payment cards locally. | Results are pattern- and recognizer-based, not a guarantee of complete detection. Redaction can use literal replacement text. |
| Injection indicator | Flag built-in phrases associated with attempts to change model instructions. | This is a lexical signal, not an assessment of meaning or a complete defense. |
| JSON object | Check that model output is an object containing required fields. | This is an output-only shape check, not a validation of facts or meaning. |

Choose an input or output stage and an action. **Allow** and **Log** permit delivery, **Redact** changes matched text, and **Hold for review** and **Block** withhold it. Preview with **Check decision** before saving cases; it shows actions and rule IDs, not the matched text. **Run comparison** checks the saved version against the active baseline. Only **Activate policy** with an approved passing comparison changes enforcement for new runs.

## Local Walkthrough

1. Optional: In [Cache Lab](http://127.0.0.1:5173/cache-lab), leave the document unset and use **Ask with cache** for `What is Amazon S3?`. Reuse the same settings and use **Lookup only**. Expect an exact hit once an eligible answer is stored.
2. In [Governance Studio](http://127.0.0.1:5173/governance), choose **Load demo**, inspect the topic, injection, regex and PII rules, then **Save version**. The active version stays unchanged. With the saved version selected, enter the input `Discuss the restricted topic.` and choose **Check decision**. Expect **Block**. `Define restricted topic` is an exact exception and should allow. An output sample of `Contact learner@example.com.` should show **Redact** without echoing the address. To add your own literal redaction, choose **Word or phrase** and **Redact**, enter **Text to redact**, and optionally set **Replacement text**.
3. Select **Run comparison** on the included synthetic cases. Inspect the expected, baseline, and candidate actions, missed blocks, and false blocks. Against the initial permissive policy the sample expects 2/6 baseline and 6/6 candidate action matches. Check **Approve policy** and select **Activate policy**. On an already customized lab, observed baseline results can differ.
4. In [Chat](http://127.0.0.1:5173/chat), leave **Use governance** on before submitting `Discuss the restricted topic.`. To inspect downstream skips, enable **Use documents** while keeping both prompt roles selected and **Use cache** on. No answer should appear. Look for the rule ID and version in **Input policy**, or choose **Governance Studio** for the full trace. With governance unchecked, both policy stages are skipped. Ask `What is Amazon EC2?` with governance on to see a permitted run reach **Output policy** before the answer is delivered.
5. If you warmed a cache entry, repeat the original read-only lookup. It should miss under the new policy revision; the **Invalidations** table records `policy:active`. To restore a previous policy, select it, compare against the current active policy using appropriate labeled cases, then approve and activate it as a new revision.

## Exit Checklist

- [x] Compare a candidate against the active version with permitted, denied, review, and redaction cases. Enforce explicit approval against the current baseline.
- [x] Confirm a blocked request does not reach cache or inference; reopen its sanitized trace.
- [x] Exercise a real cached answer, policy invalidation, allowed generation, and PII redaction before output delivery.

**API and owners:** `POST /api/policies/test` previews a decision on supplied text, `POST /api/policies/versions` saves a version, and promotion requires a comparison ID and explicit approval. See the [policy engine and registry](../../packages/governance/), [API](../../apps/api/policies.py), and [Governance Studio workflow](../../docs/workflows/governance.md).

**Limits:** Topic and injection checks match configured or built-in phrases, not meaning. The supported PII recognizers can miss data. A review hold returns no answer; there is no review queue or resume in this phase. Output rules buffer model output, and a redaction that would change a cited answer withholds that answer instead. Guardrails cover Chat, prompt evaluations, and cache answer lookup, not document indexing or direct file access.

**Next:** [Phase 10](../10-unified-observability/README.md) verifies the integrated lab and its version lineage.