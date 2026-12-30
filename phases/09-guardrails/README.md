# Phase 09: Guardrails

**Goal:** Compare and activate versioned input and output policies, then inspect how they change Chat and cache decisions. **Status:** See [local policy and trace evidence](../../IMPLEMENTATION_STATUS.md).

## Set Up

Finish [Phase 08](../08-fine-tuning/README.md). From the project root, keep the existing PostgreSQL and local Ollama settings in the root `.env`. No new environment variables, language models, or service ports are required. To try cache invalidation, set `CACHE_ENABLED=1` there before starting the API, as in [Phase 07](../07-semantic-cache/README.md).

```bash
make install-api
make up
make migrate
```

Restart `make api` and any standalone `make worker` so serving and evaluation load the policy gate. Run `make web` if needed. The [seed migration](../../infra/migrations/0002_seed_defaults.sql) initializes one permissive policy on a fresh database; loading the demo alone does not activate anything. Presidio uses installed recognizers without downloading a spaCy model.

## Design and Review a Rule

| Detector | Use it for | What it can tell you |
| --- | --- | --- |
| Word, phrase, or topic | Match configured text in a request or answer. | Matches are case-insensitive. An exact exception permits that whole normalized text for that rule only. |
| Regex | Apply a bounded pattern to a known text format. | Invalid patterns are rejected. An exact exception is available, as with phrase rules. |
| PII | Detect supported emails, phone numbers, or payment cards locally. | Results are pattern- and recognizer-based, not a guarantee of complete detection. Redaction can use literal replacement text. |
| Injection indicator | Flag built-in phrases associated with attempts to change model instructions. | This is a lexical signal, not an assessment of meaning or a complete defense. |
| JSON object | Check that model output is an object containing required fields. | This is an output-only shape check, not a validation of facts or meaning. |

Choose an input or output stage and an action. **Allow** and **Log** permit delivery, **Redact** changes matched text, and **Hold for review** and **Block** withhold it. Use **Check decision** with synthetic text to preview the selected saved version. It shows actions and rule IDs, not matched text. In **Policy comparison**, **Run comparison** checks the saved version against the active baseline. Neither action calls a language model or changes the live policy. Only **Activate policy** with an approved passing comparison changes enforcement for new runs.

## Limits and Defaults

- **Policy checks have a defined scope.** They cover governed Chat, prompt evaluations, and Cache Lab lookup, not document indexing or direct file access. Topic and injection checks look for phrases, not meaning, and the supported PII recognizers can miss data.
- **Governance does not enable or disable caching.** In Chat, **Use governance** starts on. Turning it off skips both policy stages but leaves [eligible temperature-zero caching](../07-semantic-cache/README.md#limits-and-defaults) available under a separate lineage. Activating a policy makes answers checked under older policy revisions ineligible for governed reuse.
- **A hold does not resume.** There is no review queue for held replies. If output rules are enabled, they can buffer text before it is shown; a cited reply that needs redaction is withheld rather than changed. Check the policy stages to distinguish a hold or block from a model failure.

## Local Walkthrough

Use a disposable lab or keep the exercise at **Decision preview** and **Policy comparison** if others depend on your active policy. Activation changes future governed Chat runs and their cache lineage. Use only synthetic text when trying redaction.

1. Optional: In [Cache Lab](http://127.0.0.1:5173/cache-lab), select **Model only** and use **Ask with cache** for `What is Amazon S3?`. Reuse the same settings and use **Lookup only**. Expect an exact hit once an eligible answer is stored.
2. In [Governance Studio](http://127.0.0.1:5173/governance), choose **Load demo**, inspect the topic, injection, regex, and PII rules, then **Save version**. The active version stays unchanged. Confirm the saved **Policy version** and the **Selected** number in **Decision preview**. Enter the input `Discuss the restricted topic.` and choose **Check decision**. Expect **Block**. `Define restricted topic` is an exact exception and should allow. An output sample of `Contact learner@example.com.` should show **Redact** without echoing the address. To add your own literal redaction, choose **Word or phrase** and **Redact**, enter **Text to redact**, and optionally set **Replacement text**.
3. In **Policy comparison**, select **Run comparison** on the included synthetic cases. Inspect both versions' actions alongside the expected actions, and check missed and false blocks. Against the initial permissive policy the sample expects 2/6 baseline and 6/6 candidate action matches. Check **Approve policy v…** and select **Activate policy**. Check the **Active policy** label in the page header. If the active revision changes during review, run a new comparison. On an already customized lab, observed baseline results can differ.
4. In [Chat](http://127.0.0.1:5173/chat), leave **Use governance** on and submit `Discuss the restricted topic.`. No answer should appear with the demo policy active. Follow the policy decisions as described below. Ask `What is Amazon EC2?` with governance on to see a permitted run reach **Output policy** before delivery.
5. If you warmed a cache entry, repeat the original read-only lookup. It should miss under the new policy revision; the **Invalidations** table records `policy:active`. To restore a previous policy, select it, compare against the current active policy using appropriate labeled cases, then approve and activate it as a new revision.

## Use in Chat and Traces

With **Use governance** on, the active policy applies to the next request, regardless of the selected local model. In **Run trace**, select **Input policy** for the decision, rule ID, and policy version. With **Use documents** and **Use cache** enabled, a blocked input should leave those downstream stages and **Generation** skipped. **Output policy** records the decision on a permitted run's reply. Choose **Governance Studio** from Chat to open that run, or select **Recent Chat runs** or paste the run ID in **Governance trace**. The trace shows the version recorded by the run, which can differ from the currently active version.

## Exit Checklist

- [x] Compare a candidate against the active version with permitted, denied, review, and redaction cases. Enforce explicit approval against the current baseline.
- [x] Confirm a blocked request does not reach cache or inference; reopen its sanitized trace.
- [x] Exercise a real cached answer, policy invalidation, allowed generation, and PII redaction before output delivery.

**API and owners:** `POST /api/policies/test` previews a decision on supplied text, `POST /api/policies/versions` saves a version, and promotion requires a comparison ID and explicit approval. See the [policy engine and registry](../../packages/governance/), [API](../../apps/api/policies.py), and [Governance Studio workflow](../../docs/workflows/governance.md).

**Next:** [Phase 10](../10-unified-observability/README.md) links policy decisions to Chat, cache, and evaluation runs. Replay is limited to eligible governed runs and refuses to substitute a newer policy.

## Coding

**Tools used:** Python and Pydantic, bounded regex matching, Presidio's local PII recognizers, PostgreSQL, and FastAPI with React/TypeScript.

- **Evaluate rules:** The [policy engine](../../packages/governance/policy.py) validates rules and applies the input or output detectors. It computes the decision separately from any redacted text, so trace details can report rule IDs and match counts without saving matched text.
- **Review and activate:** The [policy store](../../packages/governance/store.py) uses the governance tables in the [baseline schema](../../infra/migrations/0001_baseline.sql) to save versions and labeled comparisons. Activation with explicit approval checks the current policy revision and advances cache lineage in the same transaction.
- **Enforce and inspect:** With **Use governance** on, Chat pins the active policy and checks input before cache, retrieval, or inference, then checks any answer before delivery. The [policy API](../../apps/api/policies.py) exposes preview and activation, and [Governance Studio](../../apps/web/src/governance.tsx) shows the saved input and output decisions for a selected run.