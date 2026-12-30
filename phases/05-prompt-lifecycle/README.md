# Phase 05: Prompt Lifecycle

**Goal:** Version and try prompt templates without changing live chat until you explicitly promote one. **Status:** The [local lifecycle and rendering walkthrough](../../IMPLEMENTATION_STATUS.md) passed.

## Set Up

Complete [Phase 04](../04-advanced-rag/README.md). Keep your existing Ubuntu prerequisites, dependencies, and local Ollama tags. No new package, model, or cloud account is required. Run these commands from the project root (where the [Makefile](../../Makefile) is). Before starting the API and worker, check the project-root `.env` for the working Phase 04 settings. Use your installed Ollama chat tag for local trials. The worker and API still need matching embedding settings for document trials.

```bash
make up
make migrate
```

The [seed migration](../../infra/migrations/0002_seed_defaults.sql) initializes the Chat and Document selection prompts on a fresh lab. Rerunning `make migrate` does not reset a prompt you have promoted. Restart `make api` and `make web` in separate terminals. In manual worker mode, run `make worker` in a third terminal for document indexing. Check **Prompt registry** under [Infrastructure](http://127.0.0.1:5173/operations/infrastructure), then open [Prompt Lab](http://127.0.0.1:5173/prompt-lab).

## Versions, Trials, and Decisions

| Action | Use it to | Effect on live Chat |
| --- | --- | --- |
| **Save draft** | Save an immutable snapshot without submitting it for review. Select it as the starting point for any further edits. | None; no comparison is queued. |
| **Save candidate** / **Submit candidate** | Put a version up for review. Check **Request evaluation** to queue the selected route's dataset comparison. | None until promotion. |
| **Compare** | Preview both rendered templates and their diff with the same trial values. | None; it does not call the model. |
| **Run both versions** | Send the same message to the selected model under each template. For documents, choose a **Trial document** to narrow scope. | None; these are pinned, unscored runs. |
| **Approve**, then **Promote** | Review a candidate against the current active revision, then explicitly make it active. | Approval alone changes nothing. Promotion changes what the matching Chat prompt toggle uses. |
| **Reject** / **Roll back** | Close an unaccepted candidate or restore a previously active version. | Reject leaves live Chat alone. Rollback restores the prior version for new requests. |

Choose **Chat** to edit System guidance or **Document selection** to edit the optional RAG/User guidance. In document Chat, the active System prompt remains required; the built-in evidence and citation rules are independent of the Document template.

## Limits and Defaults

- **Trial sampling:** **Run both versions** uses the selected local model at its lowest supported temperature (usually `0`) and the [model's default output budget](../02-local-inference-and-ui/README.md#limits-and-defaults). If a trial fails, check its error and confirm the model is available and allowed by that prompt version's model tags.
- **Trial inputs:** Declare every template variable with its type. Empty trial fields use the version's saved defaults, not empty strings. **Compare** only renders the templates. **Run both versions** generates replies but does not score them or freeze the document corpus; keep the indexed source unchanged between trials or use [Phase 06](../06-evaluations/README.md) to compare frozen evidence.
- **Approval is tied to the active revision.** If the active version changes before promotion, refresh and review against the new baseline. A saved trial or a passing evaluation does not authorize promotion.

## Local Walkthrough

1. Pick **Chat** or **Document selection** in [Prompt Lab](http://127.0.0.1:5173/prompt-lab). The toolbar shows the active version; **Prompt versions** selects the version you are reviewing or copying. Confirm the number in **New version from** before editing. Click **Load AWS example** or paste the template and schema below. Loading an example does not save or activate it. **Owner** and **Change note** are required; leave **Allowed model tags** blank to use any selected model.
2. Clear **Request evaluation** for this walkthrough, then click **Save candidate**, or **Save draft** followed by **Submit candidate**. Saved versions are read-only. Edit the template or its defaults in the new-version form and save again to create a separate version. **Trial values** shows only declared variables. Leave them blank to use the saved defaults.
3. Select the candidate. Enter the example trial value and click **Compare**. Check the diff and rendered templates, then enter the trial message in **Local trial** and click **Run both versions**. If you change a trial value, click **Compare** again before approving or running the trial. In the candidate's trace, select **Render prompt** to see its version ID and rendered character count. Neither comparison changes the active version.
4. To change the live prompt, **Approve**, then **Promote**. Chat uses the new version and its saved defaults when the corresponding **Use system prompt** or **Use document prompt** toggle is on. Chat has no version picker. To undo the promotion, select the previously active version in Prompt Lab and click **Roll back**. Confirm that a later Chat trace shows the restored version.

## Use in Chat and Traces

In [Chat](http://127.0.0.1:5173/chat), **Use system prompt** uses the active Chat template. Turn it off for a model-only turn with no System template. With **Use documents** on, keep **Use system prompt** on; **Use document prompt** is optional. Turn off just the Document prompt and ask about an indexed passage: retrieval and citation checks still run. In **Run configuration** and the prompt span, confirm the rendered roles and version IDs. Repeat after promotion or rollback to see the active version change. A pinned trial in Prompt Lab does not change these live selections.

## AWS Expert System Role

Select **Chat**. This example sets the System role for a model-only trial. The active Chat System version can also supply additional guidance to document Chat.

```text
You are an AWS expert. Answer the user's AWS question for a ${audience} audience. Use exact AWS service names, state any assumptions, and be concise.
```

**Variable schema (JSON)**

```json
{"audience":{"type":"text","default":"cloud beginner"}}
```

Use `AWS expert system prompt` for the change note. Try `new cloud architect` for **audience** and `When should I choose Amazon S3 instead of Amazon EFS?` as the **Trial message**. Compare the responses and confirm the candidate trace shows the system role.

## AWS Documents User Role

Select **Document selection**. Its template joins the question and retrieved excerpts in the user message. The app supplies the grounding instructions and source numbers separately. Upload and index an AWS document in [Knowledge Base](http://127.0.0.1:5173/knowledge-base), or select one that is already indexed. You do not need to paste the document text into the template.

```text
Use the uploaded AWS documents. Focus on ${focus}. For an affected-services question, list the service names exactly as written. Do not invent missing details.
```

**Variable schema (JSON)**

```json
{"focus":{"type":"text","default":"AWS service names and their roles"}}
```

Use `AWS document answer guidance` for the change note. Try `service names listed in the affected-services section` for **focus**, select your file under **Trial document**, and ask `What are the affected services?` if that file has such a list. For the [bundled study note](../../examples/bedrock-study-note.md), ask `How do Amazon Bedrock Knowledge Bases use a vector store?` instead. Look for an answer with a citation and open it to see the supporting passage. If the model cannot produce a supported answer, the app may show a labeled source excerpt or abstain.

## Request Evaluation

**Request evaluation** records the active baseline and candidate version IDs when you save or submit a candidate. Saving a draft does not record one. With [Phase 06](../06-evaluations/README.md) running, the worker consumes the request; follow **Evaluation** in **Lifecycle history** to see it. Uncheck the option to skip automatic evaluation. **Run both versions** is a separate manual trial. Neither action promotes the candidate.

## Exit Checklist

- [x] Typed rendering and comparison work on immutable versions; drafts, candidates, and trials do not change the active pointer.
- [x] Local model runs record the exact version in live and reopened traces. Approval, promotion, rollback, and stale approval rejection were verified on disposable services.
- [x] Candidate submission writes a durable evaluation request with both version IDs, unless opted out. No score or evaluation run is shown before it exists.

**Code and API:** [Prompt registry](../../packages/prompts/), [registry routes](../../apps/api/prompts.py), and the [Prompt Lab workflow](../../docs/workflows/prompt-lab.md).

**Next:** [Phase 06](../06-evaluations/README.md) consumes the optional evaluation request recorded on a candidate submission and scores it against the pinned baseline. Check **Request evaluation** when following that exercise.

## Coding

**Tools used:** Python and Pydantic for template validation, PostgreSQL for versions and lifecycle events, FastAPI, and React/TypeScript.

- **Render a version:** [Prompt contracts and renderer](../../packages/prompts/contracts.py) validate declared variables, apply saved defaults or trial values, and compare two rendered templates without calling a model.
- **Control the active version:** The prompt registry in the [baseline schema](../../infra/migrations/0001_baseline.sql) separates saved versions from the active pointer. The [prompt store](../../packages/prompts/store.py) records draft and candidate transitions, ties approval to the active revision, and updates the pointer only on promotion or rollback. It also records a comparison request when requested on candidate submission.
- **Try it without promotion:** The [Prompt Lab UI](../../apps/web/src/prompt-lab.tsx) calls the [registry routes](../../apps/api/prompts.py) for lifecycle actions and uses the existing Chat stream for pinned trials.