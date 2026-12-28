# Phase 08: Fine-Tuning

**Goal:** See what changes when a small model learns from examples. Supervised fine-tuning updates the classifier encoder and head; LoRA keeps the base weights fixed and learns small weight updates. Both recipes support text and image datasets and compare on examples held out of training.

## Set Up

Finish [Phase 07](../07-semantic-cache/README.md). From the project root (next to the [Makefile](../../Makefile)), use the existing Ubuntu, PostgreSQL, API, and web setup. PyTorch, Transformers and PEFT install into a separate virtualenv. The initial dependency install may need internet access, but bundled training needs no pretrained weights, cloud account, or accelerator. The [bundled datasets](../../training/datasets/) are original CC0-1.0 learning fixtures.

Before starting the training worker, set optional values in the **root `.env`**. `TRAINING_DEVICE=auto` selects CPU with the bundled environment; `cpu` also works explicitly. `TRAINING_THREADS=1` bounds CPU threads. `TRAINING_DATA_DIR=training/adapters` is the default artifact directory. Use a dedicated local directory. `cuda` requires a separately provisioned compatible environment and is not needed for this phase.

Install the training environment once. Use `make install-training` for a native Linux checkout. On Windows-mounted WSL, prefer `make install-training TRAINING_VENV="$HOME/.cache/genai-training"` to put the environment on native Linux storage. Set `TRAINING_VENV` to that directory in the root `.env` before starting `make api`, or pass it as an environment variable to `make api`.

Run `make up` and `make migrate`, then run `make api` and `make web` in separate terminals. **Enable Model Lab** starts the isolated native training worker. For a terminal-only setup, `make training-worker` is still available; pass the same `TRAINING_VENV` when using a custom environment. The document worker does not load training dependencies.

If the web page still shows old controls after a file edit on a Windows-mounted checkout, restart the web server with `CHOKIDAR_USEPOLLING=1 make web`, then refresh the page.

If PostgreSQL disconnects, the training worker retries with backoff. Wait for a new readiness message. If it exhausts retries, check `make health` and `make migrate` before restarting the worker. Retry any interrupted job in Model Lab from its pinned inputs.

## Model Lab Actions

| Action | Use it to | Expected result |
| --- | --- | --- |
| Choose **Classifier** or **LoRA adapter** | Train text labels with BERT, learn short text replies with GPT-2 LoRA, or classify images with a compatible ViT recipe. | Available bases, dataset formats, and settings follow the recipe. A classifier does not become a Chat generator. |
| Choose **Base source**, then **Check model** for a Hub ID | Use a bundled base or verify a public text checkpoint before downloading it. | The Hub check pins a supported revision without downloading weights. An installed Ollama GGUF tag is not a training checkpoint. |
| View, download, or upload a dataset; **Queue training** | Inspect the example format or supply licensed data with separate training and validation rows. | The worker pins the data and settings, saves checkpoints, and records the baseline and held-out results. |
| **Reload and compare** | Reproduce the comparison from saved files. | The worker verifies the digest and uses the original pinned split without retraining or registering another version. |
| **Save name**, download, or **Delete version** | Label, export, or retire a registered artifact. | Rename only changes the label. Base ZIPs contain baseline weights; LoRA ZIPs contain the separate adapter; trained ZIPs contain complete tuned or merged weights. Confirmed deletion removes weights but retains history. |
| **Approve version** and select it in **Models** | Serve an approved causal model as either a merged checkpoint or base plus LoRA. | Chat and evaluations can use the selected variant without a running training worker. Approval alone does not switch the model. |
| **Enable Model Lab**, **Stop worker**, and **Retry** | Start managed training, release an idle worker, or rerun a failed job after correcting a dependency. | Stop does not interrupt work or stop a standalone worker. Retry uses the saved inputs. |

## Limits and Defaults

- **Base compatibility:** Hub training accepts compatible public text checkpoints with built-in Transformers implementations and safetensors weights. Gated models, remote code, and Ollama GGUF tags are not supported. The default Hub download cap is 256 MiB (`TRAINING_HF_MAX_MIB`); CPU is sufficient for the bundled recipes.
- **Datasets and checkpoints:** Uploads are limited to 10 MiB, with 2-256 training examples and 2-128 separate validation examples. Checkpoints save weights, not resumable optimizer state. Retry uses the pinned input files and settings. The recipe is LoRA, not QLoRA, and small held-out fixture scores do not measure general capability.
- **Chat serving:** Only approved causal text variants can generate replies, one turn at a time on CPU. The model's displayed **Max tokens** is a serving budget, not the training token limit; model-only and document mode can show different ceilings for the same artifact. Classifiers and ViT models remain available for export and held-out comparisons, not Chat generation.

## Local Walkthrough

1. Open [Model Lab](http://127.0.0.1:5173/model-lab). Choose **Classifier** or **LoRA adapter** and a **Base source**. **Worker stopped** is normal; **Queue training** starts it automatically. An install hint means the API could not find the isolated environment's Python interpreter; check the setup above. A standalone worker can process the same jobs. **Stop worker** stops only the managed worker and only when no jobs are queued or running.
2. Select **Tiny local BERT** under **Classifier**. Use **View example dataset** or **Download example dataset** to inspect the bundled JSON, then train on the bundled example or upload your own. Set seed, epochs, learning rate, and batch size, then **Queue training**. Review the pinned model and split, actual loss, midpoint checkpoint, and held-out predictions. Switch to **Compact local BERT** to train a wider base.
3. Select **LoRA adapter** with a GPT-2 text base, or choose either ViT base for image classification with either recipe. Upload the appropriate [dataset format](../../docs/workflows/model-and-training.md#dataset-formats) or the downloadable image ZIP, then queue training. For a quick image run, use two base training epochs and three fine-tuning epochs. Text bases expose a token limit, and only adapters expose LoRA rank. Expand **Installed Ollama models** to see why an installed inference tag is not selectable.
4. In **Artifact registry**, choose **Reload and compare** for either saved version. This checks the files against their registered digest and reloads both arms on the pinned split. The new run has a comparison but no training stages or new artifact. Inspect **Pinned configuration** and export **JSON**. None of these operations changes the live Chat model.
5. Click the artifact name to open its model card. Edit **Model name** and choose **Save name**; the registry changes without creating a version. Try **Download base**, **Download LoRA** (for adapters), and **Download trained model**. Expect ZIPs with safetensors, configuration, and lineage. The trained ZIP for a LoRA artifact is standalone: it has the base and adapter merged into one checkpoint.
6. On a text LoRA card, choose **Approve version** and confirm. Approval makes the variant available in Models without changing the current generator. Try it in Chat as described below. The training worker can be stopped.
7. To remove an unwanted version, open its card and confirm **Delete version**. This removes its local weights and Chat listing, but keeps its model card, pinned dataset, and run evidence. Open the saved training job and choose **Open model card** to see the retained record. Use a disposable version for this step.
8. For an optional pretrained text run, choose **Hugging Face** in **Base source**. Enter `hf-internal-testing/tiny-random-bert` for the classifier and select **Check model**. Expect a compatible result with the commit, parameter count, and download size. A nonexistent ID shows a reason without creating a job. Set two epochs, keep the bundled text dataset, then select **Queue training** and confirm the download. The worker loads and fine-tunes the checked revision. To disable public Hub access, set `TRAINING_HF_DOWNLOADS=0` in the root `.env` before starting the API and any standalone training worker. See the [workflow](../../docs/workflows/model-and-training.md#training) for limits.

## Use in Chat and Traces

In [Models](http://127.0.0.1:5173/models), select **Trained model** (merged) or **LoRA adapter** under **Approved trained models**. In [Chat](http://127.0.0.1:5173/chat), ask a question from the held-out comparison with **Use cache** off to see fresh generation. Repeat with the other variant and compare the saved model ID and artifact digest in **Run configuration**. The two variants have different model IDs and cache keys even though they share an artifact. To try document Chat, enable **Use documents** and **Use system prompt**, then inspect **Retrieval** and **Grounding**; a small model may return a source excerpt or abstain. [Evaluation Studio](http://127.0.0.1:5173/evaluations) can also pin either approved variant for a comparison. A classifier cannot be selected for Chat.

## Exit Checklist

- [x] Validate and pin licensed, disjoint data splits before training.
- [x] Run separate classifier and LoRA jobs with observed loss, safetensors checkpoints, and immutable artifact versions.
- [x] Reload saved weights and compare them with their pinned baselines using held-out examples.
- [x] Report an unavailable worker or failed job without treating it as a successful experiment.
- [x] Start the CPU worker from the API, select a base, train uploaded data, and stop only when the queue is idle.
- [x] Inspect a real model card, approve a text LoRA version for governed Chat, and delete only that version's weights while preserving its training history.
- [x] Rename a registered version without changing its digest, download all three LoRA artifact formats, and exercise both approved model variants with document retrieval and governance.

**API:** `POST /api/training/hub/check` accepts `kind`, `huggingface_model`, and optionally `max_tokens`; submit the returned `huggingface_revision` when queuing the checked base. `GET /api/training/artifacts/{id}` returns the model card; `PATCH` on the same path accepts `display_name`. `GET /api/training/artifacts/{id}/download/{base|adapter|trained}` serves a model ZIP. Approval and deletion require `{"confirm":true}`. `GET /api/models` lists approved compatible variants in local provider mode. `GET /api/training/ollama-models` explains installed tag compatibility, and `GET /api/training/datasets/{kind}/example` serves the recipe's JSON or image ZIP. See the [Model and Training Lab workflow](../../docs/workflows/model-and-training.md), [training package](../../packages/training/), and [worker entry point](../../apps/worker/training.py).

**Next:** [Phase 09](../09-guardrails/README.md) teaches the input and output policy controls that apply to Chat with both installed Ollama models and approved causal variants. [Phase 10](../10-unified-observability/README.md) follows training and reload runs in Operations.

## Coding

**Tools used:** PyTorch, Transformers, PEFT, Pillow, and safetensors in an isolated Python environment; PostgreSQL for jobs and artifact metadata. Hugging Face Hub is optional for supported pretrained bases.

- **Validate and pin the inputs:** The [dataset parser](../../packages/training/datasets.py) validates text JSON or image ZIP splits. The [Hub checker](../../packages/training/hub.py) checks compatibility and pins a revision before downloading weights. The [training store](../../packages/training/store.py) saves the data and settings with the job.
- **Train and compare:** The [training runtime](../../packages/training/runtime.py) starts the worker with the configured training interpreter. The [training worker](../../packages/training/worker.py) loads the pinned inputs; the [engine](../../packages/training/engine.py) trains a classifier or LoRA adapter, writes checkpoints, and compares held-out results against the baseline after reload.
- **Register, export, or serve:** [Model Lab](../../apps/web/src/training-lab.tsx) uses the [training API](../../apps/api/training.py) to inspect and manage versions. The [artifact helpers](../../packages/training/artifacts.py) verify digests and package weights. Approved causal variants run through the [isolated generation entry point](../../apps/worker/generate.py), without keeping the training worker running.