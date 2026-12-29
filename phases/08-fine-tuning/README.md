# Phase 08: Fine-Tuning

**Goal:** Start from a bundled or public causal text model, teach it a response pattern, and compare it with its base before using it in Chat. The [synthetic PII dataset](../../training/datasets/pii-detection-v1.json) asks for `PII` or `NO_PII` when text contains an email address or phone number. It contains no real personal information and is not a production privacy detector.

## Set Up

Finish [Phase 07](../07-semantic-cache/README.md). From the project root (next to the [Makefile](../../Makefile)), use the existing Ubuntu, PostgreSQL, API, and web setup. PyTorch, Transformers and PEFT install into a separate virtualenv. The initial dependency install may need internet access, but bundled training needs no pretrained weights, cloud account, or accelerator. The [bundled datasets](../../training/datasets/) are original CC0-1.0 learning fixtures.

Before starting the training worker, set optional values in the **root `.env`**. `TRAINING_DEVICE=auto` selects CPU with the bundled environment; `cpu` also works explicitly. `TRAINING_THREADS=1` bounds CPU threads. `TRAINING_DATA_DIR=training/adapters` is the default artifact directory. Use a dedicated local directory. `cuda` requires a separately provisioned compatible environment and is not needed for this phase.

Install the training environment once. Use `make install-training` for a native Linux checkout. On Windows-mounted WSL, prefer `make install-training TRAINING_VENV="$HOME/.cache/genai-training"` to put the environment on native Linux storage. Set `TRAINING_VENV` to that directory in the root `.env` before starting `make api`, or pass it as an environment variable to `make api`.

Run `make up` and `make migrate`, then run `make api` and `make web` in separate terminals. **Enable Model Lab** starts the isolated native training worker. For a terminal-only setup, `make training-worker` is still available; pass the same `TRAINING_VENV` when using a custom environment. The document worker does not load training dependencies.

When upgrading an existing lab, rerun `make install-training` against the configured environment to add the JSON and Parquet readers. Run `make migrate` and restart the API and any standalone training worker. Remove an old `TRAINING_HF_MAX_MIB=256` override or set it to `10240` in the root `.env` before restarting. Existing jobs keep their pinned datasets.

If the web page still shows old controls after a file edit on a Windows-mounted checkout, restart the web server with `CHOKIDAR_USEPOLLING=1 make web`, then refresh the page.

If PostgreSQL disconnects, the training worker retries with backoff. Wait for a new readiness message. If it exhausts retries, check `make health` and `make migrate` before restarting the worker. Retry an interrupted text-model job from its pinned inputs.

## Model Lab Actions

| Action | Use it to | Expected result |
| --- | --- | --- |
| Choose **Base source**, then **Check model** for a Hub ID | Select a bundled GPT-2 profile or verify a public causal text checkpoint. | Hub verification pins a commit without downloading weights and shows the settings and bounds for that model. |
| Choose a dataset and **Queue training** | Use **PII detection (synthetic)** or upload text; set the training settings and the train, validation, and test percentages. | The worker validates and pins disjoint splits, saves checkpoints, and compares on validation and test separately. Only one job can be queued or running at a time. |
| **Reload and compare** | Reproduce the comparison from saved files. | The worker verifies the digests and scores the same held-out splits without retraining or creating another version. |
| **Save name**, download, or **Delete version** | Label, export, or retire a registered model. | Rename changes the label only. **Download trained model** exports standalone merged weights. Confirmed deletion removes weights but keeps history. |
| **Approve version** and select it in **Models** | Make the trained model available to Chat and evaluations. | Approval doesn't change the active model. The selected model can serve replies with the training worker stopped. |
| **Enable Model Lab**, **Stop worker**, and **Retry** | Start the worker, release it when idle, or rerun a failed job. | Stop does not interrupt work or stop a standalone worker. Retry uses the pinned inputs. |

## Limits and Defaults

- **Base compatibility:** Hub training accepts public causal text checkpoints with built-in Transformers implementations and safetensors weights. The default and maximum download cap is 10 GiB (`TRAINING_HF_MAX_MIB=10240`). Encoder-only models, multimodal models, gated checkpoints, remote code, and Ollama GGUF tags are not supported for new training. A successful check does not guarantee sufficient RAM or disk space.
- **Datasets:** Upload up to 10 GiB of JSON, JSON Lines, CSV, TSV, or Parquet. Use **Dataset format and fields** to map custom layouts. The default split is 80% training, 10% validation, and 10% test; uploads can instead use named splits. Each group needs at least two distinct examples. Allow space in `TRAINING_DATA_DIR` for the file and temporary index. See [Dataset formats](../../docs/workflows/model-and-training.md#dataset-formats).
- **Training and reports:** The bundled profiles prepare their tiny base offline using training data only. Fine-tuning uses LoRA internally; there is no separate training-method choice. Checkpoints save weights, not optimizer state. Metrics cover all rows in each held-out split, with up to 128 case details per split. This exercise does not measure general capability or PII detection reliability.
- **Chat serving:** Approved text models serve one turn at a time on CPU. Chat's **Max tokens** is a serving budget, not the training token limit. Older classifier and image-model records remain inspectable but are not new training or Chat choices.

## Local Walkthrough

1. Open [Model Lab](http://127.0.0.1:5173/model-lab). Under **Base source**, choose **Bundled text models** and select **Tiny local GPT-2**. A stopped worker is normal; **Queue training** starts it automatically. An install hint means the configured training interpreter is missing.
2. Select **PII detection (synthetic)** and open **View PII example**. Set training to `70%`, validation to `15%`, and test to `15%`; keep the default model settings for this walkthrough. Queue training. In **Pinned configuration**, expect 42 training rows, nine validation rows, and nine test rows. Check the observed loss, midpoint checkpoint, and the separate **Validation** and **Test** results. Neither held-out set updates the weights.
3. Use **Reload and compare** from **Artifact registry**. It verifies the dataset and model digests and scores the same rows without retraining. Open the model card, rename it with **Save name**, and use **Download trained model** for the standalone checkpoint. The artifact ID and digest do not change on rename.
4. Choose **Approve version**, then **Stop worker** while idle. Select the approved **Trained model** in [Models](http://127.0.0.1:5173/models) and try the Chat walkthrough below. On a disposable artifact, **Delete version** removes its weights and Chat listing but preserves its card and run evidence.
5. To try the Hub flow, choose **Hugging Face**, enter `hf-internal-testing/tiny-random-LlamaForCausalLM`, and click **Check model**. The compatible result shows its commit, size, and model-specific controls. Try two fine-tuning epochs on the PII example and confirm the download. This tiny checkpoint demonstrates the workflow, not model quality. For an offline lab set `TRAINING_HF_DOWNLOADS=0` before starting the API and standalone worker.
6. To use your own data, choose **Upload dataset** and map nonstandard fields. Choose **Split by percentage** or **Use dataset splits**. A missing target, duplicate prompt, or invalid split fails in **Validate**, before weights are downloaded or trained. See the [example mapping](../../docs/workflows/model-and-training.md#dataset-formats).

## Use in Chat and Traces

In [Chat](http://127.0.0.1:5173/chat), choose the approved **Trained model**, turn **Use cache** and **Use documents** off, and ask `Detect PII: The signup form requires an email address.` Expect a short label such as `NO_PII`; the sample's expected answer is not a guarantee. Inspect **Run configuration** for the exact model ID and artifact digest. Approval makes the model available to [Evaluation Studio](http://127.0.0.1:5173/evaluations) too. Merged and base-plus-adapter variants still share lineage but have separate model IDs and cache keys.

## Exit Checklist

- [x] Select a bundled causal text model or check and pin a compatible public Hub checkpoint.
- [x] Train on licensed, disjoint text splits on CPU, and reject a second submission while a job is active.
- [x] Reload weights and reproduce separate validation and test comparisons.
- [x] Rename and approve a version, verify its merged export, and run Chat with its exact artifact lineage and the training worker stopped.

**API:** `POST /api/training/hub/check` accepts `huggingface_model` and returns `huggingface_revision` and model controls. Queue the confirmed revision with your selected settings and `split`. `GET /api/training/datasets/example` serves the PII example. `GET /api/training/artifacts/{id}` returns the model card; `PATCH` on the same path accepts `display_name`. Approval and deletion require `{"confirm":true}`. `GET /api/models` lists approved variants in local provider mode. See the [workflow](../../docs/workflows/model-and-training.md#training), [training package](../../packages/training/), and [worker entry point](../../apps/worker/training.py).

**Next:** [Phase 09](../09-guardrails/README.md) teaches the input and output policy controls that apply to Chat with both installed Ollama models and approved causal variants. [Phase 10](../10-unified-observability/README.md) follows training and reload runs in Operations.

## Coding

**Tools used:** PyTorch, Transformers, PEFT, Pillow, and safetensors in an isolated Python environment; PostgreSQL for jobs and artifact metadata. Hugging Face Hub is optional for supported pretrained bases.

- **Validate and pin the inputs:** The [dataset importer](../../packages/training/imports.py) creates a local row index and disjoint splits. The [Hub checker](../../packages/training/hub.py) checks compatibility and pins the revision before weights are downloaded. The [training store](../../packages/training/store.py) pins the dataset, mapping, split plan, and settings and serializes submissions.
- **Train and compare:** The [training runtime](../../packages/training/runtime.py) starts the configured interpreter. The [training worker](../../packages/training/worker.py) loads the pinned inputs, and the [engine](../../packages/training/engine.py) fine-tunes the text model and compares reloaded weights on validation and test separately.
- **Register, export, or serve:** [Model Lab](../../apps/web/src/training-lab.tsx) uses the [training API](../../apps/api/training.py) to inspect and manage versions. The [artifact helpers](../../packages/training/artifacts.py) verify digests and package weights. Approved causal variants run through the [isolated generation entry point](../../apps/worker/generate.py), without keeping the training worker running.