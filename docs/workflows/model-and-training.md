# Model and Training Lab

## Local Models

**Trigger:** Open [Models](http://127.0.0.1:5173/models) with the API, web app, and Ollama running. Follow the [Phase 02 setup](../../phases/02-local-inference-and-ui/README.md) for the root `.env` and startup commands. [Phase 04](../../phases/04-advanced-rag/README.md) adds embeddings and the optional offline reranker.

**Stages:** Opening Models or clicking **Refresh** discovers installed Ollama tags by their reported chat or embedding capabilities. Choose a Chat model from **Ollama** or **Approved trained models**. **Load** warms an Ollama model and **Unload** releases it. Ollama holds explicitly loaded tags for up to five minutes when idle and reports CPU/GPU placement when available. Inference and indexing can still load models on demand.

**State and decisions:** Loading an Ollama embedding tag does not select it for retrieval. Configure `EMBEDDING_MODEL_NAME` identically in the API and worker, restart them, and reindex when changing it. The separate **Reranker models** list discovers compatible FastEmbed/ONNX snapshots in `RERANKER_CACHE_DIR`, not Ollama chat tags. Load any listed model to select it for live reranked requests. Switching releases the previous CPU session after the new model loads. Unload releases memory but keeps the selection for on-demand use. Selection in Models lasts for the API process. To set the default after restart or choose the worker's evaluation reranker, set `RERANKER_MODEL_NAME` in `.env` and restart the relevant process. No model is downloaded by this screen.

**Add a reranker:** From the project root, run `make install-reranker` if needed. Run `.venv/bin/python -m scripts.fetch_reranker --list` to see the names supported by the installed version. To provision a compatible model explicitly, run `.venv/bin/python -m scripts.fetch_reranker 'jinaai/jina-reranker-v1-tiny-en'` or supply another listed name; this may download weights. Models shows complete snapshots after **Refresh**. Keep the configured cache directory dedicated to compatible snapshots.

**Failures and retry:** If a tag is missing, check `ollama list`. If a reranker is missing, check its compatibility and required files in the local cache. An unsuccessful load does not replace the selected model. `GET /api/models/local` reports the Ollama groups, selected reranker status, and cached reranker list; `POST /api/models/local/state` accepts a model, a role (`chat`, `embedding`, or `reranker`), and `load` or `unload`. The [inference runtime](../../packages/inference/runtime.py) and [retrieval runtime](../../packages/retrieval/search.py) validate local model operations.

## Training

**[Phase 08](../../phases/08-fine-tuning/README.md). Trigger:** Choose **Classifier** or **LoRA adapter** and a **Base source** in [Model Lab](http://127.0.0.1:5173/model-lab). **Queue training**, **Retry**, and **Reload and compare** start the configured worker when it is stopped. Run `make install-training` from the project root for the default environment, or set `TRAINING_VENV` before starting `make api` if the environment already exists elsewhere.

**Models and inputs:** BERT profiles classify text, GPT-2 profiles learn text responses with LoRA, and ViT profiles classify images either by full fine-tuning or with LoRA. The chosen recipe and base determine the displayed controls, defaults, and bounds. Seed, epoch counts, learning rates, and batch size apply to all; the token limit applies only to text, and rank applies only to LoRA. Disabled worker state does not change the available inputs.

**Hugging Face bases:** Hub access is enabled by default. Choose **Hugging Face**, enter `organization/model-name`, and select **Check model**. The preflight fetches public file metadata and a pinned config, not weights. It checks access, safetensors metadata, the built-in text architecture, the token limit, and parameter and download budgets. Once it succeeds, confirm **Queue training** to download the checked commit. The worker rechecks metadata and validates the downloaded tokenizer and weights as it prepares training. No credentials, datasets, remote code, or pickle weights are needed. Set `TRAINING_HF_DOWNLOADS=0` in the root `.env` before starting the API and any standalone training worker to keep Hub access off. `TRAINING_HF_MAX_MIB` defaults to `256` (maximum `1024`); classifier and causal LoRA bases are limited to 100 and 300 million parameters, respectively. Use a public model with a suitable license. Bundled ViT remains available for images.

**Ollama compatibility:** **Installed Ollama models** shows each tag's format, family, quantization, and why it is excluded. Inference tags are not training checkpoints. Model Lab cannot import Ollama GGUF weights and does not substitute a different model for an excluded tag.

**Worker:** The API launches only the configured training virtualenv's native worker. Each job loads its own pinned model, seed, and data. A standalone `make training-worker` can serve the same queue. **Stop worker** refuses queued or running work and never stops a standalone worker. An API shutdown ends the worker it started; use a standalone worker when training must continue across API restarts.

**Stages:** Validate the dataset and model settings, prepare a bundled base or load the public pretrained checkpoint, fine-tune, and save a midpoint safetensors checkpoint. The worker reloads both arms before registering the version. Bundled classifiers compare a trained frozen-encoder head with full fine-tuning; Hub classifiers compare the initial loaded model and head against the tuned result. LoRA compares the same saved base with and without the adapter. A reloaded version uses the saved local tokenizer and weights, not another download.

**State and decisions:** Jobs pin exact dataset bytes, seed, hyperparameters, model recipe, resolved device and library versions. Click an artifact name for its model card, including the dataset provenance, held-out scores, parameters, and digests. Reload verifies integrity and does not create another version. Registration does not activate a model or change caches.

**Rename and download:** Open a model card in **Artifact registry** and save a **Model name**. This updates the display label without changing the version ID, weights, or digest. **Download base** exports the saved baseline, **Download LoRA** exports the separate adapter when present, and **Download trained model** exports either the fine-tuned classifier or a standalone checkpoint with LoRA merged. Use the base ZIP with the LoRA ZIP to keep them separate. The archives include safetensors, configuration, tokenizer files when applicable, and `model-lab.json` lineage, but not datasets or training logs. The API verifies the registered files before exporting; no Ollama import or remote download is involved.

**Use exported weights locally:** Extract each archive into its own directory. For a merged causal checkpoint, load the trained directory with Transformers `AutoModelForCausalLM` using `local_files_only=True` and `trust_remote_code=False`. For separate LoRA, load the base directory first, then attach the matching adapter directory with PEFT `PeftModel.from_pretrained`. Match the artifact ID and base digest in `model-lab.json`; don't substitute an unrelated checkpoint or tokenizer. The bundled text recipes include a `tokenizer.json` readable with `tokenizers.Tokenizer`. An export is a native checkpoint, not an Ollama tag or an installer.

**Approval and selection:** Choose **Approve version** to verify its files and record approval. For a compatible causal text artifact, **Approved trained models** in Models offers **Trained model** (merged) and **LoRA adapter** (base plus adapter). Approval does not change the active selection. Both variants run a single text turn on CPU and share the document, prompt, governance, replay, cache, and evaluation paths, subject to those workflows' normal requirements. They load verified local weights on demand without a running training worker. Text classifiers and image artifacts remain in the registry, but cannot generate Chat replies.

If the artifact is visible but absent from the Chat selector, confirm that it is causal text, approved, and that the API is using the local provider with the configured training environment. For a standalone evaluation worker, use the same artifact directory and training interpreter as the API.

**Deletion:** In the model card, confirm **Delete version** to remove its local weights and Chat listing. An in-use version or one with a pending comparison cannot be deleted. Deletion preserves the saved card and training history, including pinned dataset bytes. To reuse a deleted model, train a new version.

**Failures and retry:** The optional worker advertises its readiness independently of Chat. After a transient PostgreSQL disconnect, it retries with backoff and reacquires the worker lock before claiming jobs. Readiness is published after recovery and a successful heartbeat. Unsupported devices, invalid fixtures, and changed artifacts produce failures. Interrupted work is marked failed on reconnect or restart and can be retried from its pinned input. Partial checkpoints stay in the worker's staging directory and are not registered; retries start from the beginning.

### Dataset Formats

Use **View example dataset** to open the bundled text JSON or **Download example dataset** to get the matching JSON or synthetic image ZIP. Both image examples are ready to upload to their respective ViT recipe. Viewing or downloading does not queue a job.

Uploads stay local and are stored with the queued job for exact retry and reload. Use only data you have permission to train on, without secrets or private information. The worker does not fetch files, execute dataset content, or use validation examples for training. Maximum upload size is 10 MiB. Use 2-256 training examples, 2-128 validation examples, and at most 256 optional base examples. Keep all examples distinct across splits.

**Text:** Upload a JSON file with `schema_version` (optional, defaults to `1`), `name`, `version`, `kind`, `license`, `provenance`, `train`, and `validation`. Each row has a `prompt` and `target`. This classifier example uses two of the allowed 2-32 labels; validation labels must occur in training.

```json
{
	"name": "text-example", "version": 1, "kind": "classifier", "license": "CC0-1.0",
	"provenance": "Synthetic label examples",
	"train": [{"prompt": "Find a note", "target": "lookup"}, {"prompt": "Good morning", "target": "greeting"}],
	"validation": [{"prompt": "Search the library", "target": "lookup"}, {"prompt": "Hello there", "target": "greeting"}]
}
```

For GPT-2 LoRA, set `kind` to `adapter` and make each target the desired short response. An optional `pretrain` split supplies separate base examples; otherwise base training uses `train`. Responses must fit within the selected token budget. BERT pretrains on its training prompts; omit `pretrain` for that recipe.

**Images:** Include a `dataset.json` manifest at the ZIP root with the same metadata, `modality: "image"`, and `kind: "classifier"` or `"adapter"`. Replace the text rows with `{"image": "train/red.png", "target": "red"}` and similar rows for a second label and at least two distinct validation files. Include only the referenced PNGs or JPEGs. Use relative paths, max 512 KiB per image and max 1024 by 1024 pixels. The selected ViT resizes images to its input size. A ZIP may expand to at most 20 MiB and must not contain links or duplicate images. From the dataset folder, package the manifest and image folders with `python3 -m zipfile -c images.zip dataset.json train validation`.

**API:** `GET /api/training/status` returns the catalog, input controls, and worker status. `POST /api/training/enable` takes `kind` and `base_model_id`; `POST /api/training/stop` stops an idle managed worker. `POST /api/training/jobs` accepts JSON settings for bundled text; `POST /api/training/jobs/upload` uses a `settings` JSON query parameter and raw `application/octet-stream` dataset bytes. Job, retry, and artifact-comparison submissions require a UUID `Idempotency-Key`. Owners: [training package](../../packages/training/), [fixtures and dependencies](../../training/), [API](../../apps/api/training.py), and [Model Lab](../../apps/web/src/training-lab.tsx).