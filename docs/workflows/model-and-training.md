# Model and Training Lab

## Local Models

**Trigger:** Open [Models](http://127.0.0.1:5173/models) with the API, web app, and Ollama running. Follow the [Phase 02 setup](../../phases/02-local-inference-and-ui/README.md) for the root `.env` and startup commands. [Phase 04](../../phases/04-advanced-rag/README.md) adds embeddings and optional reranking with pulled tags.

**Stages:** Opening Models or clicking **Refresh** groups installed Ollama tags by chat, embedding, or reranker role. Rank-pooling models and recognized reranker tags do not appear in the Chat picker even if Ollama reports `completion`. Choose a Chat model from **Ollama** or **Approved trained models**. **Load** warms a model and **Unload** releases it. Ollama reports CPU/GPU placement for models it runs; the lab reports CPU for its managed encoder scorer.

**State and decisions:** Loading an embedding tag does not change the embedding identity used for retrieval. Configure `EMBEDDING_MODEL_NAME` identically in the API and worker; reindex when changing it. Ollama prefers an available GPU for embeddings and falls back to CPU. **Active reranker** or **Load** selects a pulled tag for the running API. **Unload** releases it without clearing the selection. Use `RERANKER_MODEL_NAME` in `.env` for a default shared with the worker. Selecting a model does not download weights.

**Add a reranker:** Reuse an installed local chat model, or pull another text-generation tag and refresh Models. Load checks that it can return a relevance judgment through Ollama before selecting it. See [reranker setup](retrieval-lab.md#select-an-ollama-reranker) for model choices and the expected scores.

**Failures and retry:** If a tag is missing, check `ollama list` against the server configured in the lab. If a reranker is unavailable, check the per-model error. An unsuccessful load does not replace the selected reranker. `GET /api/models/local` reports the three roles and their load state; `POST /api/models/local/state` accepts a model, a role (`chat`, `embedding`, or `reranker`), and `load` or `unload`. The [inference runtime](../../packages/inference/runtime.py) and [reranker](../../packages/retrieval/reranker.py) validate model operations.

## Training

**[Phase 08](../../phases/08-fine-tuning/README.md). Trigger:** Choose a **Base source** in [Model Lab](http://127.0.0.1:5173/model-lab) to train a text model that can generate replies in Chat. **Queue training**, **Retry**, and **Reload and compare** start the configured worker when it is stopped. Run `make install-training` from the project root for the default environment, or set `TRAINING_VENV` before starting `make api` if the environment exists elsewhere.

**Models and inputs:** Bundled GPT-2 profiles build a small base offline; the Hub path starts from a pretrained causal text checkpoint. Epochs, learning rate, batch size, seed, and token limit come from the selected base. Hub settings appear after **Check model** and use the checkpoint's context limit and a smaller default learning rate and batch ceiling for larger models. The dataset split percentages are independent of the model. There is no classifier, image, or training-method picker. The installed Ollama inventory and load controls are still in [Models](http://127.0.0.1:5173/models).

**Hugging Face bases:** Hub access is enabled by default. Enter `organization/model-name` and choose **Check model**. The preflight fetches file metadata and the pinned config, not weights. If a size is missing in the repository listing, the lab checks that file's metadata. A confirmed **Queue training** downloads the checked commit after the worker validates the settings. `TRAINING_HF_MAX_MIB` defaults to `5120` (5 GiB); lower values are honored and older higher values are capped. This is a download limit, not a memory or disk requirement. Use a public, ungated, unquantized causal text checkpoint with safetensors, a built-in Transformers implementation, and a suitable license. Encoder-only and multimodal checkpoints, Ollama GGUF tags, and remote code are not supported. Set `TRAINING_HF_DOWNLOADS=0` in the root `.env` before starting the API and workers to stay offline.

**Worker:** The API launches the configured training virtualenv's native worker. Each job loads its pinned model, seed, and data. One training or reload job can be queued or running per lab database; another submission returns `409` until that job ends. A standalone `make training-worker` can serve the same queue. **Stop worker** refuses to stop queued or running work and does not stop a standalone worker. An API shutdown ends the worker it started.

**Stages:** Validate the dataset and model settings, prepare the bundled base or load the pinned checkpoint, fine-tune, and save a midpoint safetensors checkpoint. LoRA is the internal fine-tuning method; the user selects a base, not an adapter recipe. The worker reloads and compares the saved base and the trained model on validation and test separately before registering the version. No held-out rows update the model. Reloading an artifact uses its saved tokenizer and weights rather than downloading them again.

**State and decisions:** Jobs pin the dataset digest, import mapping, split plan, seed, training settings, base, resolved device, and library versions. Upload bytes are stored in `.datasets` under `TRAINING_DATA_DIR`, not PostgreSQL. Older jobs retain their original bytes or file references and split behavior. Back up the training directory with the database to preserve retries and comparisons. A model card shows dataset provenance, scores, parameters, and digests. Registration does not activate a model or change caches.

**Rename and download:** Open a model card in **Artifact registry** and save a **Model name**. This updates the display label without changing the version ID, weights, or digest. **Download base** exports the saved baseline, **Download LoRA** exports the separate adapter when present, and **Download trained model** exports either the fine-tuned classifier or a standalone checkpoint with LoRA merged. Use the base ZIP with the LoRA ZIP to keep them separate. The archives include safetensors, configuration, tokenizer files when applicable, and `model-lab.json` lineage, but not datasets or training logs. The API verifies the registered files before exporting; no Ollama import or remote download is involved.

**Use exported weights locally:** Extract each archive into its own directory. For a merged causal checkpoint, load the trained directory with Transformers `AutoModelForCausalLM` using `local_files_only=True` and `trust_remote_code=False`. For separate LoRA, load the base directory first, then attach the matching adapter directory with PEFT `PeftModel.from_pretrained`. Match the artifact ID and base digest in `model-lab.json`; don't substitute an unrelated checkpoint or tokenizer. The bundled text recipes include a `tokenizer.json` readable with `tokenizers.Tokenizer`. An export is a native checkpoint, not an Ollama tag or an installer.

**Approval and selection:** Choose **Approve version** to verify its files and record approval. For a compatible causal text artifact, **Approved trained models** in Models offers **Trained model** (merged) and **LoRA adapter** (base plus adapter). Approval does not change the active selection. Both variants run a single text turn on CPU and share the document, prompt, governance, replay, cache, and evaluation paths, subject to those workflows' normal requirements. They load verified local weights on demand without a running training worker. Text classifiers and image artifacts remain in the registry, but cannot generate Chat replies.

If the artifact is visible but absent from the Chat selector, confirm that it is causal text, approved, and that the API is using the local provider with the configured training environment. For a standalone evaluation worker, use the same artifact directory and training interpreter as the API.

**Deletion:** In the model card, confirm **Delete version** to remove its local weights and Chat listing. An in-use version or one with a pending comparison cannot be deleted. Deletion preserves the saved card and training history, including pinned dataset bytes. To reuse a deleted model, train a new version.

**Failures and retry:** The optional worker advertises its readiness independently of Chat. After a transient PostgreSQL disconnect, it retries with backoff and reacquires the worker lock before claiming jobs. Readiness is published after recovery and a successful heartbeat. Unsupported devices, invalid fixtures, and changed artifacts produce failures. Interrupted work is marked failed on reconnect or restart and can be retried from its pinned input. Partial checkpoints stay in the worker's staging directory and are not registered; retries start from the beginning.

### Dataset Formats

Use **View PII example** or **Download example** to inspect the [60 synthetic text examples](../../training/datasets/pii-detection-v1.json). They label email addresses and telephone numbers as `PII`, or their absence as `NO_PII`. The sample uses reserved identifiers, not real personal information. It is not a substitute for [Governance Studio](governance.md).

Uploads stay local and can be up to 10 GiB. Use only data you have permission to train on, without secrets or private information. The worker does not fetch files or execute dataset content. Allow additional disk space for the temporary index of mapped rows and for model artifacts. Validation runs after upload, before model download or training. Canceling the upload request does not cancel a job that has already been queued.

**JSON preview:** Selecting a JSON or JSON Lines (`.jsonl` or `.ndjson`) file checks up to 12 complete records from its first 512 KiB without saving the sample or starting the worker. **Dataset format and fields** lists detected record paths and fields. Review the suggested mode and **Mapped examples**, change the mapping if needed, and choose **Check dataset** again. The preview does not validate the full file or tokenizer limits. The worker does that before training.

| Dataset mode | How rows become text examples |
| --- | --- |
| **Input and target** | Pick one target and one or more input fields, with optional context. Use field names or JSON Pointers such as `/request/text` and `/annotation/category`. Numbers, booleans, arrays, and objects are rendered as text. |
| **Chat messages** | Use a message array (for example `/messages`) with text `content` and `role` values `system`, `user`, or `assistant`. Earlier turns form the input; the last assistant reply is the target. |
| **Text continuation** | Choose a text field or leave it blank to use the whole record as text. The first part becomes the input and the remainder is the target. This does not invent labels or teach the model to answer arbitrary questions about the records. |

Use **Add input field** and **Add context field** for up to eight selections per group. With multiple fields, the worker renders named lines in selection order, input first and context second. Selected input fields must be present; blank or missing context is omitted. Review **Mapped examples** to see how to format the same inputs at inference time. Select only fields available at prediction time, not existing verdicts or related fields that reveal the answer. The form and worker reject repeated or nested selections, such as `/annotation` as an input when `/annotation/category` is the target.

JSON can contain a root array or arrays and keyed records under custom paths. Use `$` for root records in the form. No `kind`, `name`, `license`, or bundled schema is required. Keep one usable example per record; reshape layouts with no row boundaries first. CSV and TSV use headers; those formats and Parquet support manual field mapping. Set **File format** explicitly when the extension does not choose the right reader.

In **Input and target** mode, map the following JSON with **Training records path** `/project/items`, **Input field** `/messages/0/content`, and **Target field** `label`, then choose **Split by percentage**:

```json
{
	"project": {
		"items": [
			{"messages": [{"content": "Detect PII: Reply to test@example.com."}], "label": "PII"},
			{"messages": [{"content": "Detect PII: Reply before Friday."}], "label": "NO_PII"},
			{"messages": [{"content": "Detect PII: Call at 202-555-0101."}], "label": "PII"},
			{"messages": [{"content": "Detect PII: The call starts at noon."}], "label": "NO_PII"},
			{"messages": [{"content": "Detect PII: My email is demo@example.net."}], "label": "PII"},
			{"messages": [{"content": "Detect PII: The email address is redacted."}], "label": "NO_PII"}
		]
	}
}
```

**Split by percentage:** The defaults are 80% training, 10% validation, and 10% test. Choose positive whole percentages that add up to 100. The worker pools the mapped rows and assigns deterministic holdouts, rounding counts with a minimum of two rows per group. Large datasets are read in batches. Duplicate prompts across the dataset are rejected rather than leaking into more than one group.

**Use dataset splits:** Supply separate JSON arrays or map three JSON paths, or select a **Split field** with `train`, `validation`, and `test` values. Keep at least two distinct examples per split. Targets are the desired short replies and must fit the model's training response budget. Mapped fields can be up to 65,536 characters; each JSON Lines record can be up to 2 MiB. Reports score both holdouts fully and retain up to 128 case details **per split**.

**Multi-field mapping API:** Send `input_fields` and `context_fields` as ordered lists, replacing `input_field` and `context_field` respectively. Keep one `target_field`. For example, `{"text_mode":"paired","input_fields":["/subject","/body"],"context_fields":["/language","/attachment_count"],"target_field":"/label"}`. New uploads pin the checked mapping version; older jobs retain their original mapping and formatting.

**API:** `GET /api/training/status` returns bundled bases, limits, worker readiness, and whether a job is active. `POST /api/training/hub/check` accepts `{"huggingface_model":"organization/model-name"}` and returns its revision and settings. Send a prefix as `application/octet-stream` to `POST /api/training/datasets/check` with `filename`, optional JSON `mapping`, and `partial=true` when the prefix is not the whole file. The result includes a suggested `mapping` with `text_mode`, field and record paths, mapped examples, and any sample problem. An empty record path selects the root in the API. `POST /api/training/jobs` accepts the selected `base_model_id` or checked `huggingface_model` and `huggingface_revision`, training settings, and a split plan such as `{"mode":"percentages","train":70,"validation":15,"test":15}` under `split`. For uploads, send those settings as JSON in the `settings` query parameter to `POST /api/training/jobs/upload` with raw `application/octet-stream` bytes, optional `filename`, and the reviewed JSON `mapping`. `{"mode":"provided"}` uses the dataset's splits. Job, retry, and comparison submissions require a UUID `Idempotency-Key`. Owners: [training package](../../packages/training/), [fixtures](../../training/datasets/), [API](../../apps/api/training.py), and [Model Lab](../../apps/web/src/training-lab.tsx).