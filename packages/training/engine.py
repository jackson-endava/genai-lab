import math
from collections.abc import Callable
from copy import deepcopy
from importlib.metadata import version
from json import dumps
from pathlib import Path

import torch
from peft import LoraConfig, PeftModel, TaskType, get_peft_model
from tokenizers import Tokenizer, models, normalizers, pre_tokenizers
from PIL import Image
from transformers import (AutoConfig, AutoModelForCausalLM, AutoModelForSequenceClassification, AutoTokenizer,
                          BertConfig, BertForMaskedLM, BertForSequenceClassification, GPT2Config, GPT2LMHeadModel,
                          PreTrainedTokenizerBase, ViTConfig, ViTForImageClassification)

from packages.core.chat import Usage
from packages.training.contracts import AdapterCompletion, AdapterGeneration, CaseResult, Comparison, Device, LossPoint, Recipe, Score, TrainingError
from packages.training.datasets import Dataset, Example


SPECIAL = ("[PAD]", "[UNK]", "[BOS]", "[EOS]", "[SEP]", "[MASK]")
PAD, UNK, BOS, EOS, SEP, MASK = range(len(SPECIAL))
Progress = Callable[[LossPoint], None]
TextTokenizer = Tokenizer | PreTrainedTokenizerBase
LOCAL_WEIGHTS = {"local_files_only": True, "trust_remote_code": False, "use_safetensors": True}


def dependencies() -> dict[str, str]:
    return {name: version(name) for name in ("torch", "transformers", "peft", "tokenizers", "safetensors", "pillow")}


def resolve_device(requested: str) -> Device:
    if requested in {"auto", "cpu"}:
        return "cpu"
    if requested == "cuda" and torch.cuda.is_available():
        return "cuda"
    raise TrainingError("training_device", "Use TRAINING_DEVICE=cpu or install a compatible CUDA training backend.")


def load_base(recipe: Recipe, device: Device, *, vocab_size: int = 64, labels: tuple[str, ...] = ("class-0", "class-1")):
    profile = recipe.profile
    label_ids = {label: index for index, label in enumerate(labels)}
    label_names = dict(enumerate(labels))
    if profile.architecture == "bert":
        config = BertConfig(vocab_size=vocab_size, hidden_size=profile.width, num_hidden_layers=profile.layers,
                            num_attention_heads=4, intermediate_size=profile.width * 2, max_position_embeddings=recipe.max_tokens,
                            pad_token_id=PAD, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
                            num_labels=len(labels), id2label=label_names, label2id=label_ids)
        return BertForMaskedLM(config).to(device)
    if profile.architecture == "gpt2":
        config = GPT2Config(vocab_size=vocab_size, n_positions=recipe.max_tokens, n_embd=profile.width,
                            n_layer=profile.layers, n_head=4, n_inner=profile.width * 2, bos_token_id=BOS, eos_token_id=EOS,
                            pad_token_id=PAD, resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0)
        return GPT2LMHeadModel(config).to(device)
    config = ViTConfig(image_size=profile.image_size, patch_size=8, num_channels=3, hidden_size=profile.width,
                       num_hidden_layers=profile.layers, num_attention_heads=4, intermediate_size=profile.width * 2,
                       num_labels=len(labels), id2label=label_names, label2id=label_ids)
    return ViTForImageClassification(config).to(device)


def make_tokenizer(dataset: Dataset) -> Tokenizer:
    lex = pre_tokenizers.Whitespace()
    lower = normalizers.Lowercase() if dataset.kind == "classifier" else None
    corpus = [row.prompt for row in dataset.pretrain + dataset.train]
    if dataset.kind == "adapter":
        corpus.extend(row.target for row in dataset.pretrain + dataset.train)
    tokens = {token for text in corpus for token, _ in lex.pre_tokenize_str(lower.normalize_str(text) if lower else text)}
    tokenizer = Tokenizer(models.WordLevel({token: index for index, token in enumerate((*SPECIAL, *sorted(tokens - set(SPECIAL))))}, unk_token=SPECIAL[UNK]))
    tokenizer.pre_tokenizer = lex
    tokenizer.normalizer = lower
    for token in SPECIAL:
        tokenizer.add_special_tokens([token])
    return tokenizer


def ids(tokenizer: TextTokenizer, text: str) -> list[int]:
    encoded = tokenizer.encode(text, add_special_tokens=False)
    return encoded if isinstance(encoded, list) else encoded.ids


def padded(rows: list[list[int]], value: int, device: Device) -> torch.Tensor:
    width = max(map(len, rows))
    return torch.tensor([row + [value] * (width - len(row)) for row in rows], dtype=torch.long, device=device)


def classification_batch(rows: list[Example], tokenizer: TextTokenizer, recipe: Recipe, device: Device,
                         label_ids: dict[str, int]) -> dict:
    labels = torch.tensor([label_ids[row.target] for row in rows], dtype=torch.long, device=device)
    if isinstance(tokenizer, PreTrainedTokenizerBase):
        tokens = tokenizer([row.prompt for row in rows], padding=True, truncation=True, max_length=recipe.max_tokens,
                           return_token_type_ids=False, return_tensors="pt").to(device)
        return dict(tokens, labels=labels)
    tokens = padded([[BOS, *ids(tokenizer, row.prompt)[:recipe.max_tokens - 2], EOS] for row in rows], PAD, device)
    return dict(input_ids=tokens, attention_mask=tokens.ne(PAD), labels=labels)


def completion_limit(recipe: Recipe) -> int:
    return 10 if recipe.revision == "tiny-transformers-v1" else min(32, recipe.max_tokens // 2)


def prefix(prompt: str, tokenizer: TextTokenizer, recipe: Recipe) -> list[int]:
    if isinstance(tokenizer, PreTrainedTokenizerBase):
        opening = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        ending = ids(tokenizer, "\nAnswer:")
        budget = recipe.max_tokens - completion_limit(recipe) - len(opening) - len(ending)
        return [*opening, *ids(tokenizer, prompt)[:max(0, budget)], *ending]
    return [BOS, *ids(tokenizer, prompt)[:recipe.max_tokens - completion_limit(recipe) - 2], SEP]


def target_ids(tokenizer: TextTokenizer, text: str) -> list[int]:
    return ids(tokenizer, " " + text if isinstance(tokenizer, PreTrainedTokenizerBase) else text)


def generation_batch(rows: list[Example], tokenizer: TextTokenizer, recipe: Recipe, device: Device) -> dict:
    pad = tokenizer.pad_token_id if isinstance(tokenizer, PreTrainedTokenizerBase) else PAD
    eos = tokenizer.eos_token_id if isinstance(tokenizer, PreTrainedTokenizerBase) else EOS
    prefixes = [prefix(row.prompt, tokenizer, recipe) for row in rows]
    targets = [[*target_ids(tokenizer, row.target)[:completion_limit(recipe) - 1], eos] for row in rows]
    combined = [left + right for left, right in zip(prefixes, targets)]
    tokens = padded(combined, pad, device)
    labels = padded([[-100] * len(left) + right for left, right in zip(prefixes, targets)], -100, device)
    return dict(input_ids=tokens, attention_mask=padded([[1] * len(row) for row in combined], 0, device), labels=labels)


def train(model, rows: list[Example], batch, recipe: Recipe, *, series, epochs: int, rate: float,
          progress: Progress, checkpoint: Path | None = None) -> None:
    optimizer = torch.optim.AdamW([parameter for parameter in model.parameters() if parameter.requires_grad], lr=rate)
    shuffle = torch.Generator().manual_seed(recipe.seed)
    model.train()
    for epoch in range(1, epochs + 1):
        order = torch.randperm(len(rows), generator=shuffle).tolist()
        total = 0.0
        for offset in range(0, len(rows), recipe.batch_size):
            examples = [rows[index] for index in order[offset:offset + recipe.batch_size]]
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch(examples)).loss
            value = float(loss.detach())
            if not math.isfinite(value):
                raise TrainingError("nonfinite_loss", "Training produced a non-finite loss. Try a lower learning rate.", 422)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            total += value * len(examples)
        saved = checkpoint is not None and epoch == epochs // 2
        if saved:
            model.save_pretrained(checkpoint, safe_serialization=True)
        if saved or epoch in {1, epochs} or epoch % max(1, epochs // 12) == 0:
            progress(LossPoint(series=series, epoch=epoch, epochs=epochs, loss=total / len(rows), checkpoint=saved))


def train_classifier(dataset: Dataset, tokenizer: Tokenizer, recipe: Recipe, device: Device, output: Path,
                     progress: Progress, candidate_started: Callable[[], None]) -> tuple[int, int]:
    labels = tuple(sorted({row.target for row in dataset.train}))
    label_ids = {label: index for index, label in enumerate(labels)}
    base = load_base(recipe, device, vocab_size=tokenizer.get_vocab_size(), labels=labels)
    config = base.config
    masking = torch.Generator().manual_seed(recipe.seed + 1)

    def masked(rows):
        batch = classification_batch(rows, tokenizer, recipe, device, label_ids)
        tokens = batch["input_ids"]
        labels = torch.full_like(tokens, -100)
        for row_index, row in enumerate(rows):
            length = min(len(ids(tokenizer, row.prompt)), recipe.max_tokens - 2)
            pick = torch.randperm(length, generator=masking)[:max(1, length // 4)].to(device) + 1
            labels[row_index, pick] = tokens[row_index, pick]
            tokens[row_index, pick] = MASK
        return dict(input_ids=tokens, attention_mask=batch["attention_mask"], labels=labels)

    train(base, dataset.train, masked, recipe, series="pretrain", epochs=recipe.base_epochs,
          rate=recipe.base_learning_rate, progress=progress)
    base.save_pretrained(output / "base", safe_serialization=True)
    candidate = BertForSequenceClassification(config).to(device)
    candidate.bert.embeddings.load_state_dict(base.bert.embeddings.state_dict())
    candidate.bert.encoder.load_state_dict(base.bert.encoder.state_dict())
    baseline = deepcopy(candidate)
    baseline.bert.embeddings.requires_grad_(False)
    baseline.bert.encoder.requires_grad_(False)

    def batch(rows):
        return classification_batch(rows, tokenizer, recipe, device, label_ids)

    train(baseline, dataset.train, batch, recipe, series="baseline", epochs=recipe.epochs,
          rate=recipe.learning_rate, progress=progress)
    baseline.save_pretrained(output / "baseline", safe_serialization=True)
    del base, baseline
    candidate_started()
    train(candidate, dataset.train, batch, recipe, series="candidate", epochs=recipe.epochs,
          rate=recipe.learning_rate, progress=progress, checkpoint=output / "checkpoint")
    candidate.save_pretrained(output / "candidate", safe_serialization=True)
    return parameters(candidate)


def parameters(model) -> tuple[int, int]:
    return (sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
            sum(parameter.numel() for parameter in model.parameters()))


def train_adapter(dataset: Dataset, tokenizer: Tokenizer, recipe: Recipe, device: Device, output: Path,
                  progress: Progress, candidate_started: Callable[[], None]) -> tuple[int, int]:
    base = load_base(recipe, device, vocab_size=tokenizer.get_vocab_size())

    def batch(rows):
        return generation_batch(rows, tokenizer, recipe, device)

    train(base, dataset.pretrain or dataset.train, batch, recipe, series="pretrain", epochs=recipe.base_epochs,
          rate=recipe.base_learning_rate, progress=progress)
    base.save_pretrained(output / "base", safe_serialization=True)
    candidate_started()
    rank = recipe.lora_rank
    candidate = get_peft_model(base, LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=rank * 2,
                                                target_modules=["c_attn", "c_proj", "c_fc"], fan_in_fan_out=True))
    train(candidate, dataset.train, batch, recipe, series="candidate", epochs=recipe.epochs,
          rate=recipe.learning_rate, progress=progress, checkpoint=output / "checkpoint")
    candidate.save_pretrained(output / "candidate", safe_serialization=True)
    return parameters(candidate)


def image_pixels(dataset: Dataset, rows: list[Example], size: int) -> dict[str, torch.Tensor]:
    pixels = {}
    for row in rows:
        with dataset.image(row) as original, original.resize((size, size), Image.Resampling.BILINEAR) as image:
            data = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8)
            pixels[row.image or ""] = data.reshape(size, size, 3).permute(2, 0, 1).float().div_(127.5).sub_(1)
    return pixels


def image_batch(rows: list[Example], pixels: dict[str, torch.Tensor], label_ids: dict[str, int], device: Device) -> dict:
    return dict(pixel_values=torch.stack([pixels[row.image or ""] for row in rows]).to(device),
                labels=torch.tensor([label_ids[row.target] for row in rows], dtype=torch.long, device=device))


def train_images(dataset: Dataset, recipe: Recipe, device: Device, output: Path, size: int,
                 progress: Progress, candidate_started: Callable[[], None]) -> tuple[int, int]:
    labels = tuple(sorted({row.target for row in dataset.train}))
    label_ids = {label: index for index, label in enumerate(labels)}
    pixels = image_pixels(dataset, dataset.pretrain + dataset.train, size)
    base = load_base(recipe, device, labels=labels)

    def batch(rows):
        return image_batch(rows, pixels, label_ids, device)

    train(base, dataset.pretrain or dataset.train, batch, recipe, series="pretrain", epochs=recipe.base_epochs,
          rate=recipe.base_learning_rate, progress=progress)
    base.save_pretrained(output / "base", safe_serialization=True)
    if recipe.kind == "classifier":
        baseline = deepcopy(base)
        baseline.vit.requires_grad_(False)
        train(baseline, dataset.train, batch, recipe, series="baseline", epochs=recipe.epochs,
              rate=recipe.learning_rate, progress=progress)
        baseline.save_pretrained(output / "baseline", safe_serialization=True)
        candidate = base
    else:
        rank = recipe.lora_rank or 8
        candidate = get_peft_model(base, LoraConfig(r=rank, lora_alpha=rank * 2, target_modules=["query", "value"]))
    candidate_started()
    train(candidate, dataset.train, batch, recipe, series="candidate", epochs=recipe.epochs,
          rate=recipe.learning_rate, progress=progress, checkpoint=output / "checkpoint")
    candidate.save_pretrained(output / "candidate", safe_serialization=True)
    return parameters(candidate)


def check_modality(dataset: Dataset, recipe: Recipe) -> int | None:
    size = recipe.profile.image_size
    if dataset.modality != ("image" if size else "text"):
        raise TrainingError("incompatible_training_dataset", "The dataset modality does not match the selected base.", 422)
    return size


def hub_tokenizer(path: Path) -> PreTrainedTokenizerBase:
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True, trust_remote_code=False, use_fast=True)
    if tokenizer.pad_token_id is None and tokenizer.eos_token_id is not None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise TrainingError("hub_padding_token", "This tokenizer has neither a padding token nor an end-of-sequence token.", 422)
    return tokenizer


def hub_model_type(recipe: Recipe):
    return AutoModelForSequenceClassification if recipe.kind == "classifier" else AutoModelForCausalLM


def hub_config(path: Path):
    try:
        return AutoConfig.from_pretrained(path, local_files_only=True, trust_remote_code=False)
    except (OSError, ValueError, TypeError) as error:
        raise TrainingError("hub_model_incompatible", "This checkpoint does not use a supported Transformers configuration.", 422) from error


def hub_parameter_count(recipe: Recipe, config) -> int:
    max_positions = getattr(config, "max_position_embeddings", None)
    if isinstance(max_positions, int) and recipe.max_tokens > max_positions:
        raise TrainingError("hub_token_limit", f"Choose a token limit of {max_positions} or less for this model.", 422)
    try:
        with torch.device("meta"):
            skeleton = hub_model_type(recipe).from_config(config, trust_remote_code=False)
    except (OSError, ValueError, RuntimeError, TypeError, ImportError) as error:
        raise TrainingError("hub_model_incompatible", "This checkpoint is not compatible with the selected built-in Transformers recipe.", 422) from error
    if skeleton.main_input_name != "input_ids":
        raise TrainingError("hub_model_incompatible", "Hugging Face bases must accept text input for this training recipe.", 422)
    count = sum(parameter.numel() for parameter in skeleton.parameters())
    limit = 100_000_000 if recipe.kind == "classifier" else 300_000_000
    if count > limit:
        raise TrainingError("hub_model_parameters", f"Choose a {recipe.kind} base with at most {limit:,} parameters for this local lab.", 422)
    return count


def train_hub(dataset: Dataset, recipe: Recipe, device: Device, output: Path, checkpoint: Path,
              progress: Progress, candidate_started: Callable[[], None]) -> tuple[int, int]:
    tokenizer = hub_tokenizer(checkpoint)
    config = hub_config(checkpoint)
    config.pad_token_id = tokenizer.pad_token_id
    if recipe.kind == "classifier":
        labels = sorted({row.target for row in dataset.train})
        config.id2label = dict(enumerate(labels))
        config.label2id = {label: index for index, label in enumerate(labels)}
        config.problem_type = "single_label_classification"
    elif tokenizer.eos_token_id is None or any(len(target_ids(tokenizer, row.target)) >= completion_limit(recipe) for row in dataset.examples):
        raise TrainingError("hub_target_tokens", "A text LoRA base needs an EOS token and targets that fit the response token budget.", 422)
    hub_parameter_count(recipe, config)
    try:
        candidate = hub_model_type(recipe).from_pretrained(checkpoint, config=config, ignore_mismatched_sizes=recipe.kind == "classifier",
                                                          dtype=torch.float32, **LOCAL_WEIGHTS).to(device)
    except (OSError, ValueError, RuntimeError, TypeError) as error:
        raise TrainingError("hub_model_incompatible", "This checkpoint is not compatible with the selected built-in Transformers recipe.", 422) from error
    embeddings = candidate.get_input_embeddings()
    if embeddings is None or len(tokenizer) > embeddings.num_embeddings:
        raise TrainingError("hub_tokenizer_mismatch", "The tokenizer vocabulary does not match the model embeddings.", 422)
    tokenizer.save_pretrained(output / "tokenizer")
    candidate.save_pretrained(output / "base", safe_serialization=True)
    if recipe.kind == "classifier":
        def batch(rows):
            return classification_batch(rows, tokenizer, recipe, device, config.label2id)
    else:
        def batch(rows):
            return generation_batch(rows, tokenizer, recipe, device)

        rank = recipe.lora_rank
        try:
            candidate = get_peft_model(candidate, LoraConfig(task_type=TaskType.CAUSAL_LM, r=rank, lora_alpha=rank * 2,
                                                            target_modules="all-linear"))
        except (ValueError, TypeError) as error:
            raise TrainingError("hub_lora_incompatible", "PEFT could not attach LoRA to this model's linear layers.", 422) from error
    candidate_started()
    train(candidate, dataset.train, batch, recipe, series="candidate", epochs=recipe.epochs,
          rate=recipe.learning_rate, progress=progress, checkpoint=output / "checkpoint")
    candidate.save_pretrained(output / "candidate", safe_serialization=True)
    return parameters(candidate)


def fit(dataset: Dataset, recipe: Recipe, device: Device, output: Path, progress: Progress,
        candidate_started: Callable[[], None], checkpoint: Path | None = None) -> tuple[int, int]:
    size = check_modality(dataset, recipe)
    torch.manual_seed(recipe.seed)
    output.mkdir(mode=0o700)
    if checkpoint is not None:
        return train_hub(dataset, recipe, device, output, checkpoint, progress, candidate_started)
    if size is not None:
        return train_images(dataset, recipe, device, output, size, progress, candidate_started)
    tokenizer = make_tokenizer(dataset)
    if recipe.kind == "adapter" and recipe.revision != "tiny-transformers-v1" and any(
        len(ids(tokenizer, row.target)) >= completion_limit(recipe) for row in dataset.examples
    ):
        raise TrainingError("training_target_length", "A target exceeds the response token budget. Raise the token limit or shorten the targets.", 422)
    tokenizer.save(str(output / "tokenizer.json"))
    runner = train_classifier if recipe.kind == "classifier" else train_adapter
    return runner(dataset, tokenizer, recipe, device, output, progress, candidate_started)


def load_adapter(base, output: Path, device: Device):
    if not (output / "candidate/adapter_model.safetensors").is_file():
        raise TrainingError("adapter_weights", "The adapter has no safetensors weights.")
    return PeftModel.from_pretrained(base, output / "candidate", local_files_only=True).to(device)


def saved_adapter(output: Path, recipe: Recipe, *, merged: bool):
    model_type = (hub_model_type(recipe) if recipe.huggingface_model else
                  ViTForImageClassification if recipe.profile.image_size is not None else GPT2LMHeadModel)
    base = model_type.from_pretrained(output / "base", **LOCAL_WEIGHTS)
    model = load_adapter(base, output, "cpu")
    return (model.merge_and_unload(safe_merge=True) if merged else model).eval()


def merge_adapter(output: Path, recipe: Recipe, target: Path) -> None:
    if recipe.kind != "adapter":
        raise ValueError("An adapter recipe is required.")
    torch.set_num_threads(1)
    model = saved_adapter(output, recipe, merged=True)
    model.save_pretrained(target, safe_serialization=True)


def contextual_tokens(model, tokenizer: TextTokenizer, request: AdapterGeneration) -> tuple[list[int], int]:
    if isinstance(tokenizer, PreTrainedTokenizerBase):
        opening = [tokenizer.bos_token_id] if tokenizer.bos_token_id is not None else []
        ending = ids(tokenizer, "\nAnswer:")
    else:
        opening, ending = [BOS], [SEP]
    window = min(2048, getattr(model.config, "max_position_embeddings", None) or request.recipe.max_tokens)
    limit = min(request.max_tokens, window // 2, 256 if request.sources else completion_limit(request.recipe))
    budget = window - limit - len(opening) - len(ending)
    question = ids(tokenizer, f"\nQuestion: {request.prompt}" if request.sources else f"\n{request.prompt}")[:max(1, budget // 2)]
    evidence = ids(tokenizer, "".join(f"\nSource {number}: {dumps(text, ensure_ascii=False)}" for number, text in request.sources.items()))
    guidance = ids(tokenizer, request.system) if request.system else []
    remaining = budget - len(question)
    instruction_budget = remaining if not evidence else max(remaining // 3, remaining - len(evidence))
    instructions = guidance[:instruction_budget]
    return [*opening, *instructions, *evidence[:remaining - len(instructions)], *question, *ending], limit


@torch.inference_mode()
def generate_adapter(model, tokenizer: TextTokenizer, recipe: Recipe, device: Device, prompt: str, max_tokens: int,
                     temperature: float = 0, *, context: AdapterGeneration | None = None) -> AdapterCompletion:
    pad = tokenizer.pad_token_id if isinstance(tokenizer, PreTrainedTokenizerBase) else PAD
    eos = tokenizer.eos_token_id if isinstance(tokenizer, PreTrainedTokenizerBase) else EOS
    if context is not None and (context.system or context.sources):
        inputs, limit = contextual_tokens(model, tokenizer, context)
    else:
        inputs, limit = prefix(prompt, tokenizer, recipe), min(max_tokens, completion_limit(recipe))
    tokens = torch.tensor([inputs], device=device)
    generated = model.generate(input_ids=tokens, attention_mask=torch.ones_like(tokens),
                               max_new_tokens=limit, do_sample=temperature > 0,
                               pad_token_id=pad, eos_token_id=eos, **({"temperature": temperature} if temperature else {}))
    new_tokens = generated[0, tokens.shape[1]:].tolist()
    return AdapterCompletion(text=tokenizer.decode(new_tokens, skip_special_tokens=True).strip(),
                             usage=Usage(input_tokens=tokens.shape[1], output_tokens=len(new_tokens)),
                             finish_reason="stop" if new_tokens and new_tokens[-1] == eos else "length")


def complete_adapter(output: Path, request: AdapterGeneration) -> AdapterCompletion:
    if request.recipe.kind != "adapter" or request.recipe.profile.architecture != "gpt2":
        raise TrainingError("artifact_not_chat_model", "Only text LoRA artifacts generate Chat replies.")
    torch.set_num_threads(request.threads)
    if request.seed is not None:
        torch.manual_seed(request.seed)
    tokenizer = hub_tokenizer(output / "tokenizer") if request.recipe.huggingface_model else Tokenizer.from_file(str(output / "tokenizer.json"))
    model = saved_adapter(output, request.recipe, merged=request.merged)
    return generate_adapter(model, tokenizer, request.recipe, "cpu", request.prompt, request.max_tokens, request.temperature, context=request)


@torch.inference_mode()
def predict(model, rows: list[Example], tokenizer: TextTokenizer | None, recipe: Recipe, device: Device,
            pixels: dict[str, torch.Tensor] | None = None) -> tuple[list[str], Score]:
    model.eval()
    outputs = []
    loss_total = 0.0
    weight = 0
    classification = pixels is not None or recipe.kind == "classifier"
    label_ids = {label: index for index, label in model.config.id2label.items()} if classification else {}
    for offset in range(0, len(rows), recipe.batch_size):
        batch_rows = rows[offset:offset + recipe.batch_size]
        if classification:
            if pixels is not None:
                batch = image_batch(batch_rows, pixels, label_ids, device)
            else:
                assert tokenizer is not None
                batch = classification_batch(batch_rows, tokenizer, recipe, device, label_ids)
            measured = model(**batch)
            outputs.extend(model.config.id2label[index] for index in measured.logits.argmax(dim=-1).tolist())
            count = len(batch_rows)
        else:
            assert tokenizer is not None
            batch = generation_batch(batch_rows, tokenizer, recipe, device)
            measured = model(**batch)
            count = int(batch["labels"].ne(-100).sum())
            for row in batch_rows:
                outputs.append(generate_adapter(model, tokenizer, recipe, device, row.prompt, completion_limit(recipe)).text)
        loss_total += float(measured.loss) * count
        weight += count
    if not math.isfinite(loss_total):
        raise TrainingError("nonfinite_comparison", "The loaded model did not produce finite validation loss.")
    return outputs, Score(loss=loss_total / weight, total=len(rows),
                          correct=sum(output == row.target for output, row in zip(outputs, rows)))


def compare(dataset: Dataset, recipe: Recipe, device: Device, output: Path) -> Comparison:
    size = check_modality(dataset, recipe)
    tokenizer = (hub_tokenizer(output / "tokenizer") if recipe.huggingface_model else
                 Tokenizer.from_file(str(output / "tokenizer.json")) if size is None else None)
    pixels = image_pixels(dataset, dataset.validation, size) if size is not None else None
    model_type = ViTForImageClassification if size is not None else BertForSequenceClassification if recipe.kind == "classifier" else GPT2LMHeadModel
    if recipe.huggingface_model:
        model_type = hub_model_type(recipe)
    baseline_path = "baseline" if recipe.kind == "classifier" and not recipe.huggingface_model else "base"
    baseline = model_type.from_pretrained(output / baseline_path, **LOCAL_WEIGHTS).to(device)
    left, left_score = predict(baseline, dataset.validation, tokenizer, recipe, device, pixels)
    if recipe.kind == "classifier":
        del baseline
        model = model_type.from_pretrained(output / "candidate", **LOCAL_WEIGHTS).to(device)
    else:
        model = load_adapter(baseline, output, device)
    right, right_score = predict(model, dataset.validation, tokenizer, recipe, device, pixels)
    return Comparison(metric="classification_accuracy" if pixels is not None or recipe.kind == "classifier" else "format_exact_match",
                      baseline=left_score, candidate=right_score, cases=[CaseResult(
                              prompt=row.image or row.prompt, expected=row.target, baseline=before, candidate=after,
                          ) for row, before, after in zip(dataset.validation, left, right)])