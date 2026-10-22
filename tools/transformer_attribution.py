"""Offline transformer training and inference for Name That LLM.

The caller owns the prompt-grouped development/holdout split. This module only
evaluates the explicitly supplied validation dataframe; inference never reads
labels. It needs torch, transformers, peft, sentencepiece, pandas and sklearn.
"""

from __future__ import annotations

import gc
import json
import math
import random
import re
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, recall_score
from torch import nn
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoModelForSequenceClassification, AutoTokenizer


@dataclass
class TrainConfig:
    model_name_or_path: str
    method: str = "lora"
    epochs: int = 10
    learning_rate: float = 2e-4
    head_learning_rate: float | None = None
    max_length: int = 384
    batch_size: int = 4
    gradient_accumulation: int = 8
    seed: int = 42
    lora_r: int = 16
    lora_alpha: int = 32
    patience: int = 3
    freeze_embeddings: bool = False
    # Group every training prompt into one batch. batch_size then controls only
    # validation/inference; gradient_accumulation counts complete prompt batches.
    prompt_batches: bool = False

    def __post_init__(self):
        if self.method not in {"full", "lora", "dora"}:
            raise ValueError("method must be full, lora or dora")
        for name in ("epochs", "max_length", "batch_size", "gradient_accumulation", "lora_r", "lora_alpha"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be positive")
        if self.learning_rate <= 0 or self.patience < 0:
            raise ValueError("learning_rate must be positive and patience non-negative")
        if self.head_learning_rate is not None and (
            not math.isfinite(self.head_learning_rate) or self.head_learning_rate <= 0
        ):
            raise ValueError("head_learning_rate must be finite and positive when provided")
        if not isinstance(self.prompt_batches, bool):
            raise ValueError("prompt_batches must be a boolean")


def _json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def _seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _device(device=None):
    return torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))


def _precision(device):
    if device.type != "cuda":
        return None
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def _autocast(device, dtype):
    return torch.autocast(device_type=device.type, dtype=dtype, enabled=dtype is not None)


def _release_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


class _TextDataset(Dataset):
    def __init__(self, tokenizer, texts, max_length, labels=None):
        texts = list(texts)
        if any(not isinstance(text, str) or not text.strip() for text in texts):
            raise ValueError("Every text must be a non-empty string")
        # Tokenize only once. Slow SentencePiece avoids fast-tokenizer conversion
        # problems in DeBERTa-v3 and does not require a generated tokenizer.json.
        encoded = tokenizer(texts, truncation=False, padding=False)
        self.truncated = sum(len(ids) > max_length for ids in encoded["input_ids"])
        if self.truncated:
            encoded = tokenizer(texts, truncation=True, max_length=max_length, padding=False)
        self.encoded = encoded
        self.labels = None if labels is None else list(labels)

    def __len__(self):
        return len(self.encoded["input_ids"])

    def __getitem__(self, index):
        result = {key: value[index] for key, value in self.encoded.items()}
        if self.labels is not None:
            result["labels"] = self.labels[index]
        return result


class _Collator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, records):
        labels = None
        if "labels" in records[0]:
            labels = [record["labels"] for record in records]
            records = [{key: value for key, value in record.items() if key != "labels"} for record in records]
        batch = self.tokenizer.pad(records, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        if labels is not None:
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


class _PromptBatchSampler(Sampler[list[int]]):
    """Cover each row once in complete prompt batches, shuffled by seed/epoch.

    Only row indices leave this sampler. Prompt IDs never enter tokenized model
    inputs. Incomplete prompt groups are kept intact rather than padded/dropped.
    """

    def __init__(self, prompt_ids, seed=42):
        groups = {}
        for index, prompt_id in enumerate(prompt_ids):
            groups.setdefault(prompt_id, []).append(index)
        if not groups:
            raise ValueError("Prompt batches need at least one training prompt")
        self._batches = tuple(tuple(indices) for indices in groups.values())
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch):
        if not isinstance(epoch, int) or epoch < 0:
            raise ValueError("Sampler epoch must be a non-negative integer")
        self.epoch = epoch

    def __iter__(self):
        generator = torch.Generator().manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self._batches), generator=generator).tolist()
        for index in order:
            yield list(self._batches[index])

    def __len__(self):
        return len(self._batches)


def _loader(dataset, tokenizer, batch_size, shuffle=False, seed=42, batch_sampler=None):
    generator = torch.Generator().manual_seed(seed)
    if batch_sampler is not None:
        return DataLoader(
            dataset, batch_sampler=batch_sampler, collate_fn=_Collator(tokenizer),
            num_workers=0, pin_memory=torch.cuda.is_available(), generator=generator,
        )
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=_Collator(tokenizer),
        num_workers=0, pin_memory=torch.cuda.is_available(), generator=generator,
    )


def _validate_frame(frame, classes, name):
    if frame is None or len(frame) == 0:
        raise ValueError(f"{name} cannot be empty")
    if not {"text", "model"}.issubset(frame.columns):
        raise ValueError(f"{name} needs text and model columns")
    unknown = set(frame["model"]) - set(classes)
    if unknown:
        raise ValueError(f"Unknown labels in {name}: {unknown}")


def _base_model(source, classes):
    return AutoModelForSequenceClassification.from_pretrained(
        str(source), local_files_only=True, num_labels=len(classes),
        id2label=dict(enumerate(classes)), label2id={label: i for i, label in enumerate(classes)},
        ignore_mismatched_sizes=True,
    )


def _adapt_model(model, config):
    if config.method == "full":
        if config.freeze_embeddings:
            for param in model.get_input_embeddings().parameters():
                param.requires_grad = False
        return model
    from peft import LoraConfig, TaskType, get_peft_model

    # Exact encoder targets exclude pooler/classifier, which are trained normally.
    target_regex = (
        r".*encoder\.layer\.\d+\."
        r"(?:attention\.self\.(?:query_proj|key_proj|value_proj|query|key|value)"
        r"|attention\.output\.dense|intermediate\.dense|output\.dense)$"
    )
    if not any(re.fullmatch(target_regex, name) and isinstance(module, nn.Linear)
               for name, module in model.named_modules()):
        raise ValueError("No supported encoder projections found for LoRA; use full or adapt target_regex")
    modules_to_save = [name for name in ("classifier", "pooler") if hasattr(model, name)]
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=config.lora_r, lora_alpha=config.lora_alpha,
        lora_dropout=0.05, bias="none", target_modules=target_regex,
        modules_to_save=modules_to_save, use_dora=config.method == "dora",
    ))
    return model


def _optimizer_groups(parameters, head_learning_rate=None):
    """Partition trainable parameters, optionally accelerating the new head.

    Matching path components also recognizes PEFT's modules_to_save wrappers.
    Without a head LR, preserve the original two groups and their exact order.
    """
    parameters = list(parameters)

    def decay(name, parameter):
        return parameter.ndim >= 2 and "bias" not in name

    if head_learning_rate is None:
        return [
            {"params": [p for name, p in parameters if decay(name, p)], "weight_decay": 0.01},
            {"params": [p for name, p in parameters if not decay(name, p)], "weight_decay": 0.0},
        ]
    if not math.isfinite(head_learning_rate) or head_learning_rate <= 0:
        raise ValueError("head_learning_rate must be finite and positive when provided")
    groups = []
    for head in (False, True):
        selected = [(name, p) for name, p in parameters
                    if bool({"classifier", "pooler"}.intersection(name.split("."))) == head]
        for use_decay in (True, False):
            group = {"params": [p for name, p in selected if decay(name, p) == use_decay],
                     "weight_decay": 0.01 if use_decay else 0.0}
            if head:
                group["lr"] = head_learning_rate
            if group["params"]:
                groups.append(group)
    return groups


def _predict_loaded(model, loader, device, dtype, num_classes):
    model.eval()
    batches = []
    with torch.inference_mode():
        for batch in loader:
            inputs = {key: value.to(device, non_blocking=True) for key, value in batch.items() if key != "labels"}
            with _autocast(device, dtype):
                logits = model(**inputs).logits
            batches.append(logits.float().cpu().numpy())
    result = np.concatenate(batches) if batches else np.empty((0, num_classes), dtype=np.float32)
    if not np.isfinite(result).all():
        raise FloatingPointError("Non-finite prediction logits")
    return result


def _save_checkpoint(model, tokenizer, checkpoint_dir, config, classes, epoch, score):
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(checkpoint_dir, safe_serialization=True)
    tokenizer.save_pretrained(checkpoint_dir)
    source = Path(config.model_name_or_path).expanduser()
    _json(checkpoint_dir / "attribution_metadata.json", {
        "format_version": 1, "method": config.method, "classes": list(classes),
        "base_model_name_or_path": str(source.resolve()) if source.exists() else config.model_name_or_path,
        "max_length": config.max_length, "train_config": asdict(config),
        "saved_epoch": epoch, "validation_balanced_accuracy": score,
    })


def train_model(train_df, validation_df, config, output_dir, classes):
    """Fit on train_df; select checkpoints only with the supplied development set.

    With validation_df=None, fit exactly config.epochs and save the last epoch.
    With config.prompt_batches=True, require training prompt_id and use one
    complete prompt per batch; config.batch_size then controls validation only.
    Prompt IDs affect row sampling only, never model inputs or inference.
    Returns JSON-compatible metrics/paths. No GPU model is retained by this API.
    """
    _release_gpu()
    try:
        return _train_model_impl(train_df, validation_df, config, output_dir, classes)
    finally:
        # Run after the implementation frame (including optimizer, gradients and
        # final batch tensors) has been discarded, so no GPU object is retained.
        _release_gpu()


def _train_model_impl(train_df, validation_df, config, output_dir, classes):
    if isinstance(config, dict):
        config = TrainConfig(**config)
    classes = list(classes)
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("classes must contain at least two unique class names")
    _validate_frame(train_df, classes, "train_df")
    if set(train_df["model"]) != set(classes):
        raise ValueError("Every class needs at least one training example")
    prompt_batch_sampler = None
    if config.prompt_batches:
        if "prompt_id" not in train_df:
            raise ValueError("prompt_batches=True requires train_df.prompt_id")
        prompt_ids = train_df["prompt_id"]
        if prompt_ids.isna().any() or prompt_ids.astype(str).str.strip().eq("").any():
            raise ValueError("prompt_batches=True requires non-empty training prompt_id values")
        prompt_batch_sampler = _PromptBatchSampler(prompt_ids.tolist(), seed=config.seed)
    if validation_df is not None:
        _validate_frame(validation_df, classes, "validation_df")
        if set(validation_df["model"]) != set(classes):
            raise ValueError("Validation must cover every class for balanced accuracy")
        for column in ("id", "prompt_id"):
            if column in train_df and column in validation_df:
                if set(train_df[column]) & set(validation_df[column]):
                    raise ValueError(f"Train/validation overlap in {column}")
    output_dir = Path(output_dir)
    checkpoint_dir = output_dir / "checkpoint"
    if (checkpoint_dir / "attribution_metadata.json").exists():
        raise FileExistsError(f"Use a new output directory: {checkpoint_dir}")
    output_dir.mkdir(parents=True, exist_ok=True)
    _json(output_dir / "train_config.json", asdict(config))
    _seed_everything(config.seed)
    device = _device()
    dtype = _precision(device)
    tokenizer = AutoTokenizer.from_pretrained(config.model_name_or_path, local_files_only=True, use_fast=False)
    label2id = {label: index for index, label in enumerate(classes)}
    train_labels = train_df["model"].map(label2id).to_numpy(dtype=np.int64)
    train_data = _TextDataset(tokenizer, train_df["text"], config.max_length, train_labels)
    train_loader = _loader(
        train_data, tokenizer, config.batch_size, shuffle=True, seed=config.seed,
        batch_sampler=prompt_batch_sampler,
    )
    validation_data = validation_loader = validation_labels = None
    if validation_df is not None:
        validation_labels = validation_df["model"].map(label2id).to_numpy(dtype=np.int64)
        validation_data = _TextDataset(tokenizer, validation_df["text"], config.max_length)
        validation_loader = _loader(validation_data, tokenizer, config.batch_size * 2)

    model = optimizer = scheduler = None
    started = time.monotonic()
    history, best_epoch, best_score, stale = [], 0, None, 0
    try:
        model = _adapt_model(_base_model(config.model_name_or_path, classes), config)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        if hasattr(model.config, "use_cache"):
            model.config.use_cache = False
        model.to(device)
        parameters = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
        trainable_parameters = sum(p.numel() for _, p in parameters)
        total_parameters = sum(p.numel() for p in model.parameters())
        optimizer = torch.optim.AdamW(
            _optimizer_groups(parameters, config.head_learning_rate),
            lr=config.learning_rate, foreach=False,
        )
        updates_per_epoch = math.ceil(len(train_loader) / config.gradient_accumulation)
        total_updates = updates_per_epoch * config.epochs
        warmup_updates = max(1, round(total_updates * 0.1))

        def lr_factor(step):
            if step < warmup_updates:
                return (step + 1) / warmup_updates
            progress = (step - warmup_updates) / max(1, total_updates - warmup_updates)
            return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
        scaler = torch.amp.GradScaler("cuda", enabled=device.type == "cuda" and dtype == torch.float16)
        counts = np.bincount(train_labels, minlength=len(classes))
        weights = torch.tensor(len(train_labels) / (len(classes) * counts), dtype=torch.float32, device=device)
        print(f"{config.method}: {trainable_parameters:,}/{total_parameters:,} trainable parameters; "
              f"device={device}, precision={dtype}, train={len(train_data)}, "
              f"truncated={train_data.truncated}", flush=True)
        if prompt_batch_sampler is not None:
            sizes = [len(batch) for batch in prompt_batch_sampler._batches]
            print(f"Prompt batches: {len(sizes)} per epoch, {min(sizes)}-{max(sizes)} rows each; "
                  f"batch_size={config.batch_size} applies only to validation", flush=True)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

        for epoch in range(1, config.epochs + 1):
            epoch_started = time.monotonic()
            if prompt_batch_sampler is not None:
                prompt_batch_sampler.set_epoch(epoch - 1)
            model.train()
            optimizer.zero_grad(set_to_none=True)
            total_loss, examples = 0.0, 0
            for batch_index, batch in enumerate(train_loader):
                batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
                labels = batch.pop("labels")
                # Correct scale for a final accumulation group shorter than the nominal group.
                group_start = (batch_index // config.gradient_accumulation) * config.gradient_accumulation
                group_size = min(config.gradient_accumulation, len(train_loader) - group_start)
                with _autocast(device, dtype):
                    logits = model(**batch).logits
                    loss = nn.functional.cross_entropy(logits.float(), labels, weight=weights)
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"Non-finite training loss at epoch {epoch}, batch {batch_index}")
                total_loss += loss.detach().item() * len(labels)
                examples += len(labels)
                scaler.scale(loss / group_size).backward()
                if (batch_index + 1) % config.gradient_accumulation == 0 or batch_index + 1 == len(train_loader):
                    scaler.unscale_(optimizer)
                    nn.utils.clip_grad_norm_([p for _, p in parameters], 1.0,
                                             error_if_nonfinite=not scaler.is_enabled())
                    previous_scale = scaler.get_scale()
                    scaler.step(optimizer)
                    scaler.update()
                    if scaler.get_scale() >= previous_scale:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)
                if (batch_index + 1) % 100 == 0:
                    print(f"epoch {epoch}/{config.epochs}, batch {batch_index + 1}/{len(train_loader)}, "
                          f"loss={total_loss / examples:.4f}", flush=True)

            record = {"epoch": epoch, "train_loss": total_loss / examples,
                      "learning_rate": scheduler.get_last_lr()[0],
                      "seconds": time.monotonic() - epoch_started}
            if validation_loader is not None:
                validation_logits = _predict_loaded(model, validation_loader, device, dtype, len(classes))
                prediction = validation_logits.argmax(axis=1)
                score = float(recall_score(validation_labels, prediction, labels=np.arange(len(classes)), average="macro", zero_division=0))
                record.update({"balanced_accuracy": score, "accuracy": float(accuracy_score(validation_labels, prediction)),
                               "macro_f1": float(f1_score(validation_labels, prediction, average="macro", zero_division=0))})
                improved = best_score is None or score > best_score + 1e-12
                if improved:
                    best_score, best_epoch, stale = score, epoch, 0
                    _save_checkpoint(model, tokenizer, checkpoint_dir, config, classes, epoch, score)
                    np.save(output_dir / "validation_logits.npy", validation_logits)
                else:
                    stale += 1
            else:
                best_epoch = epoch
                if epoch == config.epochs:
                    _save_checkpoint(model, tokenizer, checkpoint_dir, config, classes, epoch, None)
            history.append(record)
            _json(output_dir / "history.json", history)
            print(json.dumps(record), flush=True)
            if validation_loader is not None and config.patience > 0 and stale >= config.patience:
                print(f"Early stopping; best epoch={best_epoch}, balanced_accuracy={best_score:.4f}", flush=True)
                break

        summary = {
            "checkpoint_dir": str(checkpoint_dir.resolve()), "history": history,
            "best_epoch": best_epoch, "best_score": best_score, "epochs_completed": len(history),
            "train_rows": len(train_data), "validation_rows": 0 if validation_data is None else len(validation_data),
            "train_truncated": train_data.truncated,
            "validation_truncated": 0 if validation_data is None else validation_data.truncated,
            "trainable_parameters": trainable_parameters, "total_parameters": total_parameters,
            "device": str(device), "precision": str(dtype), "seconds": time.monotonic() - started,
            "peak_cuda_memory_gib": torch.cuda.max_memory_allocated(device) / 1024 ** 3 if device.type == "cuda" else None,
            "classes": classes, "config": asdict(config),
        }
        _json(output_dir / "train_summary.json", summary)
        return summary
    finally:
        # Other local references (parameters/optimizer) are released when this
        # function returns; empty_cache is also called by inference entry points.
        del model, optimizer, scheduler
        _release_gpu()


def _load_checkpoint(checkpoint_dir):
    checkpoint_dir = Path(checkpoint_dir)
    metadata = json.loads((checkpoint_dir / "attribution_metadata.json").read_text(encoding="utf-8"))
    classes = metadata["classes"]
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True, use_fast=False)
    if metadata["method"] == "full":
        model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir, local_files_only=True)
    else:
        from peft import PeftModel
        model = _base_model(metadata["base_model_name_or_path"], classes)
        model = PeftModel.from_pretrained(model, checkpoint_dir, local_files_only=True, is_trainable=False)
    if [model.config.id2label[i] for i in range(len(classes))] != classes:
        raise ValueError("Checkpoint label mapping does not match metadata")
    return model, tokenizer, metadata


def predict_checkpoint(checkpoint_dir, texts: str | Sequence[str], batch_size=16, device=None):
    """Return (logits [N, K], class_names); a string represents one document."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if isinstance(texts, str):
        texts = [texts]
    else:
        try:
            texts = list(texts)
        except TypeError as error:
            raise TypeError("texts must be a string or an iterable of strings") from error
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every text must be a non-empty string")
    _release_gpu()
    model = None
    try:
        model, tokenizer, metadata = _load_checkpoint(checkpoint_dir)
        device = _device(device)
        dtype = _precision(device)
        if not texts:
            return np.empty((0, len(metadata["classes"])), dtype=np.float32), metadata["classes"]
        dataset = _TextDataset(tokenizer, texts, metadata["max_length"])
        loader = _loader(dataset, tokenizer, batch_size)
        model.to(device)
        logits = _predict_loaded(model, loader, device, dtype, len(metadata["classes"]))
        return logits, metadata["classes"]
    finally:
        del model
        _release_gpu()


def export_merged_checkpoint(checkpoint_dir, output_dir):
    """Export weights/tokenizer that load offline without PEFT or the base path."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Export directory must be empty: {output_dir}")
    model = None
    try:
        model, tokenizer, metadata = _load_checkpoint(checkpoint_dir)
        if metadata["method"] != "full":
            model = model.merge_and_unload(safe_merge=True)
        output_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(output_dir, safe_serialization=True)
        tokenizer.save_pretrained(output_dir)
        metadata.update({"method": "full", "exported_from_method": metadata["method"],
                         "base_model_name_or_path": str(output_dir.resolve())})
        _json(output_dir / "attribution_metadata.json", metadata)
        return str(output_dir.resolve())
    finally:
        del model
        _release_gpu()
