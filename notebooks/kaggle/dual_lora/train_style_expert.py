"""Mean-pooled StyleDistance fine-tuning: ``python train_style_expert.py --job job.json``.

Only training labels update parameters; validation selects a checkpoint, and
predict_csv is used exclusively for inference. CUDA_VISIBLE_DEVICES is set by
the caller before launching this process.
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
from pathlib import Path
import random
import re
import sys
import time
import traceback
from types import SimpleNamespace

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset, Sampler
from transformers import AutoConfig, AutoModel, AutoTokenizer
from safetensors.torch import load_file, save_file


DEFAULTS = {
    "validation_csv": None, "predict_csv": None, "max_length": 384,
    "batch_size": 8, "gradient_accumulation": 4, "epochs": 6,
    "schedule_epochs": 6, "patience": 2, "seed": 42,
    "label_smoothing": 0.03, "weight_decay": 0.05,
    "deadline_unix": None, "prompt_batches": False,
    "column_loss_weight": 0.0, "dropout": 0.2,
}

STYLE_REVISION = "b7df5f0b0480773c097ba3121d83ca32b71015ca"


def write_json(path, value):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    temporary.replace(path)


def check_deadline(job):
    if job["deadline_unix"] is not None and time.time() >= float(job["deadline_unix"]):
        raise TimeoutError("Training deadline reached; this job is incomplete.")


def validate_job(raw):
    job = {**DEFAULTS, **raw}
    for name in ("model_id", "revision", "train_csv", "output_dir", "classes",
                 "learning_rate", "head_learning_rate", "embedding_learning_rate"):
        if name not in job:
            raise ValueError(f"Missing job field: {name}")
    if not isinstance(job["revision"], str) or not re.fullmatch(r"[0-9a-f]{40}", job["revision"]):
        raise ValueError("revision must be a pinned 40-character Hugging Face commit SHA")
    if job["revision"] != STYLE_REVISION:
        raise ValueError("Only the reviewed StyleDistance revision is supported")
    if not isinstance(job["prompt_batches"], bool):
        raise ValueError("prompt_batches must be a boolean")
    if not math.isfinite(job["column_loss_weight"]) or job["column_loss_weight"] < 0:
        raise ValueError("column_loss_weight must be finite and nonnegative")
    if job["column_loss_weight"] and not job["prompt_batches"]:
        raise ValueError("Column loss requires complete prompt batches")
    if not math.isfinite(job["dropout"]) or not 0 <= job["dropout"] < 1:
        raise ValueError("dropout must be in [0, 1)")
    classes = job["classes"]
    if not isinstance(classes, list) or len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("classes must be an ordered list of distinct class names")
    if any(not isinstance(label, str) or not label for label in classes):
        raise ValueError("Every class must be a nonempty string")
    for name in ("max_length", "batch_size", "gradient_accumulation", "epochs", "schedule_epochs"):
        if not isinstance(job[name], int) or isinstance(job[name], bool) or job[name] < 1:
            raise ValueError(f"{name} must be a positive integer")
    if job["schedule_epochs"] < job["epochs"]:
        raise ValueError("schedule_epochs cannot be less than epochs")
    for name in ("learning_rate", "head_learning_rate", "embedding_learning_rate"):
        if not math.isfinite(job[name]) or job[name] <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if not 0 <= job["label_smoothing"] < 1 or job["weight_decay"] < 0 or job["patience"] < 0:
        raise ValueError("Invalid label_smoothing, weight_decay, or patience")
    return job


def read_frame(path, classes, labelled):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"id", "text", "model"} if labelled else {"id", "text"}
    if not required.issubset(frame.columns) or frame.empty:
        raise ValueError(f"{path} must contain nonempty rows with {sorted(required)}")
    if not frame.id.is_unique or frame.id.str.strip().eq("").any():
        raise ValueError(f"{path} contains missing or duplicate IDs")
    if frame.text.str.strip().eq("").any():
        raise ValueError(f"{path} contains empty text")
    if labelled and set(frame.model) != set(classes):
        raise ValueError(f"{path} must cover exactly the configured classes")
    # Inference intentionally discards all other columns, including labels.
    return frame if labelled else frame[["id", "text"]].copy()


class MeanStyleClassifier(torch.nn.Module):
    """Style encoder with masked mean pooling; no grouped inference rule."""

    def __init__(self, encoder, num_labels, dropout=0.2):
        super().__init__()
        self.encoder = encoder
        self.config = encoder.config
        self.config.num_labels = num_labels
        if self.config.hidden_size != 768:
            raise ValueError("The reviewed StyleDistance encoder must have hidden_size=768")
        self.dropout = torch.nn.Dropout(dropout)
        self.classifier = torch.nn.Linear(self.config.hidden_size, num_labels)
        self.supports_gradient_checkpointing = getattr(encoder, "supports_gradient_checkpointing", False)

    def get_input_embeddings(self):
        return self.encoder.get_input_embeddings()

    def gradient_checkpointing_enable(self, **kwargs):
        return self.encoder.gradient_checkpointing_enable(**kwargs)

    def forward(self, input_ids, attention_mask=None, **kwargs):
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        hidden = self.encoder(input_ids=input_ids, attention_mask=attention_mask,
                              return_dict=True, **kwargs).last_hidden_state.float()
        mask = attention_mask.unsqueeze(-1).float()
        pooled = (hidden * mask).sum(dim=1) / mask.sum(dim=1).clamp_min(1.0)
        return SimpleNamespace(logits=self.classifier(self.dropout(pooled)))


def load_style_checkpoint(path):
    """Load a trusted checkpoint offline in FP32; caller chooses device/AMP."""
    path = Path(path)
    metadata = json.loads((path / "attribution_metadata.json").read_text())
    if metadata.get("method") != "style_full" or metadata.get("revision") != STYLE_REVISION:
        raise ValueError("Unsupported style checkpoint or revision")
    classes = metadata["classes"]
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True,
                                              use_fast=True, trust_remote_code=False)
    encoder = AutoModel.from_pretrained(path / "encoder", local_files_only=True,
                                       trust_remote_code=False, attn_implementation="sdpa",
                                       dtype=torch.float32)
    model = MeanStyleClassifier(encoder, len(classes), metadata["dropout"])
    model.classifier.load_state_dict(load_file(str(path / "head.safetensors")), strict=True)
    if [model.config.id2label[index] for index in range(len(classes))] != classes:
        raise ValueError("Saved encoder label order does not match metadata")
    model.eval()
    return model, tokenizer, metadata


class TextDataset(Dataset):
    def __init__(self, frame, tokenizer, max_length, label2id=None):
        self.encoded = tokenizer(frame.text.tolist(), truncation=True, max_length=max_length,
                                 padding=False, return_attention_mask=True)
        self.labels = None if label2id is None else frame.model.map(label2id).tolist()

    def __len__(self):
        return len(self.encoded["input_ids"])

    def __getitem__(self, index):
        item = {key: values[index] for key, values in self.encoded.items()}
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


class Collator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, records):
        labels = [row["labels"] for row in records] if "labels" in records[0] else None
        records = [{key: value for key, value in row.items() if key != "labels"} for row in records]
        batch = self.tokenizer.pad(records, padding=True, pad_to_multiple_of=8, return_tensors="pt")
        if labels is not None:
            batch["labels"] = torch.tensor(labels, dtype=torch.long)
        return batch


class PromptBatchSampler(Sampler):
    """Yield every row of each observed prompt once; shuffle complete groups."""

    def __init__(self, frame, classes, seed):
        if "prompt_id" not in frame or frame.prompt_id.str.strip().eq("").any():
            raise ValueError("Prompt batching requires nonempty prompt_id values")
        self.groups = []
        for _, group in frame.reset_index(drop=True).groupby("prompt_id", sort=False):
            if group.model.duplicated().any():
                raise ValueError("Column loss requires unique model labels within every prompt")
            if len(group) not in {len(classes), len(classes) - 1}:
                raise ValueError("Expected each complete observed prompt to have 18 or 17 labels")
            self.groups.append(group.index.tolist())
        if not self.groups:
            raise ValueError("No prompt groups")
        self.seed, self.epoch = seed, 0

    def set_epoch(self, epoch):
        self.epoch = epoch

    def ordered_groups(self):
        order = list(range(len(self.groups)))
        random.Random(self.seed + self.epoch).shuffle(order)
        return [self.groups[index] for index in order]

    def __iter__(self):
        return iter(self.ordered_groups())

    def __len__(self):
        return len(self.groups)


def make_loader(frame, tokenizer, job, labels=None, shuffle=False):
    dataset = TextDataset(frame, tokenizer, job["max_length"], labels)
    if shuffle and job["prompt_batches"]:
        sampler = PromptBatchSampler(frame, job["classes"], job["seed"])
        return DataLoader(dataset, batch_sampler=sampler, collate_fn=Collator(tokenizer),
                          num_workers=0, pin_memory=True)
    return DataLoader(dataset, batch_size=job["batch_size"], shuffle=shuffle,
                      generator=torch.Generator().manual_seed(job["seed"]),
                      collate_fn=Collator(tokenizer), num_workers=0, pin_memory=True)


def optimizer_groups(model, job):
    embeddings = {id(p) for p in model.get_input_embeddings().parameters()}
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if id(parameter) in embeddings:
            kind, lr = "embedding", job["embedding_learning_rate"]
        elif {"classifier", "pooler", "head", "score"}.intersection(name.split(".")):
            kind, lr = "head", job["head_learning_rate"]
        else:
            kind, lr = "encoder", job["learning_rate"]
        decay = job["weight_decay"] if parameter.ndim >= 2 and "bias" not in name else 0.0
        key = (kind, decay)
        groups.setdefault(key, {"params": [], "lr": lr, "weight_decay": decay, "group_name": kind})
        groups[key]["params"].append(parameter)
    return list(groups.values())


def predict(model, loader, dtype, job):
    model.eval()
    arrays = []
    with torch.inference_mode():
        for batch in loader:
            check_deadline(job)
            inputs = {key: value.to("cuda:0", non_blocking=True)
                      for key, value in batch.items() if key != "labels"}
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**inputs).logits
            if not torch.isfinite(logits).all():
                raise FloatingPointError("Non-finite inference logits")
            arrays.append(logits.float().cpu().numpy())
    result = np.concatenate(arrays, axis=0)
    if result.shape != (len(loader.dataset), len(job["classes"])):
        raise ValueError(f"Unexpected prediction shape: {result.shape}")
    return result


def save_checkpoint(model, tokenizer, directory, job, epoch, score):
    directory.mkdir(parents=True, exist_ok=True)
    model.encoder.save_pretrained(directory / "encoder", safe_serialization=True)
    save_file({name: tensor.detach().cpu().contiguous() for name, tensor in model.classifier.state_dict().items()},
              str(directory / "head.safetensors"))
    tokenizer.save_pretrained(directory)
    write_json(directory / "attribution_metadata.json", {
        "method": "style_full", "classes": job["classes"], "max_length": job["max_length"],
        "dropout": job["dropout"], "pooling": "attention_mask_mean_float32",
        "model_id": job["model_id"], "revision": job["revision"],
        "saved_epoch": epoch, "validation_balanced_accuracy": score,
        "train_config": job,
    })


def run(job, summary, history):
    if not torch.cuda.is_available():
        raise RuntimeError("This worker requires a Kaggle CUDA GPU; local CPU training is disabled")
    check_deadline(job)
    output = Path(job["output_dir"])
    checkpoint = output / "checkpoint"
    if checkpoint.exists():
        raise FileExistsError(f"Use a fresh job output directory: {checkpoint}")
    random.seed(job["seed"])
    np.random.seed(job["seed"])
    torch.manual_seed(job["seed"])
    torch.cuda.manual_seed_all(job["seed"])
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    capability = torch.cuda.get_device_capability(0)
    dtype = torch.bfloat16 if capability[0] >= 8 and torch.cuda.is_bf16_supported() else torch.float16
    train = read_frame(job["train_csv"], job["classes"], labelled=True)
    valid = (None if job["validation_csv"] is None else
             read_frame(job["validation_csv"], job["classes"], labelled=True))
    future = (None if job["predict_csv"] is None else
              read_frame(job["predict_csv"], job["classes"], labelled=False))
    if valid is not None:
        for column in ("id", "prompt_id"):
            if column in train and column in valid and set(train[column]) & set(valid[column]):
                raise ValueError(f"Training and validation overlap in {column}")
    if future is not None and set(train.id) & set(future.id):
        raise ValueError("Training and inference IDs overlap")
    row_tables = []
    for name, frame in (("train", train), ("validation", valid), ("predict", future)):
        if frame is not None:
            columns = [column for column in ("id", "prompt_id", "model") if column in frame]
            row_tables.append(frame[columns].assign(partition=name))
    pd.concat(row_tables, ignore_index=True).to_csv(output / "rows.csv", index=False)
    label2id = {label: index for index, label in enumerate(job["classes"])}
    source = job["model_id"]
    local_source = Path(source).is_dir()
    if not local_source and source != "StyleDistance/styledistance":
        raise ValueError("Expected the reviewed StyleDistance repository or its local directory")
    source_options = ({"local_files_only": True} if local_source else {"revision": job["revision"]})
    if local_source:
        source_metadata_path = Path(source) / "style_embedding_metadata.json"
        if source_metadata_path.exists():
            source_metadata = json.loads(source_metadata_path.read_text())
            if (source_metadata.get("revision") != STYLE_REVISION
                    or source_metadata.get("model_id") != "StyleDistance/styledistance"):
                raise ValueError("Local style encoder provenance does not match the pinned source")
    tokenizer = AutoTokenizer.from_pretrained(source, **source_options,
                                              use_fast=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required")
    config = AutoConfig.from_pretrained(source, **source_options, trust_remote_code=False)
    resolved = getattr(config, "_commit_hash", None)
    if resolved is not None and resolved != job["revision"]:
        raise ValueError("Resolved model revision does not match pinned revision")
    config.num_labels = len(job["classes"])
    config.id2label = dict(enumerate(job["classes"]))
    config.label2id = label2id
    if hasattr(config, "use_cache"):
        config.use_cache = False
    manifest = {"model_id": job["model_id"], "requested_revision": job["revision"],
                "resolved_revision": resolved or job["revision"], "trust_remote_code": False,
                "attention_implementation": "sdpa", "model_type": config.model_type,
                "pooling": "attention_mask_mean_float32", "local_source": local_source,
                "parameter_dtype": "torch.float32"}
    write_json(output / "manifest_revision.json", manifest)
    encoder = AutoModel.from_pretrained(source, **source_options, config=config,
                                       trust_remote_code=False, attn_implementation="sdpa",
                                       dtype=torch.float32)
    model = MeanStyleClassifier(encoder, len(job["classes"]), job["dropout"])
    del encoder
    if getattr(model, "supports_gradient_checkpointing", False):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to("cuda:0")
    train_loader = make_loader(train, tokenizer, job, labels=label2id, shuffle=True)
    valid_loader = None if valid is None else make_loader(valid, tokenizer, job)
    valid_labels = None if valid is None else valid.model.map(label2id).to_numpy()
    groups = optimizer_groups(model, job)
    optimizer = torch.optim.AdamW(groups, foreach=False)
    updates_per_epoch = math.ceil(len(train_loader) / job["gradient_accumulation"])
    schedule_updates = updates_per_epoch * job["schedule_epochs"]
    warmup = max(1, round(schedule_updates * 0.1))

    def lr_factor(step):
        if step < warmup:
            return (step + 1) / warmup
        progress = (step - warmup) / max(1, schedule_updates - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(progress, 1)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_factor)
    scaler = torch.amp.GradScaler("cuda", enabled=dtype == torch.float16)
    parameters = [parameter for parameter in model.parameters() if parameter.requires_grad]
    summary.update({"device": torch.cuda.get_device_name(0), "precision": str(dtype),
                    "train_rows": len(train), "validation_rows": 0 if valid is None else len(valid),
                    "trainable_parameters": sum(parameter.numel() for parameter in parameters),
                    "updates_per_epoch": updates_per_epoch, "schedule_updates": schedule_updates,
                    "schedule_epochs": job["schedule_epochs"], "manifest_revision": manifest,
                    "optimizer_groups": [{key: value for key, value in group.items() if key != "params"}
                                         for group in groups], "successful_updates": 0,
                    "skipped_updates": 0, "best_epoch": 0, "best_score": None,
                    "prompt_batches": job["prompt_batches"],
                    "column_loss_weight": job["column_loss_weight"],
                    "group_constrained_inference": False})
    torch.cuda.reset_peak_memory_stats(0)
    best_score, stale = None, 0
    for epoch in range(1, job["epochs"] + 1):
        check_deadline(job)
        epoch_started = time.monotonic()
        if job["prompt_batches"]:
            train_loader.batch_sampler.set_epoch(epoch - 1)
            batch_sizes = [len(group) for group in train_loader.batch_sampler.ordered_groups()]
        else:
            batch_sizes = [min(job["batch_size"], len(train) - index * job["batch_size"])
                           for index in range(len(train_loader))]
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, row_loss_sum, column_loss_sum, examples, max_grad_norm = 0.0, 0.0, 0.0, 0, 0.0
        epoch_start_lrs = scheduler.get_last_lr()
        for step, batch in enumerate(train_loader):
            check_deadline(job)
            labels = batch.pop("labels").to("cuda:0", non_blocking=True)
            inputs = {key: value.to("cuda:0", non_blocking=True) for key, value in batch.items()}
            group_start = (step // job["gradient_accumulation"]) * job["gradient_accumulation"]
            group_end = min(group_start + job["gradient_accumulation"], len(train_loader))
            group_examples = sum(batch_sizes[group_start:group_end])
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**inputs).logits
                row_loss = torch.nn.functional.cross_entropy(logits.float(), labels,
                                                             label_smoothing=job["label_smoothing"])
                column_loss = logits.new_zeros((), dtype=torch.float32)
                if job["column_loss_weight"]:
                    if labels.unique().numel() != labels.numel():
                        raise ValueError("Column loss requires unique labels in a complete prompt batch")
                    column_logits = logits.float()[:, labels].transpose(0, 1)
                    column_loss = torch.nn.functional.cross_entropy(
                        column_logits, torch.arange(len(labels), device=labels.device))
                loss = row_loss + job["column_loss_weight"] * column_loss
            if not torch.isfinite(loss) or not torch.isfinite(logits).all():
                raise FloatingPointError(f"Non-finite training loss/logits at epoch {epoch}, step {step}")
            loss_sum += float(loss.detach()) * len(labels)
            row_loss_sum += float(row_loss.detach()) * len(labels)
            column_loss_sum += float(column_loss.detach()) * len(labels)
            examples += len(labels)
            scaler.scale(loss * (len(labels) / group_examples)).backward()
            if step + 1 == group_end:
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=not scaler.is_enabled())
                finite_norm = bool(torch.isfinite(norm))
                if finite_norm:
                    max_grad_norm = max(max_grad_norm, float(norm))
                previous_scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= previous_scale:
                    scheduler.step()
                    summary["successful_updates"] += 1
                else:
                    summary["skipped_updates"] += 1
                optimizer.zero_grad(set_to_none=True)
            if (step + 1) % 50 == 0 or step + 1 == len(train_loader):
                print(json.dumps({"event": "training", "epoch": epoch, "step": step + 1,
                                  "steps": len(train_loader), "loss": loss_sum / examples,
                                  "max_grad_norm": max_grad_norm,
                                  "seconds": time.monotonic() - epoch_started,
                                  "learning_rates": scheduler.get_last_lr(),
                                  "skipped_updates": summary["skipped_updates"]}), flush=True)
        record = {"epoch": epoch, "train_loss": loss_sum / examples,
                  "train_row_ce": row_loss_sum / examples,
                  "train_column_ce": column_loss_sum / examples,
                  "learning_rates_start": epoch_start_lrs, "learning_rates_end": scheduler.get_last_lr(),
                  "max_grad_norm": max_grad_norm, "successful_updates": summary["successful_updates"],
                  "skipped_updates": summary["skipped_updates"]}
        if valid_loader is not None:
            logits = predict(model, valid_loader, dtype, job)
            prediction = logits.argmax(axis=1)
            score = float(balanced_accuracy_score(valid_labels, prediction))
            record.update({"accuracy": float(accuracy_score(valid_labels, prediction)),
                           "balanced_accuracy": score,
                           "macro_f1": float(f1_score(valid_labels, prediction, average="macro", zero_division=0))})
            if best_score is None or score > best_score + 1e-12:
                best_score, stale = score, 0
                summary.update({"best_epoch": epoch, "best_score": score})
                save_checkpoint(model, tokenizer, checkpoint, job, epoch, score)
                np.save(output / "validation_logits.npy", logits)
            else:
                stale += 1
        else:
            summary["best_epoch"] = epoch
            if epoch == job["epochs"]:
                save_checkpoint(model, tokenizer, checkpoint, job, epoch, None)
        record["seconds"] = time.monotonic() - epoch_started
        history.append(record)
        summary.update({"epochs_completed": len(history), "peak_cuda_memory_gib":
                        torch.cuda.max_memory_allocated(0) / 1024 ** 3})
        write_json(output / "history.json", history)
        write_json(output / "summary.json", summary)
        print(json.dumps({"event": "epoch_completed", **record}), flush=True)
        if valid is not None and job["patience"] > 0 and stale >= job["patience"]:
            break
    if not summary["successful_updates"]:
        raise RuntimeError("No successful optimizer updates; refusing to report a trained model")
    if future is not None:
        # A selected checkpoint can precede the last epoch; explicitly reload it.
        if valid is not None:
            del model, optimizer, scheduler, parameters, groups, logits, loss, row_loss, column_loss
            if job["column_loss_weight"]:
                del column_logits
            gc.collect()
            torch.cuda.empty_cache()
            model, tokenizer, metadata = load_style_checkpoint(checkpoint)
            model.to("cuda:0")
        prediction_logits = predict(model, make_loader(future, tokenizer, job), dtype, job)
        np.save(output / "predict_logits.npy", prediction_logits)
        future[["id"]].to_csv(output / "predict_rows.csv", index=False)
        summary["prediction_rows"] = len(future)
    summary.update({"status": "completed", "checkpoint_dir": str(checkpoint),
                    "epochs_completed": len(history)})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path)
    arguments = parser.parse_args()
    job = validate_job(json.loads(arguments.job.read_text()))
    output = Path(job["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    summary = {"status": "running", "job": job, "started_unix": time.time(), "epochs_completed": 0}
    history = []
    write_json(output / "job.json", job)
    write_json(output / "history.json", history)
    write_json(output / "summary.json", summary)
    started = time.monotonic()
    try:
        run(job, summary, history)
    except Exception as error:
        summary.update({"status": "failed", "error_type": type(error).__name__, "error": str(error)})
        traceback.print_exc()
        raise
    finally:
        summary.update({"seconds": time.monotonic() - started, "finished_unix": time.time()})
        write_json(output / "history.json", history)
        write_json(output / "summary.json", summary)


if __name__ == "__main__":
    main()
