"""Standalone full fine-tuning worker; run with ``python train_expert.py --job job.json``.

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

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer


DEFAULTS = {
    "validation_csv": None, "predict_csv": None, "max_length": 384,
    "batch_size": 4, "gradient_accumulation": 8, "epochs": 12,
    "schedule_epochs": 12, "patience": 3, "seed": 42,
    "label_smoothing": 0.03, "weight_decay": 0.01,
    "deadline_unix": None,
}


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


def make_loader(frame, tokenizer, job, labels=None, shuffle=False):
    dataset = TextDataset(frame, tokenizer, job["max_length"], labels)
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
    model.save_pretrained(directory, safe_serialization=True)
    tokenizer.save_pretrained(directory)
    write_json(directory / "attribution_metadata.json", {
        "method": "full", "classes": job["classes"], "max_length": job["max_length"],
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
    tokenizer = AutoTokenizer.from_pretrained(job["model_id"], revision=job["revision"],
                                              use_fast=True, trust_remote_code=False)
    if not tokenizer.is_fast:
        raise ValueError("A fast tokenizer is required")
    config = AutoConfig.from_pretrained(job["model_id"], revision=job["revision"], trust_remote_code=False)
    resolved = getattr(config, "_commit_hash", None)
    if resolved is not None and resolved != job["revision"]:
        raise ValueError("Resolved model revision does not match pinned revision")
    config.num_labels = len(job["classes"])
    config.id2label = dict(enumerate(job["classes"]))
    config.label2id = label2id
    if config.model_type == "modernbert":
        config.reference_compile = False
        if hasattr(config, "classifier_pooling"):
            config.classifier_pooling = "mean"
    if hasattr(config, "use_cache"):
        config.use_cache = False
    manifest = {"model_id": job["model_id"], "requested_revision": job["revision"],
                "resolved_revision": resolved or job["revision"], "trust_remote_code": False,
                "attention_implementation": "sdpa", "model_type": config.model_type,
                "classifier_pooling": getattr(config, "classifier_pooling", None)}
    write_json(output / "manifest_revision.json", manifest)
    model = AutoModelForSequenceClassification.from_pretrained(
        job["model_id"], revision=job["revision"], config=config,
        trust_remote_code=False, attn_implementation="sdpa", ignore_mismatched_sizes=True,
    )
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
                    "skipped_updates": 0, "best_epoch": 0, "best_score": None})
    torch.cuda.reset_peak_memory_stats(0)
    best_score, stale = None, 0
    for epoch in range(1, job["epochs"] + 1):
        check_deadline(job)
        epoch_started = time.monotonic()
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss_sum, examples, max_grad_norm = 0.0, 0, 0.0
        epoch_start_lrs = scheduler.get_last_lr()
        for step, batch in enumerate(train_loader):
            check_deadline(job)
            labels = batch.pop("labels").to("cuda:0", non_blocking=True)
            inputs = {key: value.to("cuda:0", non_blocking=True) for key, value in batch.items()}
            group_start = (step // job["gradient_accumulation"]) * job["gradient_accumulation"]
            group_end = min(group_start + job["gradient_accumulation"], len(train_loader))
            group_examples = min(group_end * job["batch_size"], len(train)) - group_start * job["batch_size"]
            with torch.autocast("cuda", dtype=dtype):
                logits = model(**inputs).logits
                loss = torch.nn.functional.cross_entropy(logits.float(), labels,
                                                         label_smoothing=job["label_smoothing"])
            if not torch.isfinite(loss) or not torch.isfinite(logits).all():
                raise FloatingPointError(f"Non-finite training loss/logits at epoch {epoch}, step {step}")
            loss_sum += float(loss.detach()) * len(labels)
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
            del model, optimizer, scheduler, parameters, groups, logits, loss
            gc.collect()
            torch.cuda.empty_cache()
            model = AutoModelForSequenceClassification.from_pretrained(
                checkpoint, local_files_only=True, trust_remote_code=False,
                attn_implementation="sdpa",
            ).to("cuda:0")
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
