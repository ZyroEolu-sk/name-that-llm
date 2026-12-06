#!/usr/bin/env python3
"""Qwen2.5-32B + LoRA: clasificación con el último token de las últimas 8 capas."""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import redirect_stderr, redirect_stdout
import csv
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
import importlib.metadata
import json
import logging
import math
from pathlib import Path
import sys
import threading
import time


ROOT = Path(__file__).resolve().parent
PROJECT_DATA = ROOT.parent.parent / "Proyecto/data"
# Huellas del reparto original para la carpeta compartida, que carece de manifiesto.
PROJECT_FILES = {
    "train": (2159, "d1866539b93ad3a092812567ff59a54d92ea55860bf886e5fbc3be01d46607de"),
    "val": (540, "a63e255ba029b484ff2d5c6afcf3fca74c01dc94ca73aa7027dd9019bfe4365d"),
    "test": (3, "4545aa3a3459f4c0724f97ad5bd06c4caa3506bdfea5fab905e8203184fc0c57"),
}
LOGGER = logging.getLogger("remoto5")
TARGET_MODULES = (
    "q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"
)


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def file_hash(path):
    with Path(path).open("rb") as handle:
        return sha256(handle.read()).hexdigest()


def json_default(value):
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"No se puede serializar {type(value).__name__}")


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False, default=json_default) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def read_csv(path, labelled=True):
    required = {"id", "text"}
    if labelled:
        required |= {"prompt_id", "model"}
    with Path(path).open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        if not required.issubset(reader.fieldnames or []):
            raise ValueError(f"{path}: faltan columnas {sorted(required)}")
        rows = list(reader)
    if not rows:
        raise ValueError(f"{path}: el archivo está vacío")
    for index, row in enumerate(rows, start=2):
        if any(row.get(key) is None or not row[key].strip() for key in required):
            raise ValueError(f"{path}, fila {index}: hay datos vacíos o una fila mal formada")
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError(f"{path}: hay IDs repetidos")
    return rows


@dataclass
class DataBundle:
    train: list[dict]
    val: list[dict]
    classes: list[str]
    hashes: dict
    manifest: dict


def load_data(data_dir):
    data_dir = Path(data_dir).resolve()
    shared_layout = (data_dir / "splits").is_dir()
    manifest_path = data_dir / "manifest.json"
    use_project_reference = shared_layout and not manifest_path.is_file()
    if use_project_reference:
        manifest = {
            "schema_version": 1,
            "files": {
                name: {"file": f"{name}.csv", "rows": count, "sha256": digest}
                for name, (count, digest) in PROJECT_FILES.items()
            },
        }
    else:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("schema_version") != 1:
        raise ValueError("Versión desconocida del manifiesto de datos")
    splits, hashes = {}, {}
    for name, info in manifest["files"].items():
        filename = info["file"]
        if Path(filename).name != filename:
            raise ValueError("Las rutas del manifiesto deben ser nombres de archivo")
        directory = data_dir / "splits" if shared_layout and name in ("train", "val") else data_dir
        path = directory / filename
        if use_project_reference and name == "test" and not path.exists():
            continue
        digest = file_hash(path)
        if digest != info["sha256"]:
            raise ValueError(f"SHA256 incorrecto: {path}")
        rows = read_csv(path, labelled=name in ("train", "val"))
        if len(rows) != info["rows"]:
            raise ValueError(f"Recuento de filas incorrecto: {name}")
        splits[name], hashes[name] = rows, digest
    if not {"train", "val"}.issubset(splits):
        raise ValueError("Se necesitan train y val en el manifiesto")
    train, val = splits["train"], splits["val"]
    if use_project_reference:
        # El orden alfabético de estas etiquetas reproduce el de la ejecución original.
        manifest["classes"] = sorted({row["model"] for row in train})
    classes = manifest["classes"]
    if (
        len(classes) != 18 or len(set(classes)) != 18
        or any(not isinstance(label, str) or not label for label in classes)
    ):
        raise ValueError("El manifiesto debe contener 18 etiquetas distintas")
    for name in ("train", "val"):
        info = manifest["files"][name]
        counts = dict(Counter(row["model"] for row in splits[name]))
        prompts = len({row["prompt_id"] for row in splits[name]})
        if set(counts) != set(classes):
            raise ValueError(f"{name}: no contiene exactamente las 18 clases")
        if use_project_reference:
            info.update(class_counts=counts, prompts=prompts)
        elif counts != info["class_counts"] or prompts != info["prompts"]:
            raise ValueError(f"{name}: distribución de clases o prompts distinta del manifiesto")
    if {row["id"] for row in train} & {row["id"] for row in val}:
        raise ValueError("Hay IDs compartidos entre train y validación")
    if {row["prompt_id"] for row in train} & {row["prompt_id"] for row in val}:
        raise ValueError("Hay prompts compartidos entre train y validación")
    return DataBundle(train, val, classes, hashes, manifest)


def data_summary(bundle):
    return {
        "train_rows": len(bundle.train),
        "validation_rows": len(bundle.val),
        "train_prompts": len({row["prompt_id"] for row in bundle.train}),
        "validation_prompts": len({row["prompt_id"] for row in bundle.val}),
        "classes": bundle.classes,
        "sha256": bundle.hashes,
    }


def subset_per_class(rows, count):
    counts, selected = Counter(), []
    for row in rows:
        label = row["model"]
        if counts[label] < count:
            selected.append(row)
            counts[label] += 1
    return selected


class AttributionDataset:
    """Dataset indexable compatible con DataLoader, sin dependencias en check-data."""

    def __init__(self, rows, tokenizer, max_length, label2id=None):
        self.encodings = tokenizer(
            [row["text"] for row in rows],
            truncation=True, max_length=max_length, padding=False,
        )
        self.labels = None if label2id is None else [label2id[row["model"]] for row in rows]
        self.length = len(rows)

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        item = {key: values[index] for key, values in self.encodings.items()}
        if self.labels is not None:
            item["labels"] = self.labels[index]
        return item


def decode_predictions(logits, classes):
    import numpy as np

    logits = np.asarray(logits)
    if logits.ndim != 2 or logits.shape[1] != len(classes):
        raise ValueError("Dimensiones incorrectas en los logits de clasificación")
    if not np.isfinite(logits).all():
        raise FloatingPointError("Los logits contienen valores no finitos")
    return [classes[int(index)] for index in logits.argmax(axis=1)]


class Tee:
    def __init__(self, terminal, logfile, lock):
        self.terminal, self.logfile, self.lock = terminal, logfile, lock

    def write(self, text):
        with self.lock:
            self.terminal.write(text)
            self.logfile.write(text)
            self.terminal.flush()
            self.logfile.flush()
        return len(text)

    def flush(self):
        with self.lock:
            self.terminal.flush()
            self.logfile.flush()

    def __getattr__(self, name):
        return getattr(self.terminal, name)


def gpu_memory():
    torch = sys.modules.get("torch")
    if torch is None:
        return None
    try:
        if not torch.cuda.is_available():
            return None
        return {
            "allocated_gib": torch.cuda.memory_allocated() / 2**30,
            "reserved_gib": torch.cuda.memory_reserved() / 2**30,
            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
            "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        }
    except Exception as error:
        # Un fallo del controlador no debe impedir guardar el error original.
        return {"error": f"{type(error).__name__}: {error}"}


def run_logged(args, job):
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + args.command
    run_dir = args.output_root.resolve() / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    summary = {"status": "running", "command": args.command, "started_utc": utc_now()}
    old_handlers, old_propagate, old_level = LOGGER.handlers[:], LOGGER.propagate, LOGGER.level
    with (run_dir / "training.log").open("w", encoding="utf-8", buffering=1) as logfile:
        lock = threading.Lock()
        with redirect_stdout(Tee(sys.stdout, logfile, lock)), redirect_stderr(Tee(sys.stderr, logfile, lock)):
            handler = logging.StreamHandler(sys.stderr)
            handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))
            LOGGER.handlers, LOGGER.propagate = [handler], False
            LOGGER.setLevel(logging.INFO)
            try:
                write_json(run_dir / "command.json", vars(args))
                LOGGER.info("Inicio: %s. Resultados: %s", args.command, run_dir)
                result = job(args, run_dir)
                summary.update(result)
                summary["status"] = "smoke_complete" if args.command == "smoke" else "complete"
                LOGGER.info("Proceso completado. Resultados: %s", run_dir)
                return run_dir
            except BaseException as error:
                summary.update({
                    "status": "interrupted" if isinstance(error, KeyboardInterrupt) else "failed",
                    "error_type": type(error).__name__, "error": str(error),
                })
                LOGGER.exception("El proceso no ha terminado correctamente")
                raise
            finally:
                summary.update({
                    "finished_utc": utc_now(),
                    "elapsed_seconds": time.monotonic() - started,
                    "gpu_memory": gpu_memory(),
                })
                write_json(run_dir / "summary.json", summary)
                handler.flush()
                LOGGER.handlers, LOGGER.propagate, LOGGER.level = old_handlers, old_propagate, old_level
                handler.close()


def choose_dtype(torch, device, precision):
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("No hay CUDA disponible. check-data funciona sin GPU; --device cpu requiere suficiente RAM.")
    if precision == "auto":
        return (
            torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        ) if device == "cuda" else torch.float32
    if precision == "bfloat16" and device == "cuda" and not torch.cuda.is_bf16_supported():
        raise ValueError("La GPU no soporta bfloat16; utiliza --precision float16")
    if device == "cpu" and precision != "float32":
        raise ValueError("La ruta CPU utiliza --precision float32 o auto")
    return getattr(torch, precision)


def training_config(args):
    return {
        "max_length": args.max_length, "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout,
        "target_modules": list(TARGET_MODULES), "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation": 1 if args.command == "smoke" else args.gradient_accumulation,
        "epochs": args.epochs, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "warmup_ratio": args.warmup_ratio,
        "early_stopping": False, "save_checkpoints": False,
        "model_selection": "last_epoch", "seed": args.seed,
    }


def feature_extraction_config():
    return {
        "architecture": "Qwen2LastEightForSequenceClassification",
        "num_layers": 8, "hidden_states_indices": list(range(-8, 0)),
        "token_pooling": "last_non_padding_token",
        "layer_pooling": "concatenate", "layer_order": "oldest_to_newest",
        "last_layer_normalization": "final_decoder_norm",
    }


def run_training(args, run_dir):
    bundle = load_data(args.data_dir)

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from peft import LoraConfig, TaskType, cast_mixed_precision_params, get_peft_model
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
    from modelo_ultimas_capas import Qwen2LastEightForSequenceClassification
    from transformers import (
        AutoTokenizer, DataCollatorWithPadding,
        Trainer, TrainerCallback, TrainingArguments, set_seed,
    )

    dtype = choose_dtype(torch, args.device, args.precision)
    use_cuda = args.device == "cuda"
    set_seed(args.seed)
    if use_cuda:
        torch.cuda.reset_peak_memory_stats()
        LOGGER.info("GPU: %s; VRAM total: %.2f GiB", torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory / 2**30)
    LOGGER.info("Modelo: %s; pesos base: %s; train=%d; val=%d", args.model_id, dtype, len(bundle.train), len(bundle.val))
    config = {
        "mode": args.command, "model_id": args.model_id,
        "classes": bundle.classes, "data_sha256": bundle.hashes,
        "base_weights_dtype": str(dtype).removeprefix("torch."),
        "feature_extraction": feature_extraction_config(),
        "training": training_config(args), "created_utc": utc_now(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "scikit-learn")
        },
    }
    write_json(run_dir / "run_config.json", config)
    LOGGER.info("Preparando la caché del modelo en %s. La primera descarga de 32B ocupa unos 65 GB.", args.cache_dir)
    snapshot = Path(snapshot_download(
        repo_id=args.model_id, revision=args.revision, cache_dir=str(args.cache_dir),
        local_files_only=args.offline,
        allow_patterns=["*.json", "*.safetensors", "*.txt", "LICENSE", "README.md"],
    ))
    resolved_revision = snapshot.name
    if len(resolved_revision) != 40 or any(char not in "0123456789abcdef" for char in resolved_revision):
        raise ValueError("No se ha identificado el SHA exacto del modelo base")
    config["base_model_revision"] = resolved_revision
    write_json(run_dir / "run_config.json", config)

    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side, tokenizer.truncation_side = "right", "right"
    train_rows, val_rows = bundle.train, bundle.val
    if args.command == "smoke":
        # Elegimos los ejemplos más largos por clase para probar el uso de memoria.
        def longest_examples(rows, count):
            encoded = tokenizer(
                [row["text"] for row in rows], truncation=True,
                max_length=args.max_length, padding=False,
            )
            order = sorted(range(len(rows)), key=lambda index: len(encoded["input_ids"][index]), reverse=True)
            return subset_per_class([rows[index] for index in order], count)

        train_rows = longest_examples(train_rows, 2)
        val_rows = longest_examples(val_rows, 1)
        LOGGER.info("Prueba breve: %d train, %d val, %d pasos; sus métricas no evalúan un modelo entrenado.", len(train_rows), len(val_rows), args.steps)
    label2id = {label: index for index, label in enumerate(bundle.classes)}
    train_dataset = AttributionDataset(train_rows, tokenizer, args.max_length, label2id)
    val_dataset = AttributionDataset(val_rows, tokenizer, args.max_length, label2id)
    model = Qwen2LastEightForSequenceClassification.from_pretrained(
        snapshot, num_labels=18, id2label=dict(enumerate(bundle.classes)), label2id=label2id,
        problem_type="single_label_classification", dtype=dtype, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True,
    )
    model.config.pad_token_id, model.config.use_cache = tokenizer.pad_token_id, False
    config["classifier_input_size"] = model.score.in_features
    LOGGER.info("Clasificador: último token válido de las últimas 8 capas, concatenación de %d dimensiones", model.score.in_features)
    model = get_peft_model(model, LoraConfig(
        task_type=TaskType.SEQ_CLS, r=args.lora_rank, lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout, bias="none", target_modules=list(TARGET_MODULES),
        modules_to_save=["score"],
    ))
    cast_mixed_precision_params(model, dtype=dtype)
    model.enable_input_require_grads()
    trainable = [(name, parameter) for name, parameter in model.named_parameters() if parameter.requires_grad]
    if not any("lora_" in name for name, _ in trainable) or not any(".score." in name for name, _ in trainable):
        raise ValueError("Faltan adaptadores LoRA o cabeza de clasificación entrenables")
    if any("lora_" not in name and ".score." not in name for name, _ in trainable):
        raise ValueError("Hay parámetros entrenables fuera de LoRA y de score")
    config["trainable_parameters"] = sum(parameter.numel() for _, parameter in trainable)
    LOGGER.info("Parámetros entrenables: %s", f"{config['trainable_parameters']:,}")
    write_json(run_dir / "run_config.json", config)

    def compute_metrics(prediction):
        logits = prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        predicted_labels = decode_predictions(logits, bundle.classes)
        labels = [bundle.classes[int(index)] for index in prediction.label_ids]
        return {
            "accuracy": accuracy_score(labels, predicted_labels),
            "balanced_accuracy": balanced_accuracy_score(labels, predicted_labels),
            "f1_macro": f1_score(labels, predicted_labels, average="macro", zero_division=0),
        }

    smoke = args.command == "smoke"
    validation_history = []
    validation_history_path = run_dir / "validation_history.csv"

    class HistoryCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            event = {"timestamp_utc": utc_now(), "step": state.global_step, "epoch": state.epoch, **logs}
            with (run_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, allow_nan=False, default=json_default) + "\n")
            LOGGER.info("Métricas: %s", json.dumps(event, default=json_default))

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if smoke or not state.is_world_process_zero or not metrics or "eval_balanced_accuracy" not in metrics:
                return
            balanced_accuracy = float(metrics["eval_balanced_accuracy"])
            if not math.isfinite(balanced_accuracy):
                raise FloatingPointError("La balanced accuracy de validación no es finita")
            validation_history.append({
                "epoch": float(state.epoch), "step": state.global_step,
                "balanced_accuracy": balanced_accuracy, "timestamp_utc": utc_now(),
            })
            # Publicar el historial completo tras cada época, conservando el
            # archivo anterior si se interrumpe la escritura del temporal.
            temporary = validation_history_path.with_suffix(".csv.tmp")
            with temporary.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(validation_history[0]))
                writer.writeheader()
                writer.writerows(validation_history)
            temporary.replace(validation_history_path)

    training_args = TrainingArguments(
        output_dir=str(run_dir), num_train_epochs=args.epochs,
        max_steps=args.steps if smoke else -1,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        warmup_ratio=0.0 if smoke else args.warmup_ratio, lr_scheduler_type="cosine",
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=1 if smoke else args.gradient_accumulation,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no" if smoke else "epoch", save_strategy="no",
        logging_steps=1 if smoke else args.logging_steps, logging_first_step=True,
        logging_nan_inf_filter=False, disable_tqdm=True,
        load_best_model_at_end=False,
        max_grad_norm=1.0, fp16=use_cuda and dtype == torch.float16,
        bf16=use_cuda and dtype == torch.bfloat16, use_cpu=not use_cuda,
        optim="adamw_torch", dataloader_num_workers=0, dataloader_pin_memory=use_cuda,
        remove_unused_columns=False, label_names=["labels"], report_to="none",
        seed=args.seed, data_seed=args.seed,
    )
    callbacks = [HistoryCallback()]
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
        processing_class=tokenizer, compute_metrics=compute_metrics, callbacks=callbacks,
    )
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train()
    if trainer.state.global_step < 1:
        raise RuntimeError("No se ha completado ningún paso de entrenamiento")
    write_json(run_dir / "training_metrics.json", result.metrics)
    write_json(run_dir / "training_history.json", trainer.state.log_history)
    validation = trainer.predict(val_dataset, metric_key_prefix="validation")
    logits = validation.predictions[0] if isinstance(validation.predictions, tuple) else validation.predictions
    predicted = decode_predictions(logits, bundle.classes)
    truth = [row["model"] for row in val_rows]
    write_json(run_dir / "validation_metrics.json", validation.metrics)
    report = classification_report(truth, predicted, labels=bundle.classes, digits=4, zero_division=0)
    (run_dir / "classification_report.txt").write_text(report, encoding="utf-8")
    write_json(run_dir / "classification_report.json", classification_report(
        truth, predicted, labels=bundle.classes, output_dict=True, zero_division=0,
    ))
    LOGGER.info("Resultados de validación:\n%s", report)
    probabilities = torch.softmax(torch.as_tensor(np.asarray(logits), dtype=torch.float32), dim=-1).numpy()
    with (run_dir / "validation_predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        fields = ["id", "prompt_id", "true_model", "predicted_model"] + ["prob_" + label for label in bundle.classes]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row, predicted_label, probability in zip(val_rows, predicted, probabilities):
            writer.writerow({
                "id": row["id"], "prompt_id": row["prompt_id"], "true_model": row["model"],
                "predicted_model": predicted_label,
                **dict(zip(("prob_" + label for label in bundle.classes), map(float, probability))),
            })
    adapter = None
    if not smoke:
        adapter = run_dir / "adapter"
        trainer.model.peft_config["default"].base_model_name_or_path = args.model_id
        trainer.model.peft_config["default"].revision = resolved_revision
        trainer.model.save_pretrained(adapter, safe_serialization=True)
        tokenizer.save_pretrained(adapter)
        write_json(adapter / "attribution_config.json", {
            "schema_version": 2, "trained": True, "base_model_id": args.model_id,
            "feature_extraction": config["feature_extraction"],
            "classifier_input_size": config["classifier_input_size"],
            "base_model_revision": resolved_revision, "classes": bundle.classes,
            "max_length": args.max_length, "task": "single_label_classification",
            "preserve_case": True, "preserve_punctuation": True,
            "data_sha256": bundle.hashes, "group_column": "prompt_id",
            "base_weights_dtype": str(dtype).removeprefix("torch."),
            "trainable_weights_dtype": "float32",
            "model_selection": "last_epoch", "completed_epochs": trainer.state.epoch,
            "training": config["training"], "validation_metrics": validation.metrics,
            "package_versions": config["package_versions"],
        })
        LOGGER.info("Adaptador y cabeza de la última época (%s) guardados en %s", trainer.state.epoch, adapter)
    return {
        "model_id": args.model_id, "base_model_revision": resolved_revision,
        "train_rows_used": len(train_rows), "validation_rows_used": len(val_rows),
        "train_metrics": result.metrics, "validation_metrics": validation.metrics,
        "checkpoints_saved": False,
        "model_selection": "last_epoch" if not smoke else None,
        "completed_epochs": trainer.state.epoch,
        "validation_history_csv": str(validation_history_path) if not smoke else None,
        "adapter_dir": str(adapter) if adapter else None,
        "smoke_only": smoke,
    }


def run_prediction(args, run_dir):
    if args.text is not None:
        if not args.text.strip():
            raise ValueError("El texto de entrada está vacío")
        rows = [{"id": "input", "text": args.text}]
    else:
        rows = read_csv(args.input, labelled=False)
    metadata = json.loads((args.adapter / "attribution_config.json").read_text(encoding="utf-8"))
    classes = metadata["classes"]
    if metadata.get("trained") is not True or len(classes) != 18 or len(set(classes)) != 18:
        raise ValueError("Se necesita un adaptador entrenado con 18 etiquetas")
    if metadata.get("schema_version") != 2 or metadata.get("feature_extraction") != feature_extraction_config():
        raise ValueError("Se necesita un adaptador de remoto5 con embeddings de las últimas 8 capas")

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from modelo_ultimas_capas import Qwen2LastEightForSequenceClassification

    dtype = choose_dtype(torch, args.device, args.precision)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side, tokenizer.truncation_side = "right", "right"
    base = Qwen2LastEightForSequenceClassification.from_pretrained(
        metadata["base_model_id"], revision=metadata["base_model_revision"], cache_dir=str(args.cache_dir),
        num_labels=18, id2label=dict(enumerate(classes)),
        label2id={label: index for index, label in enumerate(classes)},
        problem_type="single_label_classification", dtype=dtype, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=not args.allow_download, trust_remote_code=False,
        low_cpu_mem_usage=True,
    )
    base.config.pad_token_id, base.config.use_cache = tokenizer.pad_token_id, False
    if metadata.get("classifier_input_size") != base.score.in_features:
        raise ValueError("La dimensión del clasificador no coincide con el adaptador guardado")
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    model.to(device=args.device, dtype=dtype)
    model.eval()
    predicted = []
    with torch.inference_mode():
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            encoded = tokenizer(
                [row["text"] for row in batch], padding=True, truncation=True,
                max_length=int(metadata["max_length"]), return_tensors="pt",
            )
            encoded = {key: value.to(args.device) for key, value in encoded.items()}
            logits = model(**encoded).logits.float().cpu().numpy()
            predicted.extend(decode_predictions(logits, classes))
    output = args.output or run_dir / "predictions.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["id", "model"])
        writer.writeheader()
        writer.writerows({"id": row["id"], "model": label} for row, label in zip(rows, predicted))
    if args.text is not None:
        print(predicted[0])
    LOGGER.info("Predicciones guardadas en %s", output)
    return {"rows": len(rows), "predictions_file": str(output), "adapter_dir": str(args.adapter.resolve())}


def positive_int(value):
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("Debe ser un entero positivo")
    return parsed


def positive_float(value):
    parsed = float(value)
    if not math.isfinite(parsed) or parsed <= 0:
        raise argparse.ArgumentTypeError("Debe ser un número positivo y finito")
    return parsed


def probability(value):
    parsed = float(value)
    if not math.isfinite(parsed) or not 0 <= parsed < 1:
        raise argparse.ArgumentTypeError("Debe estar entre 0 (incluido) y 1 (excluido)")
    return parsed


def build_parser():
    default_data = PROJECT_DATA if (PROJECT_DATA / "splits").is_dir() else ROOT / "data"
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-data", help="Verificar el reparto y sus hashes, sin GPU ni librerías de LLM")
    check.add_argument("--data-dir", type=Path, default=default_data)
    for command in ("smoke", "train", "predict"):
        sub = commands.add_parser(command, help={
            "smoke": "Probar carga, entrenamiento breve y evaluación; no exporta adaptador",
            "train": "Entrenar y guardar el adaptador LoRA de la última época, sin checkpoints",
            "predict": "Clasificar un texto o un CSV con un adaptador entrenado",
        }[command])
        sub.add_argument("--cache-dir", type=Path, default=ROOT / "models/hf_cache")
        sub.add_argument("--output-root", type=Path, default=ROOT / "outputs")
        sub.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
        sub.add_argument("--precision", choices=("auto", "bfloat16", "float16", "float32"), default="auto")
        sub.add_argument("--batch-size", type=positive_int, default=1)
        if command == "predict":
            sub.add_argument("--adapter", type=Path, required=True)
            inputs = sub.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--text")
            inputs.add_argument("--input", type=Path)
            sub.add_argument("--output", type=Path)
            sub.add_argument("--allow-download", action="store_true", help="Permitir descargar el modelo base si falta en caché")
            continue
        sub.add_argument("--data-dir", type=Path, default=default_data)
        sub.add_argument("--model-id", default="Qwen/Qwen2.5-32B")
        sub.add_argument("--revision", default="main")
        sub.add_argument("--offline", action="store_true")
        sub.add_argument("--max-length", type=positive_int, default=768)
        sub.add_argument("--lora-rank", type=positive_int, default=16)
        sub.add_argument("--lora-alpha", type=positive_int, default=32)
        sub.add_argument("--lora-dropout", type=probability, default=0.1)
        sub.add_argument("--eval-batch-size", type=positive_int, default=1)
        sub.add_argument("--gradient-accumulation", type=positive_int, default=16)
        sub.add_argument("--epochs", type=positive_int, default=50)
        sub.add_argument("--learning-rate", type=positive_float, default=2e-4)
        sub.add_argument("--weight-decay", type=probability, default=0.01)
        sub.add_argument("--warmup-ratio", type=probability, default=0.1)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--logging-steps", type=positive_int, default=20)
        if command == "smoke":
            sub.add_argument("--steps", type=positive_int, default=2)
    return parser


def main(argv=None):
    args = build_parser().parse_args(argv)
    if args.command == "check-data":
        print(json.dumps(data_summary(load_data(args.data_dir)), indent=2, ensure_ascii=False))
        return 0
    if args.command == "predict" and args.output and args.output.exists():
        raise FileExistsError(f"Ya existe el archivo de predicciones: {args.output}")
    try:
        run_logged(args, run_prediction if args.command == "predict" else run_training)
    except KeyboardInterrupt:
        return 130
    except Exception:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
