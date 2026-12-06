#!/usr/bin/env python3
"""Atribución con Qwen3-32B, LoRA y un PCA por cada octava capa y la final."""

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
import shutil
import sys
import threading
import time


ROOT = Path(__file__).resolve().parent
PROJECT_DATA = ROOT.parent.parent / "Proyecto/data"
# Huellas de los tres CSV registradas en run_config.json durante el entrenamiento original.
PROJECT_FILES = {
    "train": (2159, "d1866539b93ad3a092812567ff59a54d92ea55860bf886e5fbc3be01d46607de"),
    "val": (540, "a63e255ba029b484ff2d5c6afcf3fca74c01dc94ca73aa7027dd9019bfe4365d"),
    "test": (3, "4545aa3a3459f4c0724f97ad5bd06c4caa3506bdfea5fab905e8203184fc0c57"),
}
LOGGER = logging.getLogger("Qwen_with_PCA")
PCA_FILE = "layer_pca.safetensors"
FEATURE_EXTRACTION = "last_token_every_8_layers_and_final_independent_pca_concat"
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
    shared_layout = data_dir == PROJECT_DATA or (data_dir / "splits").is_dir()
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
        # La ejecución original utiliza las etiquetas en orden alfabético.
        manifest["classes"] = sorted({row["model"] for row in train})
    classes = manifest["classes"]
    if (
        len(classes) != 18 or len(set(classes)) != 18
        or any(not isinstance(label, str) or not label for label in classes)
    ):
        raise ValueError("El manifiesto debe contener 18 etiquetas distintas")
    for name in ("train", "val"):
        counts = dict(Counter(row["model"] for row in splits[name]))
        prompts = len({row["prompt_id"] for row in splits[name]})
        if set(counts) != set(classes):
            raise ValueError(f"{name}: no contiene exactamente las 18 clases")
        info = manifest["files"][name]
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
        "pca_components": args.pca_components,
        "max_length": args.max_length, "lora_rank": args.lora_rank,
        "lora_alpha": args.lora_alpha, "lora_dropout": args.lora_dropout,
        "target_modules": list(TARGET_MODULES), "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation": 1 if args.command == "smoke" else args.gradient_accumulation,
        "epochs": args.epochs, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "warmup_ratio": args.warmup_ratio,
        "early_stopping_patience": args.patience, "seed": args.seed,
    }


def check_resume(checkpoint, current):
    checkpoint = Path(checkpoint).resolve()
    for filename in ("trainer_state.json", "adapter_model.safetensors", "optimizer.pt", "scheduler.pt"):
        if not (checkpoint / filename).is_file():
            raise ValueError(f"Checkpoint incompleto: falta {checkpoint / filename}")
    old = json.loads((checkpoint.parent.parent / "run_config.json").read_text(encoding="utf-8"))
    if old.get("mode") != "train":
        raise ValueError("Solo se puede reanudar un entrenamiento completo")
    for key in ("model_id", "classes", "data_sha256", "training", "base_weights_dtype", "feature_extraction"):
        if old.get(key) != current.get(key):
            raise ValueError(f"El checkpoint utiliza otra configuración: {key}")
    verify_pca(checkpoint.parent.parent, old)
    return checkpoint, old


def verify_pca(directory, metadata):
    path = directory / PCA_FILE
    if not path.is_file() or file_hash(path) != metadata.get("pca_sha256"):
        raise ValueError(f"Falta el PCA original o su SHA256 es incorrecto: {path}")
    return path


def load_base_model(source, classes, components, dtype, **source_options):
    from transformers import AutoConfig
    from modelo_pca import Qwen3PCAForSequenceClassification

    config = AutoConfig.from_pretrained(source, trust_remote_code=False, **source_options)
    config.id2label = dict(enumerate(classes))
    config.label2id = {label: index for index, label in enumerate(classes)}
    config.problem_type = "single_label_classification"
    config.pca_components = components
    return Qwen3PCAForSequenceClassification.from_pretrained(
        source, config=config, dtype=dtype, attn_implementation="sdpa",
        use_safetensors=True, low_cpu_mem_usage=True, **source_options,
    )


def run_training(args, run_dir):
    bundle = load_data(args.data_dir)
    calibration_rows = len(subset_per_class(bundle.train, 2)) if args.command == "smoke" else len(bundle.train)
    if args.pca_components >= calibration_rows:
        raise ValueError(
            f"Con {calibration_rows} textos de train, --pca-components debe ser como máximo {calibration_rows - 1}"
        )

    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from modelo_pca import fit_layer_pca, load_layer_pca, save_layer_pca
    from peft import LoraConfig, TaskType, cast_mixed_precision_params, get_peft_model
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
    from transformers import (
        AutoTokenizer, DataCollatorWithPadding,
        EarlyStoppingCallback, Trainer, TrainerCallback, TrainingArguments, set_seed,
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
        "feature_extraction": FEATURE_EXTRACTION,
        "training": training_config(args), "created_utc": utc_now(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "peft", "accelerate", "huggingface-hub", "scikit-learn")
        },
    }
    resume = getattr(args, "resume_from_checkpoint", None)
    revision = args.revision
    if resume is not None:
        resume, previous_config = check_resume(resume, config)
        previous_revision = previous_config["base_model_revision"]
        if revision not in ("main", previous_revision):
            raise ValueError("La revisión solicitada difiere de la del checkpoint")
        revision = previous_revision
        config["resumed_from"] = str(resume)
    write_json(run_dir / "run_config.json", config)
    LOGGER.info("Preparando la caché del modelo en %s. La primera descarga de 32B ocupa unos 65 GB.", args.cache_dir)
    snapshot = Path(snapshot_download(
        repo_id=args.model_id, revision=revision, cache_dir=str(args.cache_dir),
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
    model = load_base_model(snapshot, bundle.classes, args.pca_components, dtype, local_files_only=True)
    config["hidden_states_indices"] = list(model.layer_indices)
    if resume and previous_config.get("hidden_states_indices") != config["hidden_states_indices"]:
        raise ValueError("Las capas seleccionadas difieren de las del checkpoint")
    model.config.pad_token_id = tokenizer.pad_token_id
    model.to(args.device)
    collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8, return_tensors="pt")
    pca_path = run_dir / PCA_FILE
    if resume:
        shutil.copyfile(resume.parent.parent / PCA_FILE, pca_path)
        load_layer_pca(model, pca_path)
    else:
        LOGGER.info("Ajustando un PCA por capa con %d textos de train", len(train_dataset))
        loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=args.eval_batch_size, shuffle=False, collate_fn=collator,
        )
        fit_layer_pca(model, loader, args.seed)
        if args.command == "train":
            save_layer_pca(model, pca_path)
    if args.command == "train":
        config["pca_sha256"] = file_hash(pca_path)
    config["classifier_input_size"] = model.score.in_features
    LOGGER.info("Capas %s, %d componentes por capa, %d entradas al clasificador",
                model.layer_indices, args.pca_components, model.score.in_features)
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

    class HistoryCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            event = {"timestamp_utc": utc_now(), "step": state.global_step, "epoch": state.epoch, **logs}
            with (run_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, allow_nan=False, default=json_default) + "\n")
            LOGGER.info("Métricas: %s", json.dumps(event, default=json_default))

    smoke = args.command == "smoke"
    training_args = TrainingArguments(
        output_dir=str(run_dir / "checkpoints"), num_train_epochs=args.epochs,
        max_steps=args.steps if smoke else -1,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        warmup_ratio=0.0 if smoke else args.warmup_ratio, lr_scheduler_type="cosine",
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=1 if smoke else args.gradient_accumulation,
        gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
        eval_strategy="no" if smoke else "epoch", save_strategy="no" if smoke else "epoch",
        logging_steps=1 if smoke else args.logging_steps, logging_first_step=True,
        logging_nan_inf_filter=False, disable_tqdm=True,
        save_total_limit=2, load_best_model_at_end=not smoke,
        metric_for_best_model="balanced_accuracy", greater_is_better=True,
        max_grad_norm=1.0, fp16=use_cuda and dtype == torch.float16,
        bf16=use_cuda and dtype == torch.bfloat16, use_cpu=not use_cuda,
        optim="adamw_torch", dataloader_num_workers=0, dataloader_pin_memory=use_cuda,
        remove_unused_columns=False, label_names=["labels"], report_to="none",
        seed=args.seed, data_seed=args.seed,
    )
    callbacks = [HistoryCallback()]
    if not smoke:
        callbacks.append(EarlyStoppingCallback(early_stopping_patience=args.patience))
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset,
        data_collator=collator,
        processing_class=tokenizer, compute_metrics=compute_metrics, callbacks=callbacks,
    )
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    if trainer.state.global_step < 1:
        raise RuntimeError("No se ha completado ningún paso de entrenamiento")
    write_json(run_dir / "training_metrics.json", result.metrics)
    write_json(run_dir / "training_history.json", trainer.state.log_history)
    if not smoke:
        trainer.save_state()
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
        trainer.model.save_pretrained(adapter, safe_serialization=True, save_embedding_layers=False)
        tokenizer.save_pretrained(adapter)
        shutil.copyfile(pca_path, adapter / PCA_FILE)
        write_json(adapter / "attribution_config.json", {
            "schema_version": 4, "trained": True, "base_model_id": args.model_id,
            "feature_extraction": config["feature_extraction"],
            "hidden_states_indices": config["hidden_states_indices"],
            "classifier_input_size": config["classifier_input_size"],
            "pca_sha256": config["pca_sha256"],
            "base_model_revision": resolved_revision, "classes": bundle.classes,
            "max_length": args.max_length, "task": "single_label_classification",
            "preserve_case": True, "preserve_punctuation": True,
            "data_sha256": bundle.hashes, "group_column": "prompt_id",
            "base_weights_dtype": str(dtype).removeprefix("torch."),
            "trainable_weights_dtype": "float32",
            "training": config["training"], "validation_metrics": validation.metrics,
            "package_versions": config["package_versions"],
        })
        LOGGER.info("Adaptador y cabeza de clasificación guardados en %s", adapter)
    evaluation_history = [
        entry for entry in trainer.state.log_history if "eval_balanced_accuracy" in entry
    ]
    best_event = max(evaluation_history, key=lambda entry: entry["eval_balanced_accuracy"]) if evaluation_history else {}
    return {
        "model_id": args.model_id, "base_model_revision": resolved_revision,
        "train_rows_used": len(train_rows), "validation_rows_used": len(val_rows),
        "train_metrics": result.metrics, "validation_metrics": validation.metrics,
        "best_checkpoint": trainer.state.best_model_checkpoint,
        "best_balanced_accuracy": trainer.state.best_metric,
        "best_epoch": best_event.get("epoch"),
        "adapter_dir": str(adapter) if adapter else None,
        "smoke_only": smoke,
    }


def load_prediction_model(args):
    metadata = json.loads((args.adapter / "attribution_config.json").read_text(encoding="utf-8"))
    classes = metadata["classes"]
    if metadata.get("trained") is not True or len(classes) != 18 or len(set(classes)) != 18:
        raise ValueError("Se necesita un adaptador entrenado con 18 etiquetas")
    if metadata.get("schema_version") != 4 or metadata.get("feature_extraction") != FEATURE_EXTRACTION:
        raise ValueError("Se necesita un adaptador de Qwen_with_PCA con PCA en las capas seleccionadas")
    pca_path = verify_pca(args.adapter, metadata)

    import torch
    from peft import PeftModel
    from transformers import AutoTokenizer
    from modelo_pca import load_layer_pca

    dtype = choose_dtype(torch, args.device, args.precision)
    tokenizer = AutoTokenizer.from_pretrained(args.adapter, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side, tokenizer.truncation_side = "right", "right"
    base = load_base_model(
        metadata["base_model_id"], classes, metadata["training"]["pca_components"], dtype,
        revision=metadata["base_model_revision"], cache_dir=str(args.cache_dir),
        local_files_only=not args.allow_download,
    )
    base.config.pad_token_id = tokenizer.pad_token_id
    if list(base.layer_indices) != metadata.get("hidden_states_indices"):
        raise ValueError("Las capas seleccionadas difieren de las guardadas en el adaptador")
    if base.score.in_features != metadata["classifier_input_size"]:
        raise ValueError("La dimensión del clasificador difiere de la guardada")
    base.score.float()
    load_layer_pca(base, pca_path)
    model = PeftModel.from_pretrained(base, args.adapter, is_trainable=False)
    model.to(device=args.device)
    model.eval()
    return model, tokenizer, metadata, dtype


def run_prediction(args, run_dir):
    import torch

    if args.text is not None:
        if not args.text.strip():
            raise ValueError("El texto de entrada está vacío")
        rows = [{"id": "input", "text": args.text}]
    else:
        rows = read_csv(args.input, labelled=False)
    model, tokenizer, metadata, dtype = load_prediction_model(args)
    classes = metadata["classes"]
    predicted = []
    mixed_precision = args.device == "cuda" and dtype in (torch.bfloat16, torch.float16)
    with torch.inference_mode(), torch.autocast(args.device, dtype=dtype, enabled=mixed_precision):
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
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-data", help="Verificar el reparto y sus hashes, sin GPU ni librerías de LLM")
    check.add_argument("--data-dir", type=Path, default=PROJECT_DATA)
    for command in ("smoke", "train", "predict"):
        sub = commands.add_parser(command, help={
            "smoke": "Probar carga, entrenamiento breve y evaluación; no exporta adaptador",
            "train": "Entrenar y guardar el mejor adaptador LoRA",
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
        sub.add_argument("--data-dir", type=Path, default=PROJECT_DATA)
        sub.add_argument("--model-id", default="Qwen/Qwen3-32B")
        sub.add_argument("--revision", default="main")
        sub.add_argument("--offline", action="store_true")
        sub.add_argument("--max-length", type=positive_int, default=768)
        sub.add_argument("--pca-components", type=positive_int, default=32,
                         help="Componentes principales por capa (32 por defecto)")
        sub.add_argument("--lora-rank", type=positive_int, default=16)
        sub.add_argument("--lora-alpha", type=positive_int, default=32)
        sub.add_argument("--lora-dropout", type=probability, default=0.1)
        sub.add_argument("--eval-batch-size", type=positive_int, default=1)
        sub.add_argument("--gradient-accumulation", type=positive_int, default=16)
        sub.add_argument("--epochs", type=positive_int, default=8)
        sub.add_argument("--learning-rate", type=positive_float, default=2e-4)
        sub.add_argument("--weight-decay", type=probability, default=0.01)
        sub.add_argument("--warmup-ratio", type=probability, default=0.1)
        sub.add_argument("--patience", type=positive_int, default=2)
        sub.add_argument("--seed", type=int, default=42)
        sub.add_argument("--logging-steps", type=positive_int, default=20)
        if command == "smoke":
            sub.add_argument("--steps", type=positive_int, default=2)
        else:
            sub.add_argument("--resume-from-checkpoint", type=Path)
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
