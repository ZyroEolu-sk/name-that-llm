#!/usr/bin/env python3
"""Unsloth: ajuste directo de los ocho últimos bloques de Qwen2.5-14B."""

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
import os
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
LOGGER = logging.getLogger("remoto3")
DEFAULT_MODEL = "Qwen/Qwen2.5-14B"
TRAIN_LAST_DECODER_LAYERS = 8
TRAINING_METHOD = "unsloth_direct_last_eight_decoder_layers_and_score"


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


def require_cuda(torch):
    if int(os.environ.get("WORLD_SIZE", "1")) != 1:
        raise RuntimeError("Este paquete utiliza una sola GPU; no lanzarlo con torchrun.")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("Se necesita una GPU CUDA con BF16, por ejemplo A100/H100 de 80 GB.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Selecciona una sola GPU con CUDA_VISIBLE_DEVICES=0 (o el índice deseado).")
    return torch.bfloat16


def configure_trainable_layers(model):
    """Congelar primero; abrir solo los ocho bloques finales y el clasificador.

    Se llama DESPUÉS de preparar el full finetuning de Unsloth. No ejecutar
    prepare_model_for_training después: volvería a abrir el modelo entero.
    """
    import torch

    if model.config.model_type != "qwen2" or getattr(model, "peft_config", None):
        raise ValueError("Se requiere Qwen2/Qwen2.5 sin adaptadores PEFT")
    if getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False):
        raise ValueError("El ajuste directo requiere pesos sin cuantización")
    layers = model.model.layers
    if len(layers) < TRAIN_LAST_DECODER_LAYERS:
        raise ValueError("Se necesitan al menos ocho bloques decoder")
    model.gradient_checkpointing_disable()
    # Unsloth puede haber añadido este hook incluso sin checkpointing.
    # Sin él, el prefijo congelado se evalúa sin construir un grafo autograd.
    for module in model.modules():
        if hasattr(module, "_require_grads_hook"):
            module.disable_input_require_grads()
        if hasattr(module, "_unsloth_gradient_checkpointing"):
            module._unsloth_gradient_checkpointing = False
    model.requires_grad_(False)
    model.zero_grad(set_to_none=True)
    indices = list(range(len(layers) - TRAIN_LAST_DECODER_LAYERS, len(layers)))
    selected_ids = set()
    for module in [layers[index] for index in indices] + [model.score]:
        module.float().requires_grad_(True)
        selected_ids.update(id(parameter) for parameter in module.parameters())
    trainable = [(name, p) for name, p in model.named_parameters() if p.requires_grad]
    if {id(p) for _, p in trainable} != selected_ids:
        raise ValueError("La selección de parámetros no coincide con los ocho bloques y score")
    # Unsloth prepara todas las RMSNorm en FP32 para full finetuning. Las del
    # prefijo y la norma final están congeladas: restauramos su BF16 original.
    for layer in layers[:-TRAIN_LAST_DECODER_LAYERS]:
        layer.input_layernorm.to(dtype=torch.bfloat16)
        layer.post_attention_layernorm.to(dtype=torch.bfloat16)
    model.model.norm.to(dtype=torch.bfloat16)
    # Rechazar un upcast global accidental: haría falsa la estimación de VRAM.
    frozen = [p for p in model.parameters() if not p.requires_grad]
    if any(p.dtype != torch.bfloat16 for p in frozen):
        raise ValueError("Los pesos congelados deben permanecer en BF16")
    model.config.use_cache = False
    weights_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    trainable_count = sum(p.numel() for _, p in trainable)
    return {
        "decoder_layer_indices": indices,
        "total_parameters": sum(p.numel() for p in model.parameters()),
        "trainable_parameters": trainable_count,
        "trainable_names": [name for name, _ in trainable],
        # FP32 grads + dos estados FP32 de AdamW; activaciones NO incluidas.
        "estimated_static_gib": (weights_bytes + trainable_count * 12) / 2**30,
    }


def assert_trainable_scope(model, expected_names):
    actual = {name for name, p in model.named_parameters() if p.requires_grad}
    if actual != set(expected_names):
        raise RuntimeError("Han cambiado los parámetros entrenables después de congelar el modelo")


def gradient_audit(model, expected_names):
    import torch

    assert_trainable_scope(model, expected_names)
    groups = {}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            if parameter.grad is not None:
                raise RuntimeError(f"Un peso congelado recibió gradientes: {name}")
            continue
        grad = parameter.grad
        if grad is None or not torch.isfinite(grad).all().item():
            raise RuntimeError(f"Gradiente ausente o no finito: {name}")
        group = ".".join(name.split(".")[:3]) if name.startswith("model.layers.") else "score"
        groups[group] = groups.get(group, 0.0) + grad.detach().float().norm().item()
    if any(norm <= 0 for norm in groups.values()):
        raise RuntimeError("Un bloque entrenable recibió solo gradientes nulos")
    return groups


def training_config(args):
    return {
        "max_length": args.max_length, "train_last_decoder_layers": TRAIN_LAST_DECODER_LAYERS,
        "train_classifier": True, "trainable_dtype": "float32",
        "gradient_checkpointing": False, "optimizer": "adamw_torch",
        "batch_size": args.batch_size,
        "eval_batch_size": args.eval_batch_size,
        "gradient_accumulation": 1 if args.command == "smoke" else args.gradient_accumulation,
        "epochs": args.epochs, "learning_rate": args.learning_rate,
        "weight_decay": args.weight_decay, "warmup_ratio": args.warmup_ratio,
        "early_stopping": False, "seed": args.seed,
        "save_checkpoints": False, "model_selection": "last_epoch",
    }


def run_training(args, run_dir):
    bundle = load_data(args.data_dir)

    # Debe importarse antes que transformers/peft para aplicar sus parches.
    from unsloth import FastModel
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, f1_score
    from transformers import (
        AutoModelForSequenceClassification, AutoTokenizer, DataCollatorWithPadding,
        Trainer, TrainerCallback, TrainingArguments, set_seed,
    )

    dtype = require_cuda(torch)
    set_seed(args.seed)
    torch.cuda.reset_peak_memory_stats()
    LOGGER.info("GPU: %s; VRAM total: %.2f GiB", torch.cuda.get_device_name(), torch.cuda.get_device_properties(0).total_memory / 2**30)
    LOGGER.info("Modelo: %s; pesos base: %s; train=%d; val=%d", args.model_id, dtype, len(bundle.train), len(bundle.val))
    config = {
        "mode": args.command, "model_id": args.model_id,
        "classes": bundle.classes, "data_sha256": bundle.hashes,
        "base_weights_dtype": str(dtype).removeprefix("torch."),
        "training": training_config(args), "created_utc": utc_now(),
        "package_versions": {
            name: importlib.metadata.version(name)
            for name in ("torch", "transformers", "unsloth", "unsloth_zoo", "accelerate", "huggingface-hub", "scikit-learn")
        },
    }
    write_json(run_dir / "run_config.json", config)
    LOGGER.info("Preparando la caché del modelo en %s. La primera descarga de 14B ocupa unos 30 GB.", args.cache_dir)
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
    model, loaded_tokenizer = FastModel.from_pretrained(
        model_name=str(snapshot), auto_model=AutoModelForSequenceClassification,
        num_labels=18, id2label=dict(enumerate(bundle.classes)), label2id=label2id,
        problem_type="single_label_classification", dtype=dtype, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=True, trust_remote_code=False, low_cpu_mem_usage=True,
        max_seq_length=args.max_length, full_finetuning=True,
        load_in_4bit=False, load_in_8bit=False, load_in_16bit=True,
        float32_mixed_precision=False, use_gradient_checkpointing=False,
        use_exact_model_name=True, device_map={"": 0}, return_logits=True,
    )
    # Usamos el tokenizador de la revisión exacta para dataset e inferencia.
    del loaded_tokenizer
    model.config.pad_token_id, model.config.use_cache = tokenizer.pad_token_id, False
    FastModel.for_training(model, use_gradient_checkpointing=False)
    config.update(configure_trainable_layers(model))
    expected_names = config["trainable_names"]
    LOGGER.info("Bloques decoder: %s; parámetros entrenables: %s; memoria estática estimada: %.2f GiB",
                config["decoder_layer_indices"], f"{config['trainable_parameters']:,}", config["estimated_static_gib"])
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

    validation_history = []

    class HistoryCallback(TrainerCallback):
        def on_log(self, args, state, control, logs=None, **kwargs):
            if not state.is_world_process_zero or not logs:
                return
            event = {"timestamp_utc": utc_now(), "step": state.global_step, "epoch": state.epoch, **logs}
            with (run_dir / "history.jsonl").open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, allow_nan=False, default=json_default) + "\n")
            LOGGER.info("Métricas: %s", json.dumps(event, default=json_default))

        def on_evaluate(self, args, state, control, metrics=None, **kwargs):
            if not state.is_world_process_zero:
                return
            score = float(metrics["eval_balanced_accuracy"])
            if not math.isfinite(score):
                raise FloatingPointError("Balanced accuracy de validación no es finito")
            validation_history.append({
                "epoch": state.epoch, "step": state.global_step,
                "balanced_accuracy": score, "timestamp_utc": utc_now(),
            })
            # Persistir al terminar cada evaluación, aunque el entrenamiento
            # se interrumpa más tarde. predict() no dispara on_evaluate.
            write_json(run_dir / "validation_history.json", validation_history)
            output = run_dir / "validation_history.csv"
            temporary = output.with_suffix(".csv.tmp")
            with temporary.open("w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(validation_history[0]))
                writer.writeheader()
                writer.writerows(validation_history)
            temporary.replace(output)
            LOGGER.info("Época %s: balanced accuracy de validación %.6f", state.epoch, score)

    class ScopeCallback(TrainerCallback):
        """Auditar el primer backward real y comprobar las actualizaciones."""

        def __init__(self):
            self.checked = False
            self.before = {}

        def on_train_begin(self, args, state, control, model=None, **kwargs):
            assert_trainable_scope(model, expected_names)
            optimizer_ids = {id(p) for group in kwargs["optimizer"].param_groups for p in group["params"]}
            wanted = {id(p) for p in model.parameters() if p.requires_grad}
            if optimizer_ids != wanted:
                raise RuntimeError("El optimizador no coincide con los parámetros seleccionados")

        def on_pre_optimizer_step(self, args, state, control, model=None, **kwargs):
            if self.checked:
                return
            groups = gradient_audit(model, expected_names)
            # Muestras de los pesos con mayor gradiente: evita copiar todos los pesos a CPU.
            for name, p in model.named_parameters():
                if p.requires_grad:
                    flat = p.detach().view(-1)
                    indices = p.grad.detach().view(-1).abs().topk(min(32, p.numel())).indices
                    self.before[name] = (indices, flat[indices].clone())
            self.audit = {"gradient_norm_sums": groups, "checked_at_step": state.global_step}

        def on_optimizer_step(self, args, state, control, model=None, **kwargs):
            if self.checked:
                return
            changed = set()
            for name, p in model.named_parameters():
                if name in self.before:
                    indices, before = self.before[name]
                    if not torch.equal(p.detach().view(-1)[indices], before):
                        changed.add(".".join(name.split(".")[:3]) if name.startswith("model.layers.") else "score")
            # El warmup puede producir un primer paso con LR=0; auditar el siguiente.
            if not changed:
                if any(group["lr"] > 0 for group in kwargs["optimizer"].param_groups):
                    raise RuntimeError("El optimizador no actualizó ningún peso")
                self.before.clear()
                return
            if changed != set(self.audit["gradient_norm_sums"]):
                raise RuntimeError("No se actualizaron los ocho bloques y la cabeza de clasificación")
            self.audit["updated_groups"] = sorted(changed)
            write_json(run_dir / "gradient_audit.json", self.audit)
            LOGGER.info("Backward y actualización verificados: %s", sorted(changed))
            self.checked = True
            self.before.clear()

    smoke = args.command == "smoke"

    training_args = TrainingArguments(
        output_dir=str(run_dir), num_train_epochs=args.epochs,
        max_steps=args.steps if smoke else -1,
        learning_rate=args.learning_rate, weight_decay=args.weight_decay,
        warmup_ratio=0.0 if smoke else args.warmup_ratio, lr_scheduler_type="cosine",
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=1 if smoke else args.gradient_accumulation,
        gradient_checkpointing=False,
        eval_strategy="no" if smoke else "epoch", save_strategy="no",
        logging_steps=1 if smoke else args.logging_steps, logging_first_step=True,
        logging_nan_inf_filter=False, disable_tqdm=True,
        load_best_model_at_end=False,
        max_grad_norm=1.0, fp16=False, bf16=True,
        optim="adamw_torch", dataloader_num_workers=0, dataloader_pin_memory=True,
        remove_unused_columns=False, label_names=["labels"], report_to="none",
        seed=args.seed, data_seed=args.seed,
    )
    scope_callback = ScopeCallback()
    callbacks = [HistoryCallback(), scope_callback]
    # foreach=False limita temporales del optimizador; solo recibe pesos abiertos.
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=args.learning_rate, weight_decay=args.weight_decay, foreach=False,
    )
    trainer = Trainer(
        model=model, args=training_args, train_dataset=train_dataset, eval_dataset=val_dataset,
        data_collator=DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8, return_tensors="pt"),
        processing_class=tokenizer, compute_metrics=compute_metrics, callbacks=callbacks,
        optimizers=(optimizer, None),
    )
    trainer.model_accepts_loss_kwargs = False
    result = trainer.train()
    if trainer.state.global_step < 1:
        raise RuntimeError("No se ha completado ningún paso de entrenamiento")
    if not scope_callback.checked:
        raise RuntimeError("No se ha verificado una actualización real con gradientes válidos")
    assert_trainable_scope(model, expected_names)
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
    model_dir = None
    if not smoke:
        model_dir = run_dir / "model"
        trainer.model.save_pretrained(model_dir, safe_serialization=True, max_shard_size="4GB")
        tokenizer.save_pretrained(model_dir)
        write_json(model_dir / "attribution_config.json", {
            "schema_version": 1, "trained": True, "base_model_id": args.model_id,
            "base_model_revision": resolved_revision, "classes": bundle.classes,
            "max_length": args.max_length, "task": "single_label_classification",
            "preserve_case": True, "preserve_punctuation": True,
            "data_sha256": bundle.hashes, "group_column": "prompt_id",
            "base_weights_dtype": str(dtype).removeprefix("torch."),
            "trainable_weights_dtype": "float32",
            "decoder_layer_indices": config["decoder_layer_indices"],
            "trainable_names": expected_names,
            "method": TRAINING_METHOD,
            "training": config["training"], "validation_metrics": validation.metrics,
            "model_selection": "last_epoch", "completed_epochs": trainer.state.epoch,
            "package_versions": config["package_versions"],
        })
        LOGGER.info("Modelo completo y tokenizador guardados en %s", model_dir)
    return {
        "model_id": args.model_id, "base_model_revision": resolved_revision,
        "train_rows_used": len(train_rows), "validation_rows_used": len(val_rows),
        "train_metrics": result.metrics, "validation_metrics": validation.metrics,
        "checkpoints_saved": False,
        "model_selection": "last_epoch", "completed_epochs": trainer.state.epoch,
        "model_dir": str(model_dir) if model_dir else None,
        "smoke_only": smoke,
    }


def restore_trainable_weights(model, model_dir, expected_names):
    """Restaurar los FP32 originales después de cargar el cuerpo en BF16."""
    from safetensors import safe_open
    import torch

    model_dir = Path(model_dir)
    index = model_dir / "model.safetensors.index.json"
    if index.is_file():
        weight_map = json.loads(index.read_text(encoding="utf-8"))["weight_map"]
    else:
        weight_map = {name: "model.safetensors" for name in expected_names}
    parameters = dict(model.named_parameters())
    by_shard = {}
    for name in expected_names:
        filename = weight_map[name]
        if Path(filename).name != filename:
            raise ValueError("Ruta de shard no válida")
        by_shard.setdefault(filename, []).append(name)
    with torch.no_grad():
        for filename, names in by_shard.items():
            with safe_open(model_dir / filename, framework="pt", device="cpu") as handle:
                for name in names:
                    tensor = handle.get_tensor(name)
                    if tensor.dtype != torch.float32:
                        raise ValueError(f"Se esperaba un peso entrenado FP32: {name}")
                    parameters[name].copy_(tensor)


def run_prediction(args, run_dir):
    if args.text is not None:
        if not args.text.strip():
            raise ValueError("El texto de entrada está vacío")
        rows = [{"id": "input", "text": args.text}]
    else:
        rows = read_csv(args.input, labelled=False)
    metadata = json.loads((args.model_dir / "attribution_config.json").read_text(encoding="utf-8"))
    classes = metadata["classes"]
    if metadata.get("trained") is not True or len(classes) != 18 or len(set(classes)) != 18:
        raise ValueError("Se necesita un modelo entrenado con 18 etiquetas")
    if metadata.get("method") != TRAINING_METHOD:
        raise ValueError("El modelo no procede de este paquete de entrenamiento directo")

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    dtype = require_cuda(torch)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir, local_files_only=True, trust_remote_code=False)
    tokenizer.padding_side, tokenizer.truncation_side = "right", "right"
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_dir,
        num_labels=18, id2label=dict(enumerate(classes)),
        label2id={label: index for index, label in enumerate(classes)},
        problem_type="single_label_classification", dtype=dtype, attn_implementation="sdpa",
        use_safetensors=True, local_files_only=True, trust_remote_code=False,
        low_cpu_mem_usage=True, device_map={"": 0},
    )
    model.config.pad_token_id, model.config.use_cache = tokenizer.pad_token_id, False
    scope = configure_trainable_layers(model)
    if scope["trainable_names"] != metadata["trainable_names"]:
        raise ValueError("El modelo guardado tiene una selección de pesos distinta")
    restore_trainable_weights(model, args.model_dir, scope["trainable_names"])
    model.requires_grad_(False)
    model.eval()
    predicted = []
    with torch.inference_mode(), torch.autocast(device_type="cuda", dtype=dtype):
        for start in range(0, len(rows), args.batch_size):
            batch = rows[start:start + args.batch_size]
            encoded = tokenizer(
                [row["text"] for row in batch], padding=True, truncation=True,
                max_length=int(metadata["max_length"]), return_tensors="pt",
            )
            encoded = {key: value.to("cuda") for key, value in encoded.items()}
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
    return {"rows": len(rows), "predictions_file": str(output), "model_dir": str(args.model_dir.resolve())}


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
    default_data = ROOT / "data"
    if ROOT.parent.name == "experimentos" and (PROJECT_DATA / "splits").is_dir():
        default_data = PROJECT_DATA
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    check = commands.add_parser("check-data", help="Verificar el reparto y sus hashes, sin GPU ni librerías de LLM")
    check.add_argument("--data-dir", type=Path, default=default_data)
    for command in ("smoke", "train", "predict"):
        sub = commands.add_parser(command, help={
            "smoke": "Probar carga, backward, actualización y evaluación; sin exportación",
            "train": "Entrenar los ocho bloques finales y guardar el modelo de la última época",
            "predict": "Clasificar un texto o un CSV con un modelo entrenado",
        }[command])
        sub.add_argument("--cache-dir", type=Path, default=ROOT / "models/hf_cache")
        sub.add_argument("--output-root", type=Path, default=ROOT / "outputs")
        sub.add_argument("--batch-size", type=positive_int, default=1)
        if command == "predict":
            sub.add_argument("--model-dir", type=Path, required=True)
            inputs = sub.add_mutually_exclusive_group(required=True)
            inputs.add_argument("--text")
            inputs.add_argument("--input", type=Path)
            sub.add_argument("--output", type=Path)
            continue
        sub.add_argument("--data-dir", type=Path, default=default_data)
        sub.add_argument("--model-id", default=DEFAULT_MODEL, choices=(DEFAULT_MODEL,))
        sub.add_argument("--revision", default="main")
        sub.add_argument("--offline", action="store_true")
        sub.add_argument("--max-length", type=positive_int, default=768)
        sub.add_argument("--eval-batch-size", type=positive_int, default=1)
        sub.add_argument("--gradient-accumulation", type=positive_int, default=16)
        sub.add_argument("--epochs", type=positive_int, default=50)
        sub.add_argument("--learning-rate", type=positive_float, default=1e-5)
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
