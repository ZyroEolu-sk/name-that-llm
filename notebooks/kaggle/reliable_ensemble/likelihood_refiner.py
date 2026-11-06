"""Budgeted likelihood evidence for the user's private attribution ensemble.

This module owns selection, alignment, verification and scheduling. The source
conditioned model itself is loaded from Joseph Adamski's explicitly licensed,
hash-pinned Kaggle package; its implementation is not copied into this notebook.
Unprocessed rows retain their input probabilities and have processed_mask=False.
This worker does not blend predictions, train a model or make a submission.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"

import numpy as np
import pandas as pd


SOURCE = "josephadamski91/ntl-atlas-qwen3-8b-v1"
BUNDLE_SHA256 = "48f8d7e82bf0b12f9414a314f695216e31b5f4854b5091248d1015b98d9743de"
ADAPTER_SHA256 = "29e9b32e09679ae4e3b2cdf0729c7011ecee730fdb0f20982593af0b40806106"
MODEL_CODE_SHA256 = "3fb9394bf8f8535523ba6da4b66b2d24c3fa80a37767219b076422c3adc226fb"
MARGIN_LIMIT = 0.4
SAVE_RESERVE_SECONDS = 30.0


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def checked_hash(path: Path, expected: str) -> str:
    actual = sha256(path)
    if actual != expected:
        raise ValueError(f"SHA256 mismatch for {path}: {actual}")
    return actual


def find_bundle(root: Path):
    hits = sorted({p.resolve() for p in root.rglob("atlas_bundle.json")})
    if len(hits) != 1:
        raise ValueError(f"Expected one ATLAS bundle, found {hits}")
    path = hits[0]
    checked_hash(path, BUNDLE_SHA256)
    bundle = json.loads(path.read_text())
    cfg = bundle["training_config"]
    if (cfg["base_model"] != "Qwen/Qwen3-8B-Base" or cfg["rank"] != 16
            or cfg["alpha"] != 32 or cfg["max_length"] != 512
            or cfg["prod_temperatures"] != [1.0, 2.0, 4.0, 8.0]):
        raise ValueError("The attached ATLAS model differs from the reviewed configuration")
    if (bundle["files"]["adapters.safetensors"] != ADAPTER_SHA256
            or bundle["files"]["ntl_atlas/model.py"] != MODEL_CODE_SHA256):
        raise ValueError("Pinned ATLAS artifact identities differ")
    checked_hash(path.parent / "adapters.safetensors", ADAPTER_SHA256)
    checked_hash(path.parent / "ntl_atlas/model.py", MODEL_CODE_SHA256)
    checked_hash(path.parent / "checkpoint.json", bundle["files"]["checkpoint.json"])
    return path.parent, bundle


def find_base(root: Path) -> Path:
    candidates = []
    for path in root.rglob("config.json"):
        try:
            cfg = json.loads(path.read_text())
        except (ValueError, OSError):
            continue
        if (cfg.get("model_type") == "qwen3" and cfg.get("hidden_size") == 4096
                and cfg.get("num_hidden_layers") == 36):
            candidates.append(path.parent.resolve())
    preferred = [p for p in candidates if "8b-base" in str(p).lower()]
    candidates = sorted(set(preferred or candidates))
    if len(candidates) != 1:
        raise ValueError(f"Cannot identify a unique Qwen3-8B-Base: {candidates}")
    return candidates[0]


def read_inputs(texts_csv: Path, probabilities_file: Path):
    rows = pd.read_csv(texts_csv, dtype=str, keep_default_na=False)
    if not {"id", "text"}.issubset(rows.columns) or not rows.id.is_unique:
        raise ValueError("Text rows need unique IDs and text")
    with np.load(probabilities_file, allow_pickle=False) as archive:
        ids = archive["ids"].astype(str)
        labels = archive["labels"].astype(str)
        probabilities = np.asarray(archive["probabilities"], dtype=np.float64)
    if not np.array_equal(ids, rows.id.to_numpy(dtype=str)):
        raise ValueError("Base probabilities must match the current text rows in order")
    if len(labels) != 18 or len(set(labels)) != 18:
        raise ValueError("Expected 18 distinct model labels")
    if (probabilities.shape != (len(rows), 18) or not np.isfinite(probabilities).all()
            or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid base probabilities")
    return rows, ids, labels, probabilities


def save_outputs(out: Path, ids, labels, probabilities, processed, candidates, report):
    if (not np.isfinite(probabilities).all() or np.any(probabilities < 0)
            or not np.allclose(probabilities.sum(axis=1), 1, atol=1e-5)):
        raise ValueError("Invalid likelihood worker output")
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out / "atlas_probabilities.npz", ids=ids, labels=labels,
                        probabilities=probabilities, processed_mask=processed,
                        candidate_mask=candidates)
    (out / "atlas_report.json").write_text(json.dumps(report, indent=2) + "\n")
    print("LIKELIHOOD_COMPLETE", json.dumps(report), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=Path("/kaggle/input"))
    parser.add_argument("--texts-csv", type=Path, required=True)
    parser.add_argument("--base-probabilities", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--margin", type=float, default=MARGIN_LIMIT)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--source-chunk", type=int, default=2)
    parser.add_argument("--budget-seconds", type=float, required=True,
                        help="Remaining worker allowance from the parent global budget, at most 8 hours")
    args = parser.parse_args()
    if not Path("/kaggle/input").is_dir():
        raise RuntimeError("This experiment may execute only in Kaggle")
    if not math.isfinite(args.budget_seconds) or not 0 <= args.budget_seconds <= 8 * 3600:
        parser.error("budget-seconds must be finite and between zero and 28800")
    if not math.isfinite(args.margin) or not 0 < args.margin <= 1:
        parser.error("margin must be finite and in (0, 1]")
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    if not 1 <= args.source_chunk <= 18:
        parser.error("source-chunk must be between 1 and 18")
    start = time.monotonic()
    deadline = start + args.budget_seconds
    rows, ids, labels, base = read_inputs(args.texts_csv, args.base_probabilities)
    largest = np.partition(base, -2, axis=1)[:, -2:]
    margin = largest.max(axis=1) - largest.min(axis=1)
    candidates = np.ones(len(rows), dtype=bool) if len(rows) == 3 else margin < args.margin
    candidate_ids = np.flatnonzero(candidates)
    order = candidate_ids[np.argsort(margin[candidate_ids], kind="stable")]
    probabilities = base.copy()
    processed = np.zeros(len(rows), dtype=bool)
    report = {
        "source": SOURCE, "adapter_license": "CC-BY-SA-4.0", "source_code_license": "Apache-2.0",
        "base_model": "qwen-lm/qwen-3/Transformers/8b-base/1",
        "rows": len(rows), "candidate_rows": len(order), "margin_limit": args.margin,
        "visible_three_row_override": len(rows) == 3, "processed_rows": 0,
        "candidate_coverage": 0.0, "total_coverage": 0.0, "budget_seconds": args.budget_seconds,
        "input_sha256": sha256(args.texts_csv), "base_probabilities_sha256": sha256(args.base_probabilities),
        "bundle_sha256": BUNDLE_SHA256, "adapter_sha256": ADAPTER_SHA256,
        "model_code_sha256": MODEL_CODE_SHA256, "labels": labels.tolist(),
        "max_length": 512, "batch_size": args.batch_size,
        "source_chunk": args.source_chunk, "oom_retries": 0,
        "training_scope": "Public adapter fitted on all official rows; no independent OOF validation",
        "unprocessed_policy": "Input probabilities retained; processed_mask marks actual likelihood evidence",
        "stop_reason": "all_candidates_processed", "model_loaded": False, "artifacts_verified": False,
    }
    if len(order) == 0:
        report["stop_reason"] = "no_low_margin_candidates"
    elif deadline - time.monotonic() <= SAVE_RESERVE_SECONDS:
        report["stop_reason"] = "budget_exhausted_before_load"
        print("LIKELIHOOD_BUDGET: no allowance remains for model loading", flush=True)
    else:
        import torch
        from safetensors.torch import load_file

        if torch.cuda.device_count() < 2:
            raise RuntimeError("Likelihood refinement requires two T4-class GPUs")
        bundle_dir, bundle = find_bundle(args.input_dir)
        report["artifacts_verified"] = True
        if set(bundle["labels"]) != set(labels) or len(bundle["labels"]) != len(labels):
            raise ValueError("ATLAS and base model labels differ")
        column_order = [bundle["labels"].index(label) for label in labels]
        base_dir = find_base(args.input_dir)
        report["base_path"] = str(base_dir)
        # Execute only the one reviewed, pinned implementation; no remote-code loading.
        module_name = "verified_atlas_component"
        spec = importlib.util.spec_from_file_location(module_name, bundle_dir / "ntl_atlas/model.py")
        if spec is None or spec.loader is None:
            raise RuntimeError("Cannot load verified ATLAS implementation")
        module = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = module
        spec.loader.exec_module(module)
        torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction = False
        print("LIKELIHOOD_LOAD", str(base_dir), "candidates", len(order), flush=True)
        with torch.no_grad():
            model, tokenizer = module.load_model(str(base_dir), bundle["labels"],
                                                  bundle["training_config"], device="auto")
            state = load_file(str(bundle_dir / "adapters.safetensors"), device="cpu")
            model.load_trainable(state)
            del state
        model.eval()
        report["model_loaded"] = True
        report["load_seconds"] = time.monotonic() - start
        tokenizer.padding_side = "right"
        tokens = tokenizer(rows.text.tolist(), truncation=True, max_length=512)["input_ids"]
        if any(len(tokens[i]) < 2 for i in order):
            raise ValueError("Likelihood candidates need at least two tokens")
        report["candidate_token_count"] = int(sum(len(tokens[i]) - 1 for i in order))
        device = model.device
        batch_seconds = []
        for gpu in range(torch.cuda.device_count()):
            torch.cuda.reset_peak_memory_stats(gpu)

        def score(index, chunk):
            pack = tokenizer.pad({"input_ids": [tokens[i] for i in index]}, padding=True,
                                 return_tensors="pt").to(device)
            with torch.inference_mode():
                result, _ = model.score(pack["input_ids"], pack["attention_mask"], source_chunk=chunk)
            values = result.float().cpu().numpy()[:, column_order].astype(np.float64)
            if (values.shape != (len(index), 18) or not np.isfinite(values).all()
                    or np.any(values < 0) or not np.allclose(values.sum(axis=1), 1, atol=1e-5)):
                raise ValueError("ATLAS returned invalid or unnormalized probabilities")
            return values

        for offset in range(0, len(order), args.batch_size):
            estimated_batch = max(batch_seconds[-4:], default=0.0)
            remaining = deadline - time.monotonic()
            if remaining <= SAVE_RESERVE_SECONDS + 1.5 * estimated_batch:
                report["stop_reason"] = "budget_exhausted"
                print("LIKELIHOOD_BUDGET", "processed", int(processed.sum()), "candidates", len(order),
                      "remaining_seconds", round(remaining, 2), flush=True)
                break
            index = order[offset:offset + args.batch_size]
            batch_start = time.monotonic()
            values = None
            try:
                values = score(index, args.source_chunk)
            except torch.cuda.OutOfMemoryError:
                report["oom_retries"] += 1
            if values is None:
                # Leave the except block before collection so its traceback no
                # longer retains the failed forward's activation tensors.
                gc.collect()
                torch.cuda.empty_cache()
                print("LIKELIHOOD_OOM_RETRY", index.tolist(), "batch=1 source_chunk=1", flush=True)
                # A singleton OOM is fatal; never silently omit a difficult row.
                values = np.concatenate([score([int(i)], 1) for i in index], axis=0)
            probabilities[index] = values
            processed[index] = True
            batch_seconds.append(time.monotonic() - batch_start)
            if offset % 20 == 0:
                print("LIKELIHOOD_PROGRESS", int(processed.sum()), "/", len(order),
                      "seconds", round(time.monotonic() - start, 2), flush=True)
        report["batch_seconds_mean"] = float(np.mean(batch_seconds)) if batch_seconds else 0.0
        report["batch_seconds_max"] = max(batch_seconds, default=0.0)
        report["batch_seconds_total"] = float(sum(batch_seconds))
        report["batch_count"] = len(batch_seconds)
        report["gpu_peak_allocated_bytes"] = [torch.cuda.max_memory_allocated(gpu)
                                               for gpu in range(torch.cuda.device_count())]
        report["gpu_peak_reserved_bytes"] = [torch.cuda.max_memory_reserved(gpu)
                                              for gpu in range(torch.cuda.device_count())]
        report["gpu_total_bytes"] = [torch.cuda.get_device_properties(gpu).total_memory
                                      for gpu in range(torch.cuda.device_count())]
        del model, tokenizer
        gc.collect()
        torch.cuda.empty_cache()
    report["processed_rows"] = int(processed.sum())
    report["candidate_coverage"] = float(processed.sum() / len(order)) if len(order) else 1.0
    report["total_coverage"] = float(processed.mean()) if len(processed) else 1.0
    report["seconds"] = time.monotonic() - start
    save_outputs(args.output_dir, ids, labels, probabilities, processed, candidates, report)


if __name__ == "__main__":
    main()
