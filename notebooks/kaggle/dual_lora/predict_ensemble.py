"""Run the saved attribution ensemble offline; never calls Kaggle or submits.

Example:
    python code/predict_ensemble.py --artifact-dir attribution_v2 \
        --input-csv texts.csv --output predictions.parquet

The artifact directory must contain ensemble_manifest.json and the saved final
checkpoints. Keep this file beside train_expert.py and classical_expert.py.
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import gc
import json
import math
import os
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('TOKENIZERS_PARALLELISM', 'false')
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')

import numpy as np
import pandas as pd


NORMALIZATION = 'row-wise centered and divided by std + 1e-6'


def normalize_scores(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('Scores must be a finite two-dimensional array')
    return ((scores - scores.mean(axis=1, keepdims=True))
            / (scores.std(axis=1, keepdims=True) + 1e-6))


def artifact_path(root, relative_path):
    if not isinstance(relative_path, str) or not relative_path:
        raise ValueError('Artifact paths must be nonempty strings')
    path = (root / relative_path).resolve()
    if not path.is_relative_to(root) or not path.exists():
        raise ValueError(f'Missing artifact or path outside artifact directory: {relative_path}')
    return path


def load_manifest(root):
    manifest = json.loads((root / 'ensemble_manifest.json').read_text(encoding='utf-8'))
    classes = manifest['classes']
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(label, str) or not label.strip() for label in classes)
            or len(set(classes)) != len(classes)):
        raise ValueError('Manifest classes must be distinct nonempty strings')
    weights = manifest['weights']
    if (not isinstance(weights, dict) or not weights
            or any(not isinstance(name, str) or not name for name in weights)
            or any(not isinstance(weight, (int, float)) or isinstance(weight, bool)
                   or not math.isfinite(weight) or weight <= 0 for weight in weights.values())
            or not math.isclose(sum(weights.values()), 1, rel_tol=1e-9, abs_tol=1e-9)):
        raise ValueError('Manifest weights must be positive, finite, and sum to one')
    if manifest.get('normalization') != NORMALIZATION:
        raise ValueError('Unsupported score normalization')
    if (not isinstance(manifest['max_length'], int)
            or isinstance(manifest['max_length'], bool) or manifest['max_length'] < 1):
        raise ValueError('Manifest max_length must be a positive integer')
    neural = manifest.get('neural_checkpoints', {})
    if not isinstance(neural, dict) or not set(neural).issubset(weights):
        raise ValueError('Invalid neural checkpoint mapping')
    for path in neural.values():
        artifact_path(root, path)
    if set(weights) - set(neural):
        artifact_path(root, manifest.get('classical_directory'))
    return manifest


def neural_scores(checkpoint, frame, classes, max_length, batch_size):
    import torch
    from torch.utils.data import DataLoader
    from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer
    from train_expert import Collator, TextDataset

    metadata = json.loads((checkpoint / 'attribution_metadata.json').read_text(encoding='utf-8'))
    if metadata['classes'] != classes or metadata['max_length'] != max_length:
        raise ValueError(f'Checkpoint classes or token length disagree with manifest: {checkpoint}')
    if metadata.get('method') != 'full':
        raise ValueError('This loader expects complete sequence-classification checkpoints')
    config = AutoConfig.from_pretrained(checkpoint, local_files_only=True, trust_remote_code=False)
    if [config.id2label[index] for index in range(config.num_labels)] != classes:
        raise ValueError(f'Checkpoint label mapping disagrees with manifest: {checkpoint}')
    if config.model_type == 'modernbert':
        config.reference_compile = False
    tokenizer = AutoTokenizer.from_pretrained(checkpoint, local_files_only=True,
                                               trust_remote_code=False, use_fast=True)
    if not tokenizer.is_fast:
        raise ValueError('A saved fast tokenizer is required')
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint, config=config, local_files_only=True, trust_remote_code=False,
        attn_implementation='sdpa', use_safetensors=True,
    )
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32
    if device.type == 'cuda':
        dtype = (torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8
                 and torch.cuda.is_bf16_supported() else torch.float16)
    print(f'Loading {checkpoint.name}: device={device}, precision={dtype}', flush=True)
    model.to(device).eval()
    loader = DataLoader(TextDataset(frame, tokenizer, max_length), batch_size=batch_size,
                        shuffle=False, num_workers=0, collate_fn=Collator(tokenizer),
                        pin_memory=device.type == 'cuda')
    arrays = []
    try:
        with torch.inference_mode():
            for batch in loader:
                batch = {key: value.to(device, non_blocking=device.type == 'cuda')
                         for key, value in batch.items()}
                context = torch.autocast('cuda', dtype=dtype) if device.type == 'cuda' else nullcontext()
                with context:
                    logits = model(**batch).logits
                if not torch.isfinite(logits).all():
                    raise FloatingPointError(f'Non-finite logits from {checkpoint}')
                arrays.append(logits.float().cpu().numpy())
        result = np.concatenate(arrays, axis=0)
        if result.shape != (len(frame), len(classes)):
            raise ValueError(f'Unexpected neural score shape: {result.shape}')
        return result
    finally:
        del model, loader
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def predict(root, frame, batch_size=8):
    root = Path(root).resolve()
    manifest = load_manifest(root)
    classes = manifest['classes']
    weights = manifest['weights']
    if frame.empty:
        return pd.DataFrame({'id': pd.Series(dtype=str), 'model': pd.Series(dtype=str)})
    if not {'id', 'text'}.issubset(frame.columns):
        raise ValueError('Inference input requires id and text columns')
    # Explicitly discard all other columns; labels and prompt IDs are never inputs.
    frame = frame[['id', 'text']].copy()
    if (not frame.id.is_unique or frame.id.isna().any() or frame.text.isna().any()
            or frame.id.map(lambda value: not isinstance(value, str) or not value.strip()).any()
            or frame.text.map(lambda value: not isinstance(value, str) or not value.strip()).any()):
        raise ValueError('Input must contain unique nonempty string IDs and nonempty text')
    if not isinstance(batch_size, int) or isinstance(batch_size, bool) or batch_size < 1:
        raise ValueError('batch_size must be a positive integer')
    combined = np.zeros((len(frame), len(classes)), dtype=np.float64)
    neural = manifest['neural_checkpoints']
    for name, relative_path in neural.items():
        scores = neural_scores(artifact_path(root, relative_path), frame, classes,
                               manifest['max_length'], batch_size)
        combined += weights[name] * normalize_scores(scores)
    classical_names = set(weights) - set(neural)
    if classical_names:
        from classical_expert import load_bundle, predict_scores
        directory = artifact_path(root, manifest['classical_directory'])
        bundle = load_bundle(directory / 'classical_model.joblib')
        if bundle['classes'] != classes:
            raise ValueError('Classical model class order disagrees with ensemble manifest')
        component_scores = predict_scores(bundle, frame.text.tolist())
        if not classical_names.issubset(component_scores):
            raise ValueError(f'Missing classical components: {classical_names - set(component_scores)}')
        for name in classical_names:
            if component_scores[name].shape != combined.shape:
                raise ValueError(f'Unexpected score shape for {name}')
            combined += weights[name] * normalize_scores(component_scores[name])
    if not np.isfinite(combined).all():
        raise FloatingPointError('Non-finite ensemble scores')
    prediction = np.asarray(classes)[combined.argmax(axis=1)]
    return pd.DataFrame({'id': frame.id.to_numpy(), 'model': prediction})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-dir', type=Path, required=True)
    parser.add_argument('--input-csv', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.output.resolve() == args.input_csv.resolve():
        raise ValueError('Output must not overwrite the input CSV')
    frame = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False, usecols=['id', 'text'])
    result = predict(args.artifact_dir, frame, batch_size=args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f'Saved {len(result)} predictions to {args.output}; no submission performed.', flush=True)


if __name__ == '__main__':
    main()
