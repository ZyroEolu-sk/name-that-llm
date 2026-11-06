"""Offline inference for the fine-tuned style ensemble; never submits."""

import argparse
from contextlib import nullcontext
import gc
import importlib.util
import json
import os
from pathlib import Path
import sys

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ.setdefault('USE_TF', '0')
os.environ.setdefault('USE_FLAX', '0')

import joblib
import numpy as np
import pandas as pd


def normalized(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('Expected finite two-dimensional scores')
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-6)


def path_in(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or not path.exists():
        raise ValueError(f'Missing or invalid artifact: {relative}')
    return path


def base_scores(root, frame, classes, batch_size):
    sys.path.insert(0, str(root / 'code'))
    spec = importlib.util.spec_from_file_location('saved_style_inference', root / 'code/predict_style_ensemble.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    manifest = json.loads((root / 'style_ensemble_manifest.json').read_text())
    if manifest['classes'] != classes:
        raise ValueError('Base style ensemble class order differs')
    scores = np.zeros((len(frame), len(classes)), dtype=np.float64)
    weights = manifest['weights']
    if weights.get('base', 0) > 0:
        original = helper.original_ensemble_scores(path_in(root, manifest['base_ensemble']),
                                                    frame, classes, batch_size)
        scores += weights['base'] * normalized(original)
    for name, weight in weights.items():
        if name == 'base' or not weight:
            continue
        embedding = helper.encode_texts(path_in(root, manifest['style_models'][name]),
                                         frame.text.tolist(), batch_size=batch_size)
        classifier = joblib.load(path_in(root, manifest['classifiers'][name]))
        if classifier.classes_.tolist() != classes:
            raise ValueError('Base style classifier class order differs')
        scores += weight * normalized(classifier.decision_function(embedding))
    return scores


def neural_scores(checkpoint, frame, classes, batch_size):
    import torch
    from train_style_expert import load_style_checkpoint
    model, tokenizer, metadata = load_style_checkpoint(checkpoint)
    if metadata['classes'] != classes:
        raise ValueError('Style checkpoint class order differs')
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    dtype = torch.float32
    if device.type == 'cuda':
        dtype = torch.bfloat16 if torch.cuda.get_device_capability(0)[0] >= 8 else torch.float16
    model.to(device).eval()
    arrays = []
    try:
        with torch.inference_mode():
            for start in range(0, len(frame), batch_size):
                inputs = tokenizer(frame.text.iloc[start:start + batch_size].tolist(),
                                   truncation=True, max_length=metadata['max_length'],
                                   padding=True, pad_to_multiple_of=8, return_tensors='pt')
                inputs = {name: value.to(device) for name, value in inputs.items()}
                context = torch.autocast('cuda', dtype=dtype) if device.type == 'cuda' else nullcontext()
                with context:
                    logits = model(**inputs).logits
                arrays.append(logits.float().cpu().numpy())
        scores = np.concatenate(arrays)
        if scores.shape != (len(frame), len(classes)) or not np.isfinite(scores).all():
            raise ValueError('Invalid style logits')
        return scores
    finally:
        del model
        gc.collect()
        if device.type == 'cuda':
            torch.cuda.empty_cache()


def predict(root, frame, batch_size=8):
    root = Path(root).resolve()
    manifest = json.loads((root / 'finetune_ensemble_manifest.json').read_text())
    classes, weights = manifest['classes'], manifest['weights']
    if not weights or not np.isclose(sum(weights.values()), 1) or any(w <= 0 for w in weights.values()):
        raise ValueError('Invalid ensemble weights')
    if manifest['normalization'] != 'row-wise centered and divided by std + 1e-6':
        raise ValueError('Unexpected normalization')
    frame = frame[['id', 'text']].copy()
    if frame.empty or not frame.id.is_unique or frame.isna().any().any() or not frame.text.str.strip().ne('').all():
        raise ValueError('Expected nonempty texts and unique IDs')
    scores = np.zeros((len(frame), len(classes)), dtype=np.float64)
    if 'base' in weights:
        scores += weights['base'] * normalized(base_scores(path_in(root, manifest['base_ensemble']),
                                                            frame, classes, batch_size))
    for name, path in manifest['neural_checkpoints'].items():
        scores += weights[name] * normalized(neural_scores(path_in(root, path), frame, classes, batch_size))
    return pd.DataFrame({'id': frame.id.to_numpy(), 'model': np.asarray(classes)[scores.argmax(1)]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-dir', required=True, type=Path)
    parser.add_argument('--input-csv', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    if args.output.resolve() == args.input_csv.resolve():
        raise ValueError('Output cannot overwrite input')
    frame = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False, usecols=['id', 'text'])
    result = predict(args.artifact_dir, frame, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f'Offline predictions saved: {len(result)}; no submissions.', flush=True)


if __name__ == '__main__':
    main()
