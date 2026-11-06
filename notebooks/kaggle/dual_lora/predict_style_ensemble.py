"""Offline inference for the style extension; no Kaggle API or submissions."""

import argparse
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

from style_embedding_expert import encode_texts


def normalized(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('Expected finite two-dimensional scores')
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-6)


def safe_path(root, name):
    path = (root / name).resolve()
    if not path.is_relative_to(root) or not path.exists():
        raise ValueError(f'Missing or invalid artifact path: {name}')
    return path


def original_ensemble_scores(root, frame, classes, batch_size):
    code = root / 'code'
    sys.path.insert(0, str(code))
    spec = importlib.util.spec_from_file_location('saved_v3_inference', code / 'predict_ensemble.py')
    helper = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(helper)
    manifest = helper.load_manifest(root)
    if manifest['classes'] != classes:
        raise ValueError('Base ensemble class order does not match')
    scores = np.zeros((len(frame), len(classes)), dtype=np.float64)
    for name, path in manifest['neural_checkpoints'].items():
        matrix = helper.neural_scores(safe_path(root, path), frame, classes,
                                       manifest['max_length'], batch_size)
        scores += manifest['weights'][name] * normalized(matrix)
    classical_names = set(manifest['weights']) - set(manifest['neural_checkpoints'])
    if classical_names:
        from classical_expert import load_bundle, predict_scores
        bundle = load_bundle(safe_path(root, manifest['classical_directory']) / 'classical_model.joblib')
        if bundle['classes'] != classes:
            raise ValueError('Base classical class order does not match')
        matrices = predict_scores(bundle, frame.text.tolist())
        for name in classical_names:
            scores += manifest['weights'][name] * normalized(matrices[name])
    return scores


def predict(root, frame, batch_size=4):
    root = Path(root).resolve()
    manifest = json.loads((root / 'style_ensemble_manifest.json').read_text())
    classes, weights = manifest['classes'], manifest['weights']
    if len(classes) != len(set(classes)) or not weights or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Invalid classes or weights')
    if any(not np.isfinite(value) or value < 0 for value in weights.values()):
        raise ValueError('Weights must be finite and nonnegative')
    if manifest['normalization'] != 'row-wise centered and divided by std + 1e-6':
        raise ValueError('Unsupported normalization')
    frame = frame[['id', 'text']].copy()
    if frame.empty or not frame.id.is_unique or frame.isna().any().any():
        raise ValueError('Expected nonempty inputs with unique IDs')
    if not frame.text.str.strip().ne('').all():
        raise ValueError('Texts must be nonempty')
    combined = np.zeros((len(frame), len(classes)), dtype=np.float64)
    if weights.get('base', 0) > 0:
        base = original_ensemble_scores(safe_path(root, manifest['base_ensemble']),
                                        frame, classes, batch_size)
        combined += weights['base'] * normalized(base)
    for name, weight in weights.items():
        if name == 'base' or weight == 0:
            continue
        embeddings = encode_texts(safe_path(root, manifest['style_models'][name]),
                                   frame.text.tolist(), batch_size=batch_size)
        classifier = joblib.load(safe_path(root, manifest['classifiers'][name]))
        if classifier.classes_.tolist() != classes:
            raise ValueError(f'Style classifier class order mismatch: {name}')
        combined += weight * normalized(classifier.decision_function(embeddings))
    if not np.isfinite(combined).all():
        raise FloatingPointError('Non-finite combined scores')
    return pd.DataFrame({'id': frame.id.to_numpy(), 'model': np.asarray(classes)[combined.argmax(axis=1)]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--artifact-dir', required=True, type=Path)
    parser.add_argument('--input-csv', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--batch-size', type=int, default=4)
    args = parser.parse_args()
    if args.output.resolve() == args.input_csv.resolve():
        raise ValueError('Output cannot overwrite input')
    frame = pd.read_csv(args.input_csv, dtype=str, keep_default_na=False, usecols=['id', 'text'])
    result = predict(args.artifact_dir, frame, args.batch_size)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_parquet(args.output, index=False)
    print(f'Offline predictions saved: {len(result)} rows; no submissions.', flush=True)


if __name__ == '__main__':
    main()
