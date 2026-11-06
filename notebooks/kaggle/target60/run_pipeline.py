"""Offline training and full inference; deliberately contains no submission API."""
from __future__ import annotations

import argparse
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from scipy.special import softmax

from train_svc import LABELS, predict, sha256


def exact_file(root, filename):
    hits = list(root.rglob(filename))
    if len(hits) != 1:
        raise RuntimeError(f'Expected exactly one {filename}, found {hits}')
    return hits[0]


def official_directory(root):
    candidates = [root / 'competitions/name-that-llm', root / 'name-that-llm']
    hits = [p for p in candidates if (p / 'train.csv').is_file() and (p / 'test.csv').is_file()]
    if len(hits) != 1:
        raise RuntimeError(f'Official competition dataset not found unambiguously: {hits}')
    return hits[0]


def balanced_probabilities(P, iterations=300):
    """Inherited Sinkhorn heuristic; never a claim about hidden true labels."""
    P = np.asarray(P, dtype=np.float64)
    assert np.isfinite(P).all() and np.all(P > 0)
    factors = np.ones(P.shape[1])
    target = np.full(P.shape[1], len(P) / P.shape[1])
    for _ in range(iterations):
        result = P * factors
        result /= result.sum(axis=1, keepdims=True)
        factors *= target / result.sum(axis=0)
    result = P * factors
    result /= result.sum(axis=1, keepdims=True)
    assert np.isfinite(result).all()
    return result


def checked_scores(path, ids, field):
    with np.load(path, allow_pickle=False) as data:
        if data['ids'].tolist() != ids:
            raise ValueError(f'Row order mismatch: {path}')
        labels = data['labels'].tolist()
        if len(labels) != len(LABELS) or set(labels) != set(LABELS):
            raise ValueError(f'Class mismatch: {path}')
        scores = data[field][:, [labels.index(label) for label in LABELS]]
    if scores.shape != (len(ids), len(LABELS)) or not np.isfinite(scores).all():
        raise ValueError(f'Invalid scores: {path}')
    return scores.astype(np.float64)


def restore_svc(source, destination, train_csv, test_csv, pool):
    """Restore our own completed fit only when training data and model hashes match."""
    import joblib
    original = json.loads((source / 'svc_report.json').read_text())
    assert original['status'] == 'completed' and original['reload_verified']
    assert original['train_sha256'] == sha256(train_csv), 'Training data changed'
    assert original['pool_sha256'] == sha256(pool), 'Public training corpus changed'
    assert original['saved_model_sha256'] == sha256(source / 'svc_model.joblib')
    assert original['classes'] == LABELS
    destination.mkdir(parents=True, exist_ok=True)
    for name in ['svc_model.joblib', 'svc_report.json', 'svc_validation.npz', 'svc_validation_split.csv']:
        shutil.copy2(source / name, destination / name)
    model = joblib.load(destination / 'svc_model.joblib')
    assert model['labels'] == LABELS
    test = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
    scores = predict(model, test.text.tolist())
    np.savez_compressed(destination / 'svc_test_logits.npz', logits=scores,
                        labels=np.array(LABELS), ids=test.id.to_numpy(dtype=str))
    original.update(reused_from='kai0806dr/name-that-llm-target60-private-ensemble/1',
                    fitted_in_this_version=False, test_rows=len(test),
                    current_test_sha256=sha256(test_csv))
    (destination / 'svc_report.json').write_text(json.dumps(original, indent=2) + '\n')
    print('SVC_RESTORED: verified trained model, data hashes, and new predictions', flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input-dir', default='/kaggle/input')
    parser.add_argument('--output-dir', default='/kaggle/working/target60')
    parser.add_argument('--validate-svc', action='store_true')
    parser.add_argument('--resume-root', type=Path)
    args = parser.parse_args()
    start = time.time()
    root, out = Path(args.input_dir), Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).parent
    official = official_directory(root)
    train, test = official / 'train.csv', official / 'test.csv'
    pool = exact_file(root, 'pool_v4.parquet')
    command = [sys.executable, '-u', str(code / 'train_svc.py'), '--train-csv', str(train),
               '--test-csv', str(test), '--pool-parquet', str(pool), '--output-dir', str(out / 'svc')]
    if args.validate_svc:
        command.append('--validate')
    neural_command = [sys.executable, '-u', str(code / 'neural_inference.py'), '--input-dir', str(root),
                      '--texts-csv', str(test), '--output-dir', str(out / 'neural')]
    if args.resume_root is None:
        subprocess.run(command, check=True)
    else:
        source_svc = args.resume_root / 'svc' if (args.resume_root / 'svc').is_dir() else args.resume_root
        source_neural = args.resume_root / 'neural' if (args.resume_root / 'neural').is_dir() else args.resume_root
        restore_svc(source_svc, out / 'svc', train, test, pool)
        (out / 'neural').mkdir(parents=True, exist_ok=True)
        resume_manifest = json.loads((code / 'resume_manifest.json').read_text())
        for name in resume_manifest['members']:
            shutil.copy2(source_neural / f'{name}.npz', out / 'neural' / f'{name}.npz')
        shutil.copy2(code / 'resume_manifest.json', out / 'neural/resume_manifest.json')
        neural_command += ['--resume-dir', str(out / 'neural')]
    subprocess.run(neural_command, check=True)
    data = pd.read_csv(test, dtype=str, keep_default_na=False)
    ids = data.id.tolist()
    scores = checked_scores(out / 'svc/svc_test_logits.npz', ids, 'logits')
    neural = checked_scores(out / 'neural/neural_scores.npz', ids, 'log_scores')
    # Match the public recipe's clipped log probabilities, rather than raw margins.
    joint = np.log(np.clip(softmax(scores, axis=1), 1e-9, 1)) + neural
    raw = softmax(joint, axis=1)
    P = balanced_probabilities(raw) if len(data) >= 50 else raw
    result = pd.DataFrame({'id': ids, 'model': np.array(LABELS)[P.argmax(axis=1)]})
    assert result.id.is_unique and result.model.isin(LABELS).all() and len(result) == len(data)
    # An output file is not a competition submission. No Kaggle API is invoked.
    result.to_parquet(out / 'predictions.parquet', index=False)
    np.savez_compressed(out / 'ensemble_probabilities.npz', ids=np.array(ids),
                        labels=np.array(LABELS), probabilities=P, raw_probabilities=raw)
    svc_report = json.loads((out / 'svc/svc_report.json').read_text())
    neural_report = json.loads((out / 'neural/neural_report.json').read_text())
    manifest = {
        'status': 'completed', 'competition': 'name-that-llm', 'visibility': 'private',
        'training': {'new_component': 'four-view TF-IDF + LinearSVC',
                     'fitted_in_this_version': args.resume_root is None,
                     'fitted_in_private_notebook_version': 1,
                     'official_rows': svc_report['official_rows'],
                     'public_pool_rows': svc_report['public_rows'],
                     'neural_components': 'reused public competition-trained checkpoints; not retrained here'},
        'recipe': 'mrpicklerick/ntl-0-627-encoder-ratio-6-to-1',
        'reference_public_score': .627, 'reference_score_is_ours': False,
        'our_public_score': None, 'our_full_ensemble_validation': None,
        'target_balanced_accuracy': .60, 'target_verified': False,
        'score_limitation': 'Neural checkpoints saw all official training labels. No independent ensemble validation is claimed. Hidden score requires an authorized competition submission.',
        'weights': {'svc': 1., 'lora_qwen3_14b': .4, 'lora_qwen25_14b': .2,
                    'deberta': .25, 'modernbert': .30, 'desklib': .05,
                    'qwen3_centered': .1, 'qwen25_centered': .1},
        'all_neural_members_required': True, 'full_inference_on_visible_sample': True,
        'rows': len(data), 'classes': LABELS,
        'sinkhorn_applied': len(data) >= 50,
        'sinkhorn_assumption': 'Equal aggregate model probabilities, inherited from public recipe; hidden label balance is unknown.',
        'typography_guards': False, 'svc': svc_report, 'neural': neural_report,
        'sources': {'competition': 'name-that-llm',
                    'datasets': ['nishantdahal/ntl-handwriting-blend', 'nuridudak/ntl-two-stage-encoders',
                                 'kai0806dr/name-that-llm-target60-trained-artifacts'],
                    'models': ['qwen-lm/qwen-3/Transformers/14b-base/1', 'qwen-lm/qwen2.5/Transformers/14b/1']},
        'code_sha256': {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(code.glob('*.py'))},
        'environment': {p: metadata.version(p) for p in ['torch', 'transformers', 'numpy', 'scipy', 'scikit-learn', 'joblib']},
        'competition_submission_performed': False, 'seconds': time.time() - start,
    }
    (out / 'run_summary.json').write_text(json.dumps(manifest, indent=2) + '\n')
    print('ENSEMBLE_COMPLETE', json.dumps({k: manifest[k] for k in
          ['status', 'rows', 'reference_public_score', 'our_public_score', 'target_verified',
           'competition_submission_performed', 'seconds']}), flush=True)
    print(result.to_string(index=False), flush=True)


if __name__ == '__main__':
    main()
