"""Verify saved predictions and compare the new low batch with v004 and control."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

from . import ROOT


def paired_difference(valid, before, after):
    b = np.asarray(before) == valid.target.to_numpy()
    a = np.asarray(after) == valid.target.to_numpy()
    groups, names = pd.factorize(valid.prompt_id, sort=True)
    classes, labels = pd.factorize(valid.target, sort=True)
    counts = np.zeros((len(names), len(labels)))
    differences = np.zeros_like(counts)
    np.add.at(counts, (groups, classes), 1)
    np.add.at(differences, (groups, classes), a.astype(float) - b.astype(float))
    draws = np.random.default_rng(42).integers(0, len(names), size=(5000, len(names)))
    deltas = (differences[draws].sum(1) / counts[draws].sum(1)).mean(1)
    return {'delta': float(balanced_accuracy_score(valid.target, after) -
                           balanced_accuracy_score(valid.target, before)),
            'fixed': int((~b & a).sum()), 'broken': int((b & ~a).sum()),
            'paired_prompt_bootstrap_95_interval': np.quantile(deltas, [.025, .975]).tolist()}


def main():
    current = ROOT / 'outputs/augmentation_v005_low/kaggle_results'
    previous = ROOT / 'outputs/augmentation_v004/kaggle_v3_results'
    valid = pd.read_csv(ROOT / 'outputs/augmentation_v005_low/qwen14b_paired/validation.csv')
    predictions, metadata = {}, {}
    for prefix, base in [('previous', previous), ('new', current)]:
        for arm in ['baseline', 'augmented']:
            files = list(base.glob('**/' + arm + '/validation_logits.npz'))
            assert len(files) == 1, files
            path = files[0]
            z = np.load(path)
            assert np.array_equal(z['ids'], valid.id.to_numpy())
            pred = z['labels'][z['logits'].argmax(1)]
            complete = json.loads(path.with_name('complete.json').read_text())
            assert balanced_accuracy_score(valid.target, pred) == complete['balanced_accuracy']
            assert complete['steps'] == 300
            name = prefix + '_' + arm
            predictions[name] = pred
            metadata[name] = json.loads(path.with_name('run.json').read_text())
    for key in ['initial_trainable_sha256', 'script_sha256', 'base_provenance_sha256', 'precision']:
        assert metadata['new_baseline'][key] == metadata['new_augmented'][key], key
    table = []
    for model, group in valid.groupby('target', sort=True):
        indices = group.index.to_numpy()
        row = {'model': model, 'support': len(indices)}
        for name, pred in predictions.items():
            row[name + '_recall'] = float((pred[indices] == model).mean())
        row['low_minus_previous_augmented'] = row['new_augmented_recall'] - row['previous_augmented_recall']
        row['low_minus_new_baseline'] = row['new_augmented_recall'] - row['new_baseline_recall']
        table.append(row)
    report = {'balanced_accuracy': {name: float(balanced_accuracy_score(valid.target, pred))
                                    for name, pred in predictions.items()},
              'low_vs_official_only': paired_difference(valid, predictions['new_baseline'], predictions['new_augmented']),
              'low_vs_previous_augmentation': paired_difference(valid, predictions['previous_augmented'], predictions['new_augmented']),
              'control_drift': paired_difference(valid, predictions['previous_baseline'], predictions['new_baseline']),
              'surrogate_extra_rows': 0,
              'scope': 'Single-seed Qwen3-14B 27-layer component on the same 540 official prompt-held-out samples.',
              'causal_limit': 'Reasoning, newly sampled responses and removal of GPT-5.5 substitute targets change together; not a pure estimate of reasoning alone.',
              'uncertainty': 'Bootstrap conditional on the trained models, not training randomness or hidden-test shift.',
              'per_class': table}
    (current / 'verified_review.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    pd.DataFrame(table).to_csv(current / 'per_class_vs_previous.csv', index=False)
    (ROOT / 'reports/augmentation_v005_low_evaluation.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + '\n')
    print(json.dumps({k: v for k, v in report.items() if k != 'per_class'}, indent=2))


if __name__ == '__main__':
    main()
