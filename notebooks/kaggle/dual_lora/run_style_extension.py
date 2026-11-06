"""Frozen style extension of private version 3; no Kaggle API or submission.

Run on Kaggle: python run_style_extension.py [--base-root /mounted/attribution_v2]
Only development selection labels choose classifiers and weights. Historical
holdout labels are evaluated after the selection JSON has been frozen.
"""
from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

for _name in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS'):
    os.environ[_name] = '2'

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits
from style_embedding_expert import SUPPORTED_MODELS


ROOT = Path('/kaggle/working/style_extension')
ENCODERS = {'styledistance': 'StyleDistance/styledistance', 'cisr': 'AnnaWegmann/Style-Embedding'}
CLASSIFIERS = ('logreg_0.1', 'logreg_1', 'linear_svc_0.1', 'linear_svc_1', 'rbf_svc_10')
NORMALIZATION = 'row-wise centered and divided by std + 1e-6'
V3_ACCURACY = 233 / 540
V2_ACCURACY = 186 / 540


def save_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + '\n', encoding='utf-8')


def digest(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def normalized(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('Expected finite two-dimensional scores')
    return (scores - scores.mean(1, keepdims=True)) / (scores.std(1, keepdims=True) + 1e-6)


def combine(scores, weights):
    if not weights or any(weight <= 0 for weight in weights.values()) or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Weights must be positive and sum to one')
    if len({scores[name].shape for name in weights}) != 1:
        raise ValueError('Incompatible score matrices')
    return sum(weight * normalized(scores[name]) for name, weight in weights.items())


def align_by_id(values, source_ids, target_ids):
    source_ids, target_ids = pd.Index(source_ids), pd.Index(target_ids)
    if not source_ids.is_unique or not target_ids.is_unique or len(values) != len(source_ids):
        raise ValueError('Invalid or duplicated IDs in score/embedding alignment')
    positions = source_ids.get_indexer(target_ids)
    if (positions < 0).any():
        raise ValueError('Target IDs missing from extracted features or scores')
    return np.asarray(values)[positions]


def metric_values(labels, scores, classes):
    prediction = np.asarray(classes)[scores.argmax(1)]
    return {'accuracy': float(accuracy_score(labels, prediction)),
            'balanced_accuracy': float(balanced_accuracy_score(labels, prediction))}


def classifier(name):
    if name.startswith('logreg_'):
        estimator = LogisticRegression(C=float(name.split('_')[-1]), max_iter=2000, random_state=42)
    elif name.startswith('linear_svc_'):
        estimator = LinearSVC(C=float(name.split('_')[-1]), dual='auto', max_iter=10000, random_state=42)
    elif name == 'rbf_svc_10':
        estimator = SVC(C=10, gamma='scale')
    else:
        raise ValueError(f'Unknown classifier {name}')
    return make_pipeline(StandardScaler(), estimator)


def decision_scores(model, features, classes):
    order = pd.Index(model.classes_).get_indexer(classes)
    if (order < 0).any() or len(model.classes_) != len(classes):
        raise ValueError('Classifier class mismatch')
    scores = model.decision_function(features)[:, order]
    if not np.isfinite(scores).all():
        raise FloatingPointError('Nonfinite classifier scores')
    return scores


def locate_base(override=None):
    if override:
        base = Path(override).resolve()
        if not (base / 'ensemble_manifest.json').is_file():
            raise FileNotFoundError(f'No base manifest in {base}')
        return base
    paths = sorted(path for path in Path('/kaggle/input').rglob('ensemble_manifest.json')
                   if path.parent.name == 'attribution_v2')
    if len(paths) != 1:
        raise RuntimeError(f'Expected exactly one mounted attribution_v2 manifest, found {paths}')
    return paths[0].parent


def read_data(base, manifest):
    frames = {name: pd.read_csv(base / 'data' / f'{name}.csv', dtype=str, keep_default_na=False)
              for name in ('fit', 'selection', 'development', 'holdout', 'train', 'test')}
    classes = manifest['classes']
    if len(classes) != 18 or len(set(classes)) != 18:
        raise ValueError('Expected the original 18 ordered classes')
    expected_sizes = {'fit': 1727, 'selection': 432, 'development': 2159, 'holdout': 540, 'train': 2699, 'test': 3}
    for name, frame in frames.items():
        required = {'id', 'text'} | ({'model', 'prompt_id'} if name != 'test' else set())
        if not required.issubset(frame.columns) or len(frame) != expected_sizes[name]:
            raise ValueError(f'Unexpected original {name} data shape/schema')
        if not frame.id.is_unique or frame[list(required)].apply(lambda col: col.str.strip().eq('').any()).any():
            raise ValueError(f'Missing values or duplicate IDs in {name}')
        if name != 'test' and set(frame.model) != set(classes):
            raise ValueError(f'Wrong class set in {name}')
        if name != 'test':
            reference = frames['train'].set_index('id').loc[frame.id, ['text', 'model', 'prompt_id']]
            if not np.array_equal(reference.to_numpy(), frame[['text', 'model', 'prompt_id']].to_numpy()):
                raise ValueError(f'{name} rows differ from their original training IDs')
    if 'model' in frames['test'] or set(frames['test'].id) & set(frames['train'].id):
        raise ValueError('Test must be unlabelled and separate from train')
    for first, second in itertools.combinations(('fit', 'selection', 'holdout'), 2):
        for column in ('id', 'prompt_id'):
            if set(frames[first][column]) & set(frames[second][column]):
                raise ValueError(f'{first}/{second} overlap in {column}')
    if set(frames['fit'].id) | set(frames['selection'].id) != set(frames['development'].id):
        raise ValueError('Development is not the exact fit/selection union')
    if set(frames['development'].id) | set(frames['holdout'].id) != set(frames['train'].id):
        raise ValueError('Train is not the exact development/holdout union')
    return frames


def base_scores(base, stage, frame, manifest):
    """Recover the original component row order and explicitly align by IDs."""
    archive = np.load(base / 'reports' / f'{stage}_scores.npz', allow_pickle=False)
    arrays = {}
    prefix = 'validation' if stage == 'selection' else 'predict'
    for name in manifest['weights']:
        if name in manifest['neural_checkpoints']:
            row_file = base / stage / name / 'rows.csv'
            rows = pd.read_csv(row_file, dtype=str, keep_default_na=False)
            rows = rows.loc[rows.partition.eq(prefix)]
        else:
            row_file = base / stage / 'classical' / f'{prefix}_rows.csv'
            rows = pd.read_csv(row_file, dtype=str, keep_default_na=False)
        if set(rows.id) != set(frame.id):
            raise ValueError(f'Original base score row mismatch: {stage}/{name}')
        arrays[name] = align_by_id(archive[name], rows.id, frame.id)
        if arrays[name].shape != (len(frame), len(manifest['classes'])):
            raise ValueError('Unexpected base score shape')
    return combine(arrays, manifest['weights'])


def extract_features(frames, deadline, gpu_count):
    source = pd.concat([frames['train'][['id', 'text']], frames['test'][['id', 'text']]], ignore_index=True)
    source_path = ROOT / 'data' / 'encoder_input.csv'
    source_path.parent.mkdir(parents=True, exist_ok=True)
    source.to_csv(source_path, index=False)
    pending = list(ENCODERS.items())
    running = []
    last_message = 0
    try:
        while pending or running:
            if time.time() >= deadline:
                raise TimeoutError('One-hour extraction deadline exceeded')
            free = [index for index in range(gpu_count) if index not in [item['gpu'] for item in running]]
            while pending and free:
                name, model_id = pending.pop(0)
                gpu = free.pop(0)
                job = {'model_id': model_id, 'revision': SUPPORTED_MODELS[model_id]['revision'],
                       'input_csv': str(source_path), 'output_dir': str(ROOT / 'features' / name),
                       'model_save_dir': str(ROOT / 'style_models' / name), 'max_length': 384,
                       'batch_size': 16, 'normalize_embeddings': False}
                job_path = ROOT / 'jobs' / f'{name}.json'
                save_json(job_path, job)
                log_path = ROOT / 'logs' / f'{name}.log'
                log_path.parent.mkdir(parents=True, exist_ok=True)
                handle = log_path.open('w')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1')
                process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).with_name('style_embedding_expert.py')),
                                            '--job', str(job_path)], stdout=handle, stderr=subprocess.STDOUT, env=env)
                running.append({'name': name, 'gpu': gpu, 'process': process, 'handle': handle, 'log': log_path})
                print(f'EXTRACTION_STARTED {name} GPU={gpu}', flush=True)
            for item in list(running):
                status = item['process'].poll()
                if status is not None:
                    item['handle'].close()
                    running.remove(item)
                    if status:
                        raise RuntimeError(f"{item['name']} extraction failed:\n{item['log'].read_text()[-6000:]}")
                    print(f"EXTRACTION_COMPLETED {item['name']}", flush=True)
            if time.time() - last_message >= 30:
                print('EXTRACTION_RUNNING', [item['name'] for item in running], flush=True)
                last_message = time.time()
            if running:
                time.sleep(2)
    finally:
        for item in running:
            if item['process'].poll() is None:
                item['process'].terminate()
                try:
                    item['process'].wait(timeout=10)
                except subprocess.TimeoutExpired:
                    item['process'].kill()
                    item['process'].wait()
            item['handle'].close()
    features = {}
    for name in ENCODERS:
        folder = ROOT / 'features' / name
        values = np.load(folder / 'embeddings.npy', allow_pickle=False)
        rows = pd.read_csv(folder / 'rows.csv', dtype=str)
        if values.shape != (len(source), 768) or not np.isfinite(values).all() or set(rows.id) != set(source.id):
            raise ValueError(f'Invalid frozen embeddings for {name}')
        features[name] = {part: align_by_id(values, rows.id, frame.id) for part, frame in frames.items()}
    return features


def make_candidates(selection_scores, labels, classes):
    """Exactly 44 candidates, with hyperparameter selection only on selection."""
    candidates = [{'weights': {'base': 1.0}, 'classifiers': {}}]
    best = {}
    for name in ENCODERS:
        ranked = sorted(CLASSIFIERS, key=lambda option: (
            -metric_values(labels, selection_scores[f'{name}__{option}'], classes)['balanced_accuracy'],
            CLASSIFIERS.index(option)))
        best[name] = ranked[0]
        for option in CLASSIFIERS:
            for weight in (0.15, 0.3, 0.5, 1.0):
                weights = {name: weight}
                if weight < 1:
                    weights = {'base': 1 - weight, **weights}
                candidates.append({'weights': weights, 'classifiers': {name: option}})
    for base_weight in (0.7, 0.5, 0.4):
        candidates.append({'weights': {'base': base_weight, **{name: (1 - base_weight) / 2 for name in ENCODERS}},
                           'classifiers': dict(best)})
    assert len(candidates) == 44
    return candidates


def candidate_score(scores, candidate):
    selected = {'base': scores['base']}
    selected.update({name: scores[f'{name}__{option}'] for name, option in candidate['classifiers'].items()})
    return combine(selected, candidate['weights'])


def write_predictions(path, frame, scores, classes):
    columns = [name for name in ('id', 'prompt_id', 'model') if name in frame]
    frame[columns].assign(prediction=np.asarray(classes)[scores.argmax(1)]).to_csv(path, index=False)


def bootstrap(frame, prediction):
    correct = (frame.model.to_numpy() == prediction).astype(float)
    grouped = frame.assign(correct=correct).groupby('prompt_id').correct.mean().to_numpy()
    rng = np.random.default_rng(1042)
    estimates = grouped[rng.integers(0, len(grouped), (2000, len(grouped)))].mean(1)
    return {'accuracy': np.quantile(estimates, [0.025, 0.975]).tolist(), 'unit': 'prompt_id',
            'repeats': 2000, 'does_not_correct_repeated_holdout_use': True}


def run(base_override=None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('This extension requires Kaggle GPU extraction; do not run GPU work locally')
    started = time.time()
    reports = ROOT / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    lock_path = reports / 'selection_locked_before_holdout.json'
    if lock_path.exists():
        raise FileExistsError('Use a fresh output directory; an existing selection cannot be replaced')
    base = locate_base(base_override)
    manifest = json.loads((base / 'ensemble_manifest.json').read_text())
    frames = read_data(base, manifest)
    classes = manifest['classes']
    (ROOT / 'data').mkdir(parents=True, exist_ok=True)
    for name in frames:
        shutil.copy2(base / 'data' / f'{name}.csv', ROOT / 'data' / f'{name}.csv')
    save_json(reports / 'experiment_plan.json', {
        'base_version': 3, 'encoders': {name: {'model_id': model, **SUPPORTED_MODELS[model]} for name, model in ENCODERS.items()},
        'classifiers': list(CLASSIFIERS), 'candidate_count': 44, 'style_weights': [0.15, 0.3, 0.5, 1.0],
        'dual_encoder_base_weights': [0.7, 0.5, 0.4], 'normalization': NORMALIZATION,
        'pooling': 'masked mean', 'l2_normalization': False, 'max_length': 384, 'batch_size': 16,
        'selection_metric': 'balanced_accuracy', 'tie_break': 'fewer components then predefined candidate order',
        'holdout_is_repeated': True, 'target_accuracy': 0.5, 'extraction_deadline_hours': 1,
        'fine_tuning_performed': False, 'competition_submission_performed': False})
    provenance = {'base_root': str(base), 'base_version': 3,
                  'base_manifest_sha256': digest(base / 'ensemble_manifest.json'),
                  'data_sha256': {name: digest(base / 'data' / f'{name}.csv') for name in frames},
                  'base_scores_sha256': {stage: digest(base / 'reports' / f'{stage}_scores.npz')
                                         for stage in ('selection', 'holdout_fit', 'final')}}
    save_json(reports / 'provenance.json', provenance)
    features = extract_features(frames, started + 3600, min(2, torch.cuda.device_count()))
    scores = {'base': base_scores(base, 'selection', frames['selection'], manifest)}
    for name in ENCODERS:
        for option in CLASSIFIERS:
            model = classifier(option).fit(features[name]['fit'], frames['fit'].model)
            scores[f'{name}__{option}'] = decision_scores(model, features[name]['selection'], classes)
    candidates = make_candidates(scores, frames['selection'].model, classes)
    records = []
    for index, candidate in enumerate(candidates):
        records.append({'candidate': index, 'components': len(candidate['weights']),
                        'weights': json.dumps(candidate['weights'], sort_keys=True),
                        'classifiers': json.dumps(candidate['classifiers'], sort_keys=True),
                        **metric_values(frames['selection'].model, candidate_score(scores, candidate), classes)})
    ranking = pd.DataFrame(records).sort_values(['balanced_accuracy', 'components', 'candidate'],
                                               ascending=[False, True, True], kind='stable')
    ranking.to_csv(reports / 'selection_candidates.csv', index=False)
    selected = candidates[int(ranking.iloc[0].candidate)]
    save_json(lock_path, {**selected, 'selection_metrics': ranking.iloc[0].to_dict(),
                         'holdout_used_for_selection': False, 'selection_metrics_are_optimistic': True})
    locked_hash = digest(lock_path)
    np.savez_compressed(reports / 'selection_scores.npz', **scores,
                        ensemble=candidate_score(scores, selected), ids=frames['selection'].id.to_numpy(dtype=str))
    write_predictions(reports / 'selection_predictions.csv', frames['selection'], candidate_score(scores, selected), classes)
    print('SELECTION_LOCKED', json.dumps({**selected, 'metrics': ranking.iloc[0].to_dict()}), flush=True)
    # Holdout models are refitted on development only after the lock is written.
    held = {'base': base_scores(base, 'holdout_fit', frames['holdout'], manifest)}
    for name, option in selected['classifiers'].items():
        model = classifier(option).fit(features[name]['development'], frames['development'].model)
        held[name] = decision_scores(model, features[name]['holdout'], classes)
    held_combined = combine(held, selected['weights'])
    prediction = np.asarray(classes)[held_combined.argmax(1)]
    result = metric_values(frames['holdout'].model, held_combined, classes)
    base_result = metric_values(frames['holdout'].model, held['base'], classes)
    if not np.isclose(base_result['accuracy'], V3_ACCURACY):
        raise ValueError(f'Base holdout does not reproduce version 3: {base_result}')
    result.update({'evaluation': 'repeated_historical_prompt_grouped_holdout', 'holdout_rows': len(frames['holdout']),
                   'holdout_prompts': int(frames['holdout'].prompt_id.nunique()), 'previous_v3_accuracy': V3_ACCURACY,
                   'previous_dual_lora_accuracy': V2_ACCURACY,
                   'accuracy_change_vs_v3_percentage_points': 100 * (result['accuracy'] - V3_ACCURACY),
                   'accuracy_change_vs_dual_lora_percentage_points': 100 * (result['accuracy'] - V2_ACCURACY),
                   'accuracy_at_least_50_percent': result['accuracy'] >= 0.5,
                   'balanced_accuracy_at_least_50_percent': result['balanced_accuracy'] >= 0.5,
                   'selection_sha256': locked_hash, 'bootstrap_95_ci': bootstrap(frames['holdout'], prediction),
                   'competition_submission_performed': False})
    save_json(reports / 'holdout_metrics.json', result)
    write_predictions(reports / 'holdout_predictions.csv', frames['holdout'], held_combined, classes)
    pd.DataFrame(classification_report(frames['holdout'].model, prediction, labels=classes,
                                      output_dict=True, zero_division=0)).T.to_csv(reports / 'holdout_per_class.csv')
    pd.DataFrame(confusion_matrix(frames['holdout'].model, prediction, labels=classes),
                 index=classes, columns=classes).to_csv(reports / 'holdout_confusion.csv')
    np.savez_compressed(reports / 'holdout_fit_scores.npz', **held, ensemble=held_combined,
                        ids=frames['holdout'].id.to_numpy(dtype=str))
    assert digest(lock_path) == locked_hash
    print('HOLDOUT_RESULT', json.dumps(result), flush=True)
    final_scores = {'base': base_scores(base, 'final', frames['test'], manifest)}
    classifier_paths = {}
    for name, option in selected['classifiers'].items():
        model = classifier(option).fit(features[name]['train'], frames['train'].model)
        path = ROOT / 'classifiers' / f'{name}.joblib'
        path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, path, compress=3)
        final_scores[name] = decision_scores(model, features[name]['test'], classes)
        reloaded = decision_scores(joblib.load(path), features[name]['test'], classes)
        np.testing.assert_array_equal(final_scores[name], reloaded)
        classifier_paths[name] = f'classifiers/{name}.joblib'
    assert digest(lock_path) == locked_hash
    test_scores = combine(final_scores, selected['weights'])
    np.savez_compressed(reports / 'final_scores.npz', **final_scores, ensemble=test_scores,
                        ids=frames['test'].id.to_numpy(dtype=str))
    write_predictions(reports / 'test_predictions.csv', frames['test'], test_scores, classes)
    pd.DataFrame({'id': frames['test'].id, 'model': np.asarray(classes)[test_scores.argmax(1)]}).to_parquet(
        ROOT / 'test_predictions.parquet', index=False)
    # Retain only inference-relevant v3 artifacts; never duplicate selection/holdout checkpoints.
    destination = ROOT / 'base_ensemble'
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copytree(base / 'final', destination / 'final')
    shutil.copytree(base / 'code', destination / 'code')
    shutil.copy2(base / 'ensemble_manifest.json', destination / 'ensemble_manifest.json')
    save_json(ROOT / 'style_ensemble_manifest.json', {
        'classes': classes, 'weights': selected['weights'], 'base_ensemble': 'base_ensemble',
        'style_models': {name: f'style_models/{name}' for name in selected['classifiers']},
        'classifiers': classifier_paths, 'normalization': NORMALIZATION, 'base_version': 3,
        'competition_submission_performed': False})
    code = ROOT / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for filename in ('run_style_extension.py', 'style_embedding_expert.py', 'predict_style_ensemble.py'):
        source = Path(__file__).with_name(filename)
        if source.is_file() and source.resolve() != (code / filename).resolve():
            shutil.copy2(source, code / filename)
    save_json(reports / 'run_summary.json', {
        'status': 'completed', 'total_hours': (time.time() - started) / 3600, 'holdout': result,
        'weights': selected['weights'], 'classifiers': selected['classifiers'],
        'base_only_selected': selected['weights'] == {'base': 1.0}, 'test_rows_predicted': len(frames['test']),
        'encoder_fine_tuning_performed': False, 'competition_submission_performed': False})
    print(f"COMPLETED: accuracy={result['accuracy']:.2%}; no submissions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-root', type=Path, default=None)
    arguments = parser.parse_args()
    with threadpool_limits(limits=2):
        run(arguments.base_root)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save_json(ROOT / 'reports' / 'run_summary.json', {'status': 'failed', 'error': repr(error),
                                                        'competition_submission_performed': False})
        raise
