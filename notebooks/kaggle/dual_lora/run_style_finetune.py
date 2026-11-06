"""Kaggle V5: two fixed StyleDistance fine-tuning experiments, no submissions.

Run: python run_style_finetune.py [--base-root /mounted/style_extension]
Only the historical selection partition chooses epochs and mixture weights.
Prompt grouping is a training objective; prediction remains independent by text.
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

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix


ROOT = Path('/kaggle/working/style_finetune')
REVISION = 'b7df5f0b0480773c097ba3121d83ca32b71015ca'
NORMALIZATION = 'row-wise centered and divided by std + 1e-6'
PREVIOUS_ACCURACY = 239 / 540
ORIGINAL_ACCURACY = 186 / 540
EXPERTS = {
    'style_ce': {'prompt_batches': False, 'column_loss_weight': 0.0,
                 'batch_size': 8, 'gradient_accumulation': 4, 'seed': 42},
    'style_prompt': {'prompt_batches': True, 'column_loss_weight': 0.25,
                     'batch_size': 18, 'gradient_accumulation': 2, 'seed': 137},
}
COMMON = {'learning_rate': 5e-6, 'head_learning_rate': 5e-5, 'embedding_learning_rate': 1e-6,
          'weight_decay': 0.05, 'label_smoothing': 0.03, 'dropout': 0.2,
          'max_length': 384, 'schedule_epochs': 6}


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
    if not weights or any(value <= 0 for value in weights.values()) or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Weights must be positive and sum to one')
    if len({scores[name].shape for name in weights}) != 1:
        raise ValueError('Incompatible score matrix shapes')
    return sum(weight * normalized(scores[name]) for name, weight in weights.items())


def align_by_id(values, source_ids, target_ids):
    source, target = pd.Index(source_ids), pd.Index(target_ids)
    if not source.is_unique or not target.is_unique or len(values) != len(source):
        raise ValueError('Duplicate or inconsistent IDs during alignment')
    positions = source.get_indexer(target)
    if (positions < 0).any():
        raise ValueError('Missing target IDs in source scores')
    return np.asarray(values)[positions]


def metrics(labels, scores, classes):
    prediction = np.asarray(classes)[scores.argmax(1)]
    return {'accuracy': float(accuracy_score(labels, prediction)),
            'balanced_accuracy': float(balanced_accuracy_score(labels, prediction))}


def candidate_weights():
    candidates = [{'base': 1.0}]
    for name in EXPERTS:
        for weight in (0.15, 0.3, 0.5, 1.0):
            candidates.append({**({'base': 1 - weight} if weight < 1 else {}), name: weight})
    for base_weight in (0.7, 0.5, 0.4):
        candidates.append({'base': base_weight, **{name: (1 - base_weight) / 2 for name in EXPERTS}})
    candidates.append({name: 0.5 for name in EXPERTS})
    assert len(candidates) == 13
    return candidates


def locate_base(override=None):
    if override is not None:
        base = Path(override).resolve()
        if not (base / 'style_ensemble_manifest.json').is_file():
            raise FileNotFoundError(f'No V4 style manifest in {base}')
        return base
    paths = sorted(path for path in Path('/kaggle/input').rglob('style_ensemble_manifest.json')
                   if path.parent.name == 'style_extension')
    if len(paths) != 1:
        raise RuntimeError(f'Expected one mounted style_extension manifest: {paths}')
    return paths[0].parent


def read_data(base, classes):
    names = ('fit', 'selection', 'development', 'holdout', 'train', 'test')
    frames = {name: pd.read_csv(base / 'data' / f'{name}.csv', dtype=str, keep_default_na=False) for name in names}
    expected = {'fit': 1727, 'selection': 432, 'development': 2159, 'holdout': 540, 'train': 2699, 'test': 3}
    if len(classes) != 18 or len(set(classes)) != 18:
        raise ValueError('Expected the original 18 ordered classes')
    for name, frame in frames.items():
        required = {'id', 'text'} | ({'model', 'prompt_id'} if name != 'test' else set())
        if len(frame) != expected[name] or not required.issubset(frame.columns):
            raise ValueError(f'Unexpected original {name} partition shape/schema')
        if not frame.id.is_unique or frame[list(required)].apply(lambda col: col.str.strip().eq('').any()).any():
            raise ValueError(f'Invalid IDs or missing values in {name}')
        if name != 'test':
            if set(frame.model) != set(classes):
                raise ValueError(f'Wrong labels in {name}')
            reference = frames['train'].set_index('id').loc[frame.id, ['text', 'model', 'prompt_id']]
            if not np.array_equal(reference.to_numpy(), frame[['text', 'model', 'prompt_id']].to_numpy()):
                raise ValueError(f'{name} rows differ from their source training IDs')
    if 'model' in frames['test'] or set(frames['test'].id) & set(frames['train'].id):
        raise ValueError('Test must be unlabelled and independent of training IDs')
    for first, second in itertools.combinations(('fit', 'selection', 'holdout'), 2):
        for column in ('id', 'prompt_id'):
            if set(frames[first][column]) & set(frames[second][column]):
                raise ValueError(f'{first}/{second} overlap in {column}')
    if (set(frames['fit'].id) | set(frames['selection'].id)) != set(frames['development'].id):
        raise ValueError('Development must be the exact fit/selection union')
    if (set(frames['development'].id) | set(frames['holdout'].id)) != set(frames['train'].id):
        raise ValueError('Train must be the exact development/holdout union')
    return frames


def base_scores(base, stage, frame, classes):
    with np.load(base / 'reports' / f'{stage}_scores.npz', allow_pickle=False) as stored:
        if set(stored['ids']) != set(frame.id):
            raise ValueError(f'Base {stage} score ID mismatch')
        values = align_by_id(stored['ensemble'], stored['ids'], frame.id)
    if values.shape != (len(frame), len(classes)) or not np.isfinite(values).all():
        raise ValueError(f'Invalid base {stage} score matrix')
    return values


def make_jobs(stage, paths, base, classes, deadline, weights=None, epochs=None):
    selection = stage == 'selection'
    training = 'fit' if selection else ('development' if stage == 'holdout_fit' else 'train')
    target = None if selection else ('holdout' if stage == 'holdout_fit' else 'test')
    names = list(EXPERTS) if selection else [name for name in EXPERTS if name in weights]
    jobs = []
    for name in names:
        config = {**COMMON, **EXPERTS[name], 'model_id': str(base / 'style_models' / 'styledistance'),
                  'revision': REVISION, 'train_csv': paths[training],
                  'validation_csv': paths['selection'] if selection else None,
                  'predict_csv': paths[target] if target else None,
                  'output_dir': str(ROOT / stage / name), 'classes': classes,
                  'epochs': 6 if selection else epochs[name], 'patience': 2 if selection else 0,
                  'deadline_unix': deadline}
        jobs.append({'name': name, 'config': config})
    return jobs


def check_deadline(deadline):
    if time.time() >= deadline:
        raise TimeoutError('Two-hour fine-tuning budget exceeded; partial artifacts retained')


def run_jobs(stage, jobs, gpu_count, deadline):
    pending, active = list(jobs), []
    try:
        while pending or active:
            check_deadline(deadline)
            free = [gpu for gpu in range(gpu_count) if gpu not in [item['gpu'] for item in active]]
            while pending and free:
                job, gpu = pending.pop(0), free.pop(0)
                job_path = ROOT / 'jobs' / f'{stage}_{job["name"]}.json'
                save_json(job_path, job['config'])
                log_path = ROOT / 'logs' / f'{stage}_{job["name"]}.log'
                log_path.parent.mkdir(parents=True, exist_ok=True)
                handle = log_path.open('w', encoding='utf-8')
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), PYTHONUNBUFFERED='1',
                           TOKENIZERS_PARALLELISM='false', HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1')
                process = subprocess.Popen([sys.executable, '-u', str(Path(__file__).with_name('train_style_expert.py')),
                                            '--job', str(job_path)], stdout=handle, stderr=subprocess.STDOUT, env=env)
                active.append({'name': job['name'], 'gpu': gpu, 'process': process,
                               'handle': handle, 'log': log_path, 'offset': 0})
                print(f'START {stage}/{job["name"]} GPU={gpu}', flush=True)
            for item in list(active):
                with item['log'].open(encoding='utf-8', errors='replace') as handle:
                    handle.seek(item['offset'])
                    new = handle.read()
                    item['offset'] = handle.tell()
                if new:
                    print(f"[{stage}/{item['name']}]\n{new}", end='', flush=True)
                status = item['process'].poll()
                if status is not None:
                    item['handle'].close()
                    active.remove(item)
                    if status:
                        raise RuntimeError(f"{stage}/{item['name']} failed ({status}); see {item['log']}")
                    print(f"COMPLETE {stage}/{item['name']}", flush=True)
            if active:
                time.sleep(2)
    finally:
        for item in active:
            if item['process'].poll() is None:
                item['process'].terminate()
                try:
                    item['process'].wait(timeout=10)
                except subprocess.TimeoutExpired:
                    item['process'].kill()
                    item['process'].wait()
            item['handle'].close()


def read_neural_scores(stage, names, frame, classes):
    scores = {}
    prefix = 'validation' if stage == 'selection' else 'predict'
    for name in names:
        directory = ROOT / stage / name
        summary = json.loads((directory / 'summary.json').read_text())
        if summary['status'] != 'completed':
            raise RuntimeError(f'Incomplete model {stage}/{name}')
        if summary['job']['classes'] != classes:
            raise ValueError(f'Wrong class order in {stage}/{name}')
        rows = pd.read_csv(directory / 'rows.csv', dtype=str, keep_default_na=False)
        rows = rows.loc[rows.partition.eq(prefix)]
        if set(rows.id) != set(frame.id):
            raise ValueError(f'Wrong prediction rows for {stage}/{name}')
        values = np.load(directory / f'{prefix}_logits.npy', allow_pickle=False)
        values = align_by_id(values, rows.id, frame.id)
        if values.shape != (len(frame), len(classes)) or not np.isfinite(values).all():
            raise ValueError(f'Invalid prediction logits for {stage}/{name}')
        scores[name] = values
    return scores


def write_predictions(path, frame, scores, classes):
    columns = [name for name in ('id', 'prompt_id', 'model') if name in frame]
    frame[columns].assign(prediction=np.asarray(classes)[scores.argmax(1)]).to_csv(path, index=False)


def bootstrap(frame, prediction):
    correct = (frame.model.to_numpy() == prediction).astype(float)
    grouped = frame.assign(correct=correct).groupby('prompt_id').correct.mean().to_numpy()
    rng = np.random.default_rng(1042)
    values = grouped[rng.integers(0, len(grouped), (2000, len(grouped)))].mean(1)
    return {'accuracy': np.quantile(values, [0.025, 0.975]).tolist(), 'unit': 'prompt_id',
            'repeats': 2000, 'does_not_correct_repeated_holdout_use': True}


def export_base(base):
    destination = ROOT / 'base_ensemble'
    destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(base / 'style_ensemble_manifest.json', destination / 'style_ensemble_manifest.json')
    for name in ('code', 'base_ensemble', 'classifiers', 'style_models'):
        source = base / name
        if source.is_dir():
            shutil.copytree(source, destination / name)
        elif name in ('code', 'base_ensemble', 'style_models'):
            raise FileNotFoundError(f'Required V4 inference artifact missing: {source}')


def run(base_override=None):
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires Kaggle GPU training; do not run locally')
    started = time.time()
    deadline = started + 2 * 3600
    reports = ROOT / 'reports'
    reports.mkdir(parents=True, exist_ok=True)
    lock_path = reports / 'selection_locked_before_holdout.json'
    if lock_path.exists():
        raise FileExistsError('Use fresh output; a frozen selection cannot be replaced')
    base = locate_base(base_override)
    manifest = json.loads((base / 'style_ensemble_manifest.json').read_text())
    classes = manifest['classes']
    frames = read_data(base, classes)
    paths = {}
    (ROOT / 'data').mkdir(parents=True, exist_ok=True)
    for name in frames:
        destination = ROOT / 'data' / f'{name}.csv'
        shutil.copy2(base / 'data' / f'{name}.csv', destination)
        paths[name] = str(destination)
    metadata_path = base / 'style_models' / 'styledistance' / 'style_embedding_metadata.json'
    metadata = json.loads(metadata_path.read_text())
    if metadata['revision'] != REVISION or metadata['model_id'] != 'StyleDistance/styledistance':
        raise ValueError('Unexpected pretrained style encoder provenance')
    candidates = candidate_weights()
    save_json(reports / 'experiment_plan.json', {
        'base_version': 4, 'base_accuracy': PREVIOUS_ACCURACY, 'target_accuracy': 0.5,
        'experts': EXPERTS, 'common_hyperparameters': COMMON, 'max_epochs': 6, 'selection_patience': 2,
        'candidate_weights': candidates, 'selection_metric': 'balanced_accuracy',
        'tie_break': 'fewer components then predefined candidate order', 'holdout_is_repeated': True,
        'max_hours': 2, 'revision': REVISION, 'prompt_ids_used_only_to_construct_training_batches': True,
        'group_constrained_inference': False, 'competition_submission_performed': False})
    save_json(reports / 'provenance.json', {
        'base_root': str(base), 'base_version': 4,
        'base_manifest_sha256': digest(base / 'style_ensemble_manifest.json'),
        'pretrained_metadata_sha256': digest(metadata_path),
        'data_sha256': {name: digest(base / 'data' / f'{name}.csv') for name in frames},
        'base_scores_sha256': {stage: digest(base / 'reports' / f'{stage}_scores.npz')
                               for stage in ('selection', 'holdout_fit', 'final')}})
    gpu_count = min(2, torch.cuda.device_count())
    run_jobs('selection', make_jobs('selection', paths, base, classes, deadline), gpu_count, deadline)
    scores = {'base': base_scores(base, 'selection', frames['selection'], classes),
              **read_neural_scores('selection', EXPERTS, frames['selection'], classes)}
    records = []
    for index, weights in enumerate(candidates):
        records.append({'candidate': index, 'components': len(weights), 'weights': json.dumps(weights, sort_keys=True),
                        **metrics(frames['selection'].model, combine(scores, weights), classes)})
    ranking = pd.DataFrame(records).sort_values(['balanced_accuracy', 'components', 'candidate'],
                                               ascending=[False, True, True], kind='stable')
    ranking.to_csv(reports / 'selection_candidates.csv', index=False)
    weights = candidates[int(ranking.iloc[0].candidate)]
    selected_names = [name for name in EXPERTS if name in weights]
    epochs = {name: int(json.loads((ROOT / 'selection' / name / 'summary.json').read_text())['best_epoch'])
              for name in selected_names}
    if any(epoch < 1 or epoch > 6 for epoch in epochs.values()):
        raise ValueError('Selected epoch lies outside the predefined range')
    locked = {'weights': weights, 'epochs': epochs, 'schedule_epochs': 6,
              'selection_metrics': ranking.iloc[0].to_dict(), 'holdout_used_for_selection': False,
              'selection_metrics_are_optimistic': True}
    save_json(lock_path, locked)
    locked_hash = digest(lock_path)
    selection_combined = combine(scores, weights)
    np.savez_compressed(reports / 'selection_scores.npz', **scores, ensemble=selection_combined,
                        ids=frames['selection'].id.to_numpy(dtype=str))
    write_predictions(reports / 'selection_predictions.csv', frames['selection'], selection_combined, classes)
    print('SELECTION_LOCKED', json.dumps(locked), flush=True)
    check_deadline(deadline)
    run_jobs('holdout_fit', make_jobs('holdout_fit', paths, base, classes, deadline, weights, epochs), gpu_count, deadline)
    assert digest(lock_path) == locked_hash
    held = {'base': base_scores(base, 'holdout_fit', frames['holdout'], classes),
            **read_neural_scores('holdout_fit', selected_names, frames['holdout'], classes)}
    held_combined = combine(held, weights)
    prediction = np.asarray(classes)[held_combined.argmax(1)]
    result = metrics(frames['holdout'].model, held_combined, classes)
    base_result = metrics(frames['holdout'].model, held['base'], classes)
    if not np.isclose(base_result['accuracy'], PREVIOUS_ACCURACY):
        raise ValueError(f'Base holdout does not reproduce version 4: {base_result}')
    result.update({'evaluation': 'repeated_historical_prompt_grouped_holdout', 'holdout_rows': len(frames['holdout']),
                   'holdout_prompts': int(frames['holdout'].prompt_id.nunique()), 'previous_v4_accuracy': PREVIOUS_ACCURACY,
                   'previous_dual_lora_accuracy': ORIGINAL_ACCURACY,
                   'accuracy_change_vs_v4_percentage_points': 100 * (result['accuracy'] - PREVIOUS_ACCURACY),
                   'accuracy_change_vs_dual_lora_percentage_points': 100 * (result['accuracy'] - ORIGINAL_ACCURACY),
                   'accuracy_at_least_50_percent': result['accuracy'] >= 0.5,
                   'balanced_accuracy_at_least_50_percent': result['balanced_accuracy'] >= 0.5,
                   'selection_sha256': locked_hash, 'bootstrap_95_ci': bootstrap(frames['holdout'], prediction),
                   'competition_submission_performed': False})
    save_json(reports / 'holdout_metrics.json', result)
    np.savez_compressed(reports / 'holdout_fit_scores.npz', **held, ensemble=held_combined,
                        ids=frames['holdout'].id.to_numpy(dtype=str))
    write_predictions(reports / 'holdout_predictions.csv', frames['holdout'], held_combined, classes)
    pd.DataFrame(classification_report(frames['holdout'].model, prediction, labels=classes,
                                      output_dict=True, zero_division=0)).T.to_csv(reports / 'holdout_per_class.csv')
    pd.DataFrame(confusion_matrix(frames['holdout'].model, prediction, labels=classes),
                 index=classes, columns=classes).to_csv(reports / 'holdout_confusion.csv')
    print('HOLDOUT_RESULT', json.dumps(result), flush=True)
    check_deadline(deadline)
    run_jobs('final', make_jobs('final', paths, base, classes, deadline, weights, epochs), gpu_count, deadline)
    assert digest(lock_path) == locked_hash
    final = {'base': base_scores(base, 'final', frames['test'], classes),
             **read_neural_scores('final', selected_names, frames['test'], classes)}
    combined = combine(final, weights)
    np.savez_compressed(reports / 'final_scores.npz', **final, ensemble=combined,
                        ids=frames['test'].id.to_numpy(dtype=str))
    write_predictions(reports / 'test_predictions.csv', frames['test'], combined, classes)
    pd.DataFrame({'id': frames['test'].id, 'model': np.asarray(classes)[combined.argmax(1)]}).to_parquet(
        ROOT / 'test_predictions.parquet', index=False)
    check_deadline(deadline)
    export_base(base)
    save_json(ROOT / 'finetune_ensemble_manifest.json', {
        'classes': classes, 'weights': weights, 'base_ensemble': 'base_ensemble',
        'neural_checkpoints': {name: f'final/{name}/checkpoint' for name in selected_names},
        'normalization': NORMALIZATION, 'base_version': 4, 'competition_submission_performed': False})
    code = ROOT / 'code'
    code.mkdir(parents=True, exist_ok=True)
    for filename in ('run_style_finetune.py', 'train_style_expert.py', 'predict_finetune_ensemble.py'):
        source = Path(__file__).with_name(filename)
        if source.is_file() and source.resolve() != (code / filename).resolve():
            shutil.copy2(source, code / filename)
    save_json(reports / 'run_summary.json', {
        'status': 'completed', 'total_hours': (time.time() - started) / 3600, 'holdout': result,
        'weights': weights, 'epochs': epochs, 'base_only_selected': weights == {'base': 1.0},
        'test_rows_predicted': len(frames['test']), 'competition_submission_performed': False})
    print(f"COMPLETED: accuracy={result['accuracy']:.2%}; no submissions", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--base-root', type=Path, default=None)
    arguments = parser.parse_args()
    run(arguments.base_root)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save_json(ROOT / 'reports' / 'run_summary.json', {'status': 'failed', 'error': repr(error),
                                                        'competition_submission_performed': False})
        raise
