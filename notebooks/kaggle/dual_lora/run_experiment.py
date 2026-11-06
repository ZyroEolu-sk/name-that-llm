"""Private Kaggle experiment: selection, repeated holdout, final fit. No submissions."""

from __future__ import annotations

import hashlib
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, balanced_accuracy_score, classification_report, confusion_matrix


ROOT = Path('/kaggle/working/attribution_v2')
REPORTS = ROOT / 'reports'
SCRIPTS = ROOT / 'code'
SEED = 42
STARTED = time.time()
DEADLINE = STARTED + 8.5 * 3600
PREVIOUS_ACCURACY = 0.34444444444444444
NEURAL = {
    'modernbert': {
        'model_id': 'answerdotai/ModernBERT-large',
        'revision': '45bb4654a4d5aaff24dd11d4781fa46d39bf8c13',
        'learning_rate': 2e-5, 'head_learning_rate': 1e-4,
        'embedding_learning_rate': 5e-6, 'seed': 42,
    },
    'roberta': {
        'model_id': 'FacebookAI/roberta-large',
        'revision': '722cf37b1afa9454edce342e7895e588b6ff1d59',
        'learning_rate': 1e-5, 'head_learning_rate': 5e-5,
        'embedding_learning_rate': 2e-6, 'seed': 137,
    },
}
CLASSICAL = ['nb_svm', 'text_svm', 'style', 'style_rbf']


def save_json(path, value):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def metrics(labels, predictions):
    return {'accuracy': float(accuracy_score(labels, predictions)),
            'balanced_accuracy': float(balanced_accuracy_score(labels, predictions))}


def normalized(scores):
    scores = np.asarray(scores, dtype=np.float64)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError('Scores must be a finite two-dimensional array.')
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-6)


def combine(scores, weights):
    shapes = {scores[name].shape for name in weights}
    if len(shapes) != 1 or not np.isclose(sum(weights.values()), 1):
        raise ValueError('Invalid ensemble weights or incompatible score shapes.')
    return sum(weight * normalized(scores[name]) for name, weight in weights.items())


def candidate_weights():
    # A finite, predeclared grid. Endpoints permit dropping any weak component.
    names = list(NEURAL) + CLASSICAL
    candidates = [{name: 1.0} for name in names]
    for first, second in itertools.combinations(names, 2):
        for weight in (0.25, 0.5, 0.75):
            candidates.append({first: weight, second: 1 - weight})
    style_blend = {'nb_svm': 0.25, 'text_svm': 0.25, 'style': 0.5}
    candidates.append(style_blend)
    for neural_weights in ({'modernbert': 1.0}, {'roberta': 1.0},
                           {'modernbert': 0.5, 'roberta': 0.5}):
        for classical_weight in (0.25, 0.5, 0.75):
            candidates.append({**{name: value * (1 - classical_weight)
                                  for name, value in neural_weights.items()},
                               **{name: value * classical_weight
                                  for name, value in style_blend.items()}})
    return candidates


def split_frames(train, reference):
    """Reuse exact historical IDs; sklearn shuffle semantics vary by version."""
    parts = reference['partitions']
    assert set(parts) == {'fit', 'selection', 'holdout'}
    all_ids = [item for ids in parts.values() for item in ids]
    assert len(set(all_ids)) == len(all_ids) == len(train)
    assert set(all_ids) == set(train.id)
    frames = {name: train.loc[train.id.isin(ids)].reset_index(drop=True)
              for name, ids in parts.items()}
    frames['development'] = train.loc[~train.id.isin(parts['holdout'])].reset_index(drop=True)
    for first, second in itertools.combinations(['fit', 'selection', 'holdout'], 2):
        assert set(frames[first].prompt_id).isdisjoint(frames[second].prompt_id)
    return frames


def prepare_data():
    directories = [Path('/kaggle/input/name-that-llm'),
                   Path('/kaggle/input/competitions/name-that-llm')]
    valid = [p for p in directories if (p / 'train.csv').is_file() and (p / 'test.csv').is_file()]
    if not valid:
        valid = sorted({p.parent for p in Path('/kaggle/input').rglob('train.csv')
                        if 'name-that-llm' in p.parts and (p.parent / 'test.csv').is_file()})
    if len(valid) != 1:
        raise RuntimeError(f'Expected exactly one official dataset: {valid}')
    source = valid[0]
    train = pd.read_csv(source / 'train.csv', dtype=str, keep_default_na=False)
    test = pd.read_csv(source / 'test.csv', dtype=str, keep_default_na=False)
    assert {'id', 'prompt_id', 'text', 'model'}.issubset(train.columns)
    assert {'id', 'text'}.issubset(test.columns) and 'model' not in test.columns
    assert train.id.is_unique and test.id.is_unique and set(train.id).isdisjoint(test.id)
    assert not train[['id', 'prompt_id', 'text', 'model']].apply(lambda x: x.str.strip().eq('').any()).any()
    assert not train.duplicated(['prompt_id', 'model']).any()
    assert not train.text.str.normalize('NFKC').str.casefold().str.split().str.join(' ').duplicated().any()
    assert test.text.str.strip().ne('').all()
    classes = sorted(train.model.unique().tolist())
    assert len(classes) == 18
    reference = json.loads((SCRIPTS / 'split_reference.json').read_text())
    assert digest(source / 'train.csv') == reference['train_sha256'], 'Official train has changed'
    frames = {**split_frames(train, reference), 'train': train, 'test': test}
    paths = {}
    for name, frame in frames.items():
        path = ROOT / 'data' / f'{name}.csv'
        path.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(path, index=False)
        paths[name] = str(path)
        if name != 'test':
            assert set(frame.model) == set(classes)
    manifest = pd.concat([frames[name][['id', 'prompt_id', 'model']].assign(partition=name)
                          for name in ['fit', 'selection', 'holdout']], ignore_index=True)
    manifest.to_csv(REPORTS / 'split_manifest.csv', index=False)
    save_json(REPORTS / 'data_provenance.json', {
        'train_sha256': digest(source / 'train.csv'), 'test_sha256': digest(source / 'test.csv'),
        'classes': classes, 'rows': {name: len(frame) for name, frame in frames.items()},
        'holdout_is_repeated': True, 'outer_seed': SEED, 'inner_seed': SEED + 1,
        'split_reference_sha256': digest(SCRIPTS / 'split_reference.json'),
        'augmentation_used': False, 'test_use': 'inference_only',
        'ids_or_prompt_ids_as_model_inputs': False,
        'group_constrained_label_assignment': False,
    })
    print('Data partitions:', {name: len(frame) for name, frame in frames.items()}, flush=True)
    return frames, paths, classes


def run_jobs(stage, jobs, gpu_count):
    """One worker per GPU; CPU stylistic training may run alongside them."""
    pending = list(jobs)
    active = []
    while pending or active:
        busy = {item['gpu'] for item in active if item['gpu'] is not None}
        for job in list(pending):
            is_neural = job['name'] in NEURAL
            free = [gpu for gpu in range(gpu_count) if gpu not in busy]
            if is_neural and not free:
                continue
            gpu = free[0] if is_neural else None
            if gpu is not None:
                busy.add(gpu)
            config = job['config']
            path = ROOT / 'jobs' / f'{stage}_{job["name"]}.json'
            save_json(path, config)
            env = os.environ.copy()
            env.update({'CUDA_VISIBLE_DEVICES': str(gpu) if gpu is not None else '',
                        'OMP_NUM_THREADS': '2', 'OPENBLAS_NUM_THREADS': '2',
                        'MKL_NUM_THREADS': '2', 'TOKENIZERS_PARALLELISM': 'false',
                        'PYTHONUNBUFFERED': '1'})
            script = SCRIPTS / ('train_expert.py' if is_neural else 'classical_expert.py')
            log_path = ROOT / 'logs' / f'{stage}_{job["name"]}.log'
            log_path.parent.mkdir(parents=True, exist_ok=True)
            handle = log_path.open('w', encoding='utf-8')
            process = subprocess.Popen([sys.executable, '-u', str(script), '--job', str(path)],
                                       stdout=handle, stderr=subprocess.STDOUT, env=env)
            active.append({'process': process, 'handle': handle, 'path': log_path,
                           'name': job['name'], 'gpu': gpu, 'offset': 0})
            pending.remove(job)
            print(f'START {stage}/{job["name"]} GPU={gpu}', flush=True)
        for item in list(active):
            with item['path'].open(encoding='utf-8', errors='replace') as log:
                log.seek(item['offset'])
                new = log.read()
                item['offset'] = log.tell()
            if new:
                print(f'[{stage}/{item["name"]}]\n{new}', end='', flush=True)
            code = item['process'].poll()
            if code is not None:
                item['handle'].close()
                active.remove(item)
                if code:
                    for other in active:
                        other['process'].terminate()
                    raise RuntimeError(f'{stage}/{item["name"]} failed ({code}); inspect {item["path"]}')
                print(f'COMPLETE {stage}/{item["name"]}', flush=True)
        if time.time() > DEADLINE:
            for item in active:
                item['process'].terminate()
            raise TimeoutError('8.5-hour experiment budget exceeded; partial artifacts retained.')
        if active:
            time.sleep(10)


def make_jobs(stage, paths, classes, selected=None, epochs=None):
    selection = stage == 'selection'
    training = 'fit' if selection else ('development' if stage == 'holdout_fit' else 'train')
    target = None if selection else ('holdout' if stage == 'holdout_fit' else 'test')
    jobs = []
    for name, config in NEURAL.items():
        if selected is not None and name not in selected:
            continue
        payload = {**config, 'train_csv': paths[training],
                   'validation_csv': paths['selection'] if selection else None,
                   'predict_csv': paths[target] if target else None,
                   'output_dir': str(ROOT / stage / name), 'classes': classes,
                   'max_length': 384, 'batch_size': 4, 'gradient_accumulation': 8,
                   'epochs': 12 if selection else epochs[name], 'schedule_epochs': 12,
                   'patience': 3 if selection else 0, 'label_smoothing': 0.03,
                   'weight_decay': 0.01, 'deadline_unix': DEADLINE}
        jobs.append({'name': name, 'config': payload})
    if selected is None or set(selected) & set(CLASSICAL):
        jobs.append({'name': 'classical', 'config': {
            'train_csv': paths[training], 'validation_csv': paths['selection'] if selection else None,
            'predict_csv': paths[target] if target else None,
            'output_dir': str(ROOT / stage / 'classical'), 'classes': classes, 'seed': SEED,
        }})
    return jobs


def read_scores(stage, names, expected_rows, classes):
    prefix = 'validation' if stage == 'selection' else 'predict'
    scores = {}
    for name in names:
        path = (ROOT / stage / name / f'{prefix}_logits.npy' if name in NEURAL else
                ROOT / stage / 'classical' / f'{prefix}_scores_{name}.npy')
        array = np.load(path)
        assert array.shape == (expected_rows, len(classes)), (name, array.shape)
        assert np.isfinite(array).all()
        scores[name] = array
    np.savez_compressed(REPORTS / f'{stage}_scores.npz', **scores)
    return scores


def bootstrap(frame, predictions, repeats=2000):
    rng = np.random.default_rng(1042)
    correct = (frame.model.to_numpy() == predictions).astype(float)
    # Every holdout prompt has all 18 classes; prompt means equal BA here.
    by_prompt = frame.assign(correct=correct).groupby('prompt_id').correct.mean().to_numpy()
    estimates = by_prompt[rng.integers(0, len(by_prompt), (repeats, len(by_prompt)))].mean(axis=1)
    return {'accuracy': np.quantile(estimates, [0.025, 0.975]).tolist(),
            'unit': 'prompt_id', 'repeats': repeats,
            'does_not_correct_repeated_holdout_use': True}


def main():
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError('This experiment requires a Kaggle GPU accelerator.')
    REPORTS.mkdir(parents=True, exist_ok=True)
    gpu_count = min(2, torch.cuda.device_count())
    save_json(REPORTS / 'environment.json', {
        'python': sys.version, 'torch': torch.__version__,
        'gpus': [torch.cuda.get_device_name(i) for i in range(gpu_count)],
    })
    frames, paths, classes = prepare_data()
    labels = np.asarray(classes)
    candidates = candidate_weights()
    save_json(REPORTS / 'experiment_plan.json', {
        'neural_models': NEURAL, 'candidate_weights': candidates, 'schedule_epochs': 12,
        'selection_metric': 'balanced_accuracy', 'holdout_is_repeated': True,
        'previous_holdout_accuracy': PREVIOUS_ACCURACY, 'target_accuracy': 0.5,
        'max_hours': 8.5, 'competition_submission_performed': False,
        'classical_components': CLASSICAL,
        'group_constrained_label_assignment': False,
    })
    run_jobs('selection', make_jobs('selection', paths, classes), gpu_count)
    scores = read_scores('selection', list(NEURAL) + CLASSICAL, len(frames['selection']), classes)
    rows = []
    for index, weights in enumerate(candidates):
        prediction = labels[combine(scores, weights).argmax(axis=1)]
        rows.append({'candidate': index, 'components': len(weights),
                     'weights': json.dumps(weights, sort_keys=True),
                     **metrics(frames['selection'].model, prediction)})
    ranking = pd.DataFrame(rows).sort_values(['balanced_accuracy', 'components', 'candidate'],
                                            ascending=[False, True, True], kind='stable')
    ranking.to_csv(REPORTS / 'selection_candidates.csv', index=False)
    weights = candidates[int(ranking.iloc[0].candidate)]
    epochs = {name: int(json.loads((ROOT / 'selection' / name / 'summary.json').read_text())['best_epoch'])
              for name in NEURAL if name in weights}
    lock_path = REPORTS / 'selection_locked_before_holdout.json'
    save_json(lock_path, {'weights': weights, 'epochs': epochs, 'schedule_epochs': 12,
                          'selection_metrics': ranking.iloc[0].to_dict(),
                          'selection_metrics_are_optimistic': True,
                          'holdout_used_for_selection': False})
    locked_hash = digest(lock_path)
    print('SELECTION_LOCKED', json.dumps({'weights': weights, 'epochs': epochs,
                                         'metrics': ranking.iloc[0].to_dict()}), flush=True)
    # Fixed configuration, no early stopping or blend changes on holdout.
    run_jobs('holdout_fit', make_jobs('holdout_fit', paths, classes, weights, epochs), gpu_count)
    assert digest(lock_path) == locked_hash
    held_scores = read_scores('holdout_fit', weights, len(frames['holdout']), classes)
    holdout_prediction = labels[combine(held_scores, weights).argmax(axis=1)]
    result = metrics(frames['holdout'].model, holdout_prediction)
    result.update({'evaluation': 'repeated_historical_prompt_grouped_holdout',
                   'holdout_rows': len(frames['holdout']),
                   'holdout_prompts': int(frames['holdout'].prompt_id.nunique()),
                   'previous_accuracy': PREVIOUS_ACCURACY,
                   'accuracy_change_percentage_points': 100 * (result['accuracy'] - PREVIOUS_ACCURACY),
                   'accuracy_at_least_50_percent': result['accuracy'] >= 0.5,
                   'balanced_accuracy_at_least_50_percent': result['balanced_accuracy'] >= 0.5,
                   'selection_sha256': locked_hash,
                   'bootstrap_95_ci': bootstrap(frames['holdout'], holdout_prediction),
                   'competition_submission_performed': False})
    save_json(REPORTS / 'holdout_metrics.json', result)
    frames['holdout'][['id', 'prompt_id', 'model']].assign(prediction=holdout_prediction).to_csv(
        REPORTS / 'holdout_predictions.csv', index=False)
    pd.DataFrame(classification_report(frames['holdout'].model, holdout_prediction,
                                      labels=classes, output_dict=True, zero_division=0)).T.to_csv(
        REPORTS / 'holdout_per_class.csv')
    pd.DataFrame(confusion_matrix(frames['holdout'].model, holdout_prediction, labels=classes),
                 index=classes, columns=classes).to_csv(REPORTS / 'holdout_confusion.csv')
    print('HOLDOUT_RESULT', json.dumps(result), flush=True)
    run_jobs('final', make_jobs('final', paths, classes, weights, epochs), gpu_count)
    assert digest(lock_path) == locked_hash
    test_scores = read_scores('final', weights, len(frames['test']), classes)
    prediction = labels[combine(test_scores, weights).argmax(axis=1)]
    predictions = pd.DataFrame({'id': frames['test'].id, 'model': prediction})
    assert len(predictions) == len(frames['test']) and predictions.id.is_unique
    predictions.to_parquet(ROOT / 'test_predictions.parquet', index=False)
    save_json(ROOT / 'ensemble_manifest.json', {
        'weights': weights, 'epochs': epochs, 'classes': classes, 'max_length': 384,
        'normalization': 'row-wise centered and divided by std + 1e-6',
        'neural_checkpoints': {name: f'final/{name}/checkpoint' for name in weights if name in NEURAL},
        'classical_directory': 'final/classical' if set(weights) & set(CLASSICAL) else None,
        'inference_source': 'code/predict_ensemble.py', 'test_is_unlabelled': True,
        'competition_submission_performed': False,
    })
    save_json(REPORTS / 'run_summary.json', {
        'status': 'completed', 'total_hours': (time.time() - STARTED) / 3600,
        'holdout': result, 'weights': weights, 'test_rows_predicted': len(predictions),
        'competition_submission_performed': False,
    })
    print(f'COMPLETED: accuracy={result["accuracy"]:.2%}, '
          f'balanced_accuracy={result["balanced_accuracy"]:.2%}; no submissions.', flush=True)


if __name__ == '__main__':
    try:
        main()
    except Exception as error:
        save_json(REPORTS / 'run_summary.json', {'status': 'failed', 'error': repr(error),
                                               'competition_submission_performed': False})
        raise
