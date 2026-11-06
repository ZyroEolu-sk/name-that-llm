"""Private Kaggle-only artifact and unlabelled topic-group audit.

No classifier is fitted; author labels are not used for cluster calibration.
This is an original diagnostic, not an adaptation of a public notebook.
"""
from pathlib import Path
import importlib.metadata
import json
import time
import zipfile

import numpy as np
import pandas as pd
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import adjusted_rand_score


ROOT = Path('/kaggle/input')
OUT = Path('/kaggle/working')
assert ROOT.is_dir(), 'Run this diagnostic only in Kaggle.'
STARTED = time.monotonic()
REPORT = {
    'purpose': 'Inspect reusable artifact provenance and evaluate text-only topic grouping.',
    'execution': 'Kaggle CPU only',
    'classifiers_trained': False,
    'full_ensemble_accuracy_claim': None,
    'versions': {name: importlib.metadata.version(name) for name in ['numpy', 'pandas', 'scipy', 'scikit-learn']},
}


def json_value(value):
    if isinstance(value, np.generic):
        return value.item()
    raise TypeError(type(value).__name__)


def save():
    REPORT['seconds'] = time.monotonic() - STARTED
    (OUT / 'audit_summary.json').write_text(json.dumps(REPORT, indent=2, default=json_value) + '\n')


def one(name):
    paths = sorted(ROOT.rglob(name))
    if len(paths) != 1:
        raise RuntimeError(f'Expected exactly one {name}, found {paths}')
    return paths[0]


def inspect_npz(path):
    summary = {'path': str(path), 'size_bytes': path.stat().st_size, 'arrays': {}}
    with zipfile.ZipFile(path) as zipped, np.load(path, allow_pickle=False) as arrays:
        for filename in zipped.namelist():
            if not filename.endswith('.npy'):
                continue
            name = filename[:-4]
            with zipped.open(filename) as stream:
                version = np.lib.format.read_magic(stream)
                shape, fortran, dtype = np.lib.format._read_array_header(stream, version)
            detail = {'shape': shape, 'dtype': str(dtype), 'object_array': bool(dtype.hasobject)}
            if dtype.hasobject:
                detail['note'] = 'Object payload deliberately not unpickled.'
            else:
                array = arrays[name]
                flat = array.ravel()
                if np.issubdtype(dtype, np.number):
                    sample = flat[::max(1, flat.size // 200000)]
                    finite = np.isfinite(sample)
                    detail.update(sample_size=len(sample), sampled_finite_fraction=float(finite.mean()) if len(sample) else None)
                    if finite.any():
                        values = sample[finite]
                        detail.update(sampled_min=float(values.min()), sampled_max=float(values.max()),
                                      sampled_mean=float(values.mean()), sampled_std=float(values.std()))
                    if array.size <= 100:
                        detail['values'] = array.tolist()
                elif dtype.kind in 'US':
                    detail['sample_values'] = flat[:20].tolist()
                    detail['unique_count'] = len(np.unique(flat))
                del array
            summary['arrays'][name] = detail
    return summary


REPORT['light_members'] = inspect_npz(one('light_members.npz'))
print('LIGHT_MEMBERS', json.dumps(REPORT['light_members'], default=json_value), flush=True)
save()

metadata = {}
for path in sorted(ROOT.rglob('*.json')):
    if path.stat().st_size > 20000 or any(x in path.name for x in ('tokenizer', 'tokens', 'vocab')):
        continue
    if path.name not in {'meta.json', 'fusion.json', 'svc_report.json', 'source_credits.json', 'config.json', 'dataset-metadata.json', 'adapter_config.json', 'runtime_manifest.json'}:
        continue
    try:
        item = json.loads(path.read_text())
        if path.name == 'config.json':
            fields = ['architectures', 'model_type', 'num_labels', 'id2label', '_name_or_path', 'transformers_version', 'hidden_size', 'num_hidden_layers']
            item = {key: item[key] for key in fields if key in item}
        metadata[str(path)] = item
    except (ValueError, OSError) as error:
        metadata[str(path)] = {'read_error': str(error)}
REPORT['metadata'] = metadata
print('METADATA_FILES', json.dumps(list(metadata)), flush=True)
save()

pool = pd.read_parquet(one('pool_v4.parquet'))
pool_summary = {'rows': len(pool), 'columns': {name: str(dtype) for name, dtype in pool.dtypes.items()}}
for column in pool.columns:
    if column in {'text', 'prompt', 'response', 'instruction', 'completion'}:
        continue
    nunique = int(pool[column].nunique())
    if nunique <= 150 or any(token in column.lower() for token in ['source', 'model', 'dataset', 'provider', 'origin', 'label', 'fold']):
        pool_summary[column] = {'unique_count': nunique, 'top_counts': pool[column].astype(str).value_counts().head(60).to_dict()}
REPORT['public_pool'] = pool_summary
print('PUBLIC_POOL', json.dumps(pool_summary, default=json_value), flush=True)
del pool
save()

official_dirs = [ROOT / 'competitions/name-that-llm', ROOT / 'name-that-llm']
official = [path for path in official_dirs if (path / 'train.csv').is_file()]
assert len(official) == 1, official
train = pd.read_csv(official[0] / 'train.csv', dtype=str)
# Explicitly remove model labels before any clustering or parameter selection.
train = train[['id', 'text', 'prompt_id']].copy()
assert train['id'].is_unique and train['text'].notna().all()
prompts = np.array(sorted(train.prompt_id.unique()))
np.random.default_rng(20261027).shuffle(prompts)
prompt_splits = np.array_split(prompts, 3)
thresholds = [.85, .88, .90, .92]
records = []


def score_groups(truth, groups):
    true_same = truth[:, None] == truth[None, :]
    pred_same = groups[:, None] == groups[None, :]
    triangle = np.triu(np.ones(true_same.shape, dtype=bool), 1)
    true_pairs = int((true_same & triangle).sum())
    predicted_pairs = int((pred_same & triangle).sum())
    correct_pairs = int((true_same & pred_same & triangle).sum())
    precision = correct_pairs / max(1, predicted_pairs)
    recall = correct_pairs / max(1, true_pairs)
    sizes = np.bincount(groups)[groups]
    return {'pair_precision': precision, 'pair_recall': recall,
            'pair_f1': 2 * precision * recall / max(1e-12, precision + recall),
            'ari': adjusted_rand_score(truth, groups),
            'predicted_pair_count': predicted_pairs, 'correct_pair_count': correct_pairs,
            'eligible_centered_fraction': float(((sizes >= 2) & (sizes <= 18)).mean()),
            'overlarge_cluster_fraction': float((sizes > 18).mean()),
            'singleton_fraction': float((sizes == 1).mean())}


for split_id, split_prompts in enumerate(prompt_splits):
    whole = train[train.prompt_id.isin(split_prompts)].copy()
    for retained in [1.0, .6, .3]:
        rng = np.random.default_rng(20261027 + split_id)
        selected = whole if retained == 1 else whole[rng.random(len(whole)) < retained]
        texts = selected.text.tolist()
        truth = selected.prompt_id.to_numpy()
        features = TfidfVectorizer(stop_words='english', sublinear_tf=True).fit_transform(texts)
        distances = np.clip(1 - (features @ features.T).toarray(), 0, None)
        np.fill_diagonal(distances, 0)
        tree = linkage(squareform(distances, checks=False), method='average')
        for threshold in thresholds:
            groups = fcluster(tree, threshold, criterion='distance')
            record = {'split': split_id, 'role': 'calibration' if split_id == 0 else 'evaluation',
                      'retained_fraction': retained, 'rows': len(selected),
                      'prompts': selected.prompt_id.nunique(), 'distance_threshold': threshold,
                      **score_groups(truth, groups)}
            records.append(record)
            print('CLUSTER_RESULT', json.dumps(record), flush=True)

table = pd.DataFrame(records)
table.to_csv(OUT / 'cluster_diagnostics.csv', index=False)
calibration = table[table.split == 0].groupby('distance_threshold').pair_f1.mean()
selected_threshold = float(calibration.idxmax())
comparison = table[(table.split != 0) & table.distance_threshold.isin([.85, selected_threshold])]
REPORT['clustering'] = {
    'seed': 20261027, 'split_prompt_ids': [part.tolist() for part in prompt_splits],
    'selection': 'Maximum mean pair F1 across full and randomly thinned batches in calibration prompts only.',
    'selected_threshold': selected_threshold,
    'records': records,
    'evaluation_means': comparison.groupby('distance_threshold')[['pair_precision', 'pair_recall', 'pair_f1', 'ari']].mean().to_dict('index'),
    'limitations': [
        'These are topic-clustering diagnostics, not author-classification accuracy.',
        'Prompt IDs are used only to evaluate grouping; grouping uses text alone.',
        'All candidate thresholds and thinning scenarios are reported.',
        'A random missing-row simulation may differ from the hidden-test distribution.',
        'No hard assignment of one author per topic is made.',
    ],
}
save()
print('AUDIT_COMPLETE', json.dumps({'selected_threshold': selected_threshold, 'seconds': REPORT['seconds']}), flush=True)
