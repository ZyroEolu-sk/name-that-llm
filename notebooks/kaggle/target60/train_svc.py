"""Train the four-view SVC used in the public 0.627 recipe.

Adapted from Nishant Dahal's two-stage-lora-part-two (Kaggle), and
mrpicklerick/ntl-0-627-encoder-ratio-6-to-1; see their notebook code licenses.
The public pool has separate data licenses; see notebook attribution.
This file does not contact Kaggle or submit predictions.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
from pathlib import Path
import re
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

LABELS = ['gpt-5.5', 'gpt-5.6-luna', 'gpt-5.6-sol', 'gpt-5.6-terra',
          'gpt-6-astra', 'gemini-3.1-pro-preview', 'gemini-3.6-flash',
          'gemini-3.7-flash', 'gemini-3.8-flash', 'claude-opus-4-6',
          'claude-opus-4-8', 'claude-opus-5', 'claude-sonnet-5',
          'claude-fable-5', 'qwen3.8-max', 'glm-5.3', 'glm-5.3-flash', 'kimi-k3']
SMALL_WORDS = set('a an the and or but if while although because as so than that which who whom whose this these those it its they them their theirs he him his she her hers we us our ours you your yours i me my mine in on at to from with without for of by over under between through into about is are was were be been being have has had do does did can could will would shall should may might must not no nor all any some each every both either neither other another such only also just very too more most less least here there when where why how what whether then now still yet even much many few little'.split())
VIEWS = [('char', 3, 5, 250000, 1.0), ('word', 1, 3, 180000, .7),
         ('shape', 2, 6, 60000, .5), ('small', 1, 3, 50000, .5)]


def prepare(texts, view):
    if view == 'shape':
        return [re.sub(r'[^\W\d_]+', lambda m: 'X' if m[0].isupper() else 'x', t) for t in texts]
    if view == 'small':
        return [' '.join(w.lower() if w.lower() in SMALL_WORDS or not w.isalnum() else 'CONTENT'
                         for w in re.findall(r'\w+|[^\w\s]', t)) for t in texts]
    return texts


def fit_model(texts, labels):
    matrices, vectors = [], []
    for view, lo, hi, limit, weight in VIEWS:
        analyzer = 'char' if view == 'shape' else 'word' if view == 'small' else view
        options = dict(analyzer=analyzer, ngram_range=(lo, hi), lowercase=False,
                       sublinear_tf=True, min_df=2, max_features=limit, dtype=np.float32)
        if analyzer == 'word':
            options['token_pattern'] = r'(?u)\b\w+\b|[^\w\s]'
        vec = TfidfVectorizer(**options)
        mat = vec.fit_transform(prepare(texts, view)) * weight
        matrices.append(mat)
        vectors.append((view, weight, vec))
        print(f'SVC view={view} rows={mat.shape[0]} columns={mat.shape[1]}', flush=True)
    X = hstack(matrices, format='csr')
    del matrices
    gc.collect()
    classifier = LinearSVC(C=.5, random_state=42, max_iter=5000, class_weight='balanced')
    classifier.fit(X, np.asarray(labels, dtype=np.int64))
    assert np.array_equal(classifier.classes_, np.arange(len(LABELS)))
    return {'vectors': vectors, 'classifier': classifier, 'labels': LABELS, 'views': VIEWS}


def predict(model, texts):
    arrays = [vec.transform(prepare(texts, view)) * weight for view, weight, vec in model['vectors']]
    result = model['classifier'].decision_function(hstack(arrays, format='csr'))
    assert result.shape == (len(texts), len(LABELS)) and np.isfinite(result).all()
    return result


def clean_validation_pool(pool, official, threshold=.30):
    """Exclude external passages near ANY official passage, before the split.

    This uses no official labels, but it cannot certify that public generation
    prompts were unrelated. The component metric retains that limitation.
    """
    vec = TfidfVectorizer(stop_words='english', sublinear_tf=True, dtype=np.float32)
    X = vec.fit_transform(official.text.tolist())
    keep = np.ones(len(pool), dtype=bool)
    for start in range(0, len(pool), 1000):
        texts = pool.text.iloc[start:start + 1000].tolist()
        similarity = vec.transform(texts) @ X.T
        maximum = np.asarray(similarity.max(axis=1).toarray()).ravel()
        keep[start:start + len(texts)] = maximum < threshold
    print(f'Validation pool: retained {keep.sum()}/{len(pool)}; content cosine <{threshold}', flush=True)
    return pool.loc[keep].reset_index(drop=True)


def encode(frame):
    y = frame.model.map({name: i for i, name in enumerate(LABELS)})
    assert y.notna().all(), 'Unknown model label in data'
    return y.to_numpy(dtype=np.int64)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--train-csv', required=True)
    parser.add_argument('--test-csv', required=True)
    parser.add_argument('--pool-parquet', required=True)
    parser.add_argument('--output-dir', required=True)
    parser.add_argument('--validate', action='store_true')
    args = parser.parse_args()
    started = time.time()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(args.train_csv, dtype=str, keep_default_na=False)
    test = pd.read_csv(args.test_csv, dtype=str, keep_default_na=False)
    pool = pd.read_parquet(args.pool_parquet)
    assert {'id', 'text', 'prompt_id', 'model'}.issubset(train.columns)
    assert {'id', 'text'}.issubset(test.columns) and 'model' not in test.columns
    assert train.id.is_unique and test.id.is_unique
    assert set(train.id).isdisjoint(test.id)
    assert set(train.model) == set(LABELS) and len(train) == 2699
    assert train.text.str.strip().ne('').all() and test.text.str.strip().ne('').all()
    assert pool[['text', 'model']].notna().all().all()
    pool = pool[['text', 'model']].astype(str)
    assert len(pool) == 75783, 'Public corpus version differs from the reviewed recipe'
    y, pool_y = encode(train), encode(pool)
    report = {'status': 'started', 'official_rows': len(train), 'public_rows': len(pool),
              'test_rows': len(test), 'train_sha256': sha256(args.train_csv),
              'pool_sha256': sha256(args.pool_parquet), 'classes': LABELS,
              'source': 'nishantdahal/two-stage-lora-part-two',
              'official_data_used_for_training': True, 'ids_as_features': False,
              'competition_submission_performed': False}
    if args.validate:
        clean = clean_validation_pool(pool, train)
        fit, val = next(GroupShuffleSplit(n_splits=1, test_size=.2, random_state=20261023)
                        .split(train, y, train.prompt_id))
        assert set(train.iloc[fit].prompt_id).isdisjoint(train.iloc[val].prompt_id)
        split = train[['id', 'prompt_id', 'model']].copy()
        split['partition'] = 'fit'
        split.loc[val, 'partition'] = 'validation'
        split.to_csv(out / 'svc_validation_split.csv', index=False)
        print('Training SVC component validation; no pretrained neural model participates.', flush=True)
        model = fit_model(train.text.iloc[fit].tolist() + clean.text.tolist(), np.r_[y[fit], encode(clean)])
        scores = predict(model, train.text.iloc[val].tolist())
        prediction = scores.argmax(1)
        report['svc_component_validation'] = {
            'accuracy': float(accuracy_score(y[val], prediction)),
            'balanced_accuracy': float(balanced_accuracy_score(y[val], prediction)),
            'rows': len(val), 'prompts': int(train.prompt_id.iloc[val].nunique()),
            'clean_public_rows': len(clean), 'random_state': 20261023,
            'not_full_ensemble_validation': True,
            'limitation': 'Public corpus provenance is inherited; cosine filtering cannot certify prompt independence.',
            'full_fit_difference': 'Final fit restores the full public pool to reproduce the published recipe.'}
        np.savez_compressed(out / 'svc_validation.npz', ids=train.id.iloc[val].to_numpy(dtype=str),
                            y=y[val], logits=scores, labels=np.array(LABELS))
        print('SVC_COMPONENT_VALIDATION', json.dumps(report['svc_component_validation']), flush=True)
        del model, scores, clean
        gc.collect()
    print('Training final SVC with every official training row and the public pool.', flush=True)
    model = fit_model(train.text.tolist() + pool.text.tolist(), np.r_[y, pool_y])
    scores = predict(model, test.text.tolist())
    model_path = out / 'svc_model.joblib'
    joblib.dump(model, model_path, compress=3)
    del model
    gc.collect()
    restored = joblib.load(model_path)
    np.testing.assert_allclose(predict(restored, test.text.tolist()), scores, rtol=1e-7, atol=1e-8)
    np.savez_compressed(out / 'svc_test_logits.npz', logits=scores, labels=np.array(LABELS),
                        ids=test.id.to_numpy(dtype=str))
    report.update(status='completed', full_fit_rows=len(train) + len(pool),
                  saved_model_bytes=model_path.stat().st_size,
                  saved_model_sha256=sha256(model_path), reload_verified=True,
                  seconds=time.time() - started)
    (out / 'svc_report.json').write_text(json.dumps(report, indent=2) + '\n')
    print('SVC_TRAINING_COMPLETE', json.dumps(report), flush=True)


if __name__ == '__main__':
    main()
