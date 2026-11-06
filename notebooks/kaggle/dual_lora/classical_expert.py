"""Standalone CPU attribution expert; run ``python classical_expert.py --job job.json``.

Training job: train_csv, validation_csv (or null), predict_csv (or null),
output_dir, classes (ordered labels), seed. No project imports are required.
Inference-only job: model_path, predict_csv, output_dir, optionally classes.

Artifacts: classical_model.joblib, a copy of this inference helper,
{validation,predict}_scores_{nb_svm,text_svm,style,style_rbf}.npy, row manifests,
and summary.json. Scores follow the exact requested class order; they are
uncalibrated margins, or log probabilities for the histogram boosting model.
The joblib contains only sklearn objects, NumPy arrays and built-in containers,
so loading it does not depend on a custom class or a ``__main__`` pickle path.
Use this helper's load_bundle()/predict_scores() for subsequent inference.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import string
import time
from collections import Counter

# Set limits before importing NumPy/scikit-learn in this dedicated CPU worker.
for _variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[_variable] = "2"

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score
from sklearn.pipeline import FeatureUnion, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from threadpoolctl import threadpool_limits


SCHEMA_VERSION = 1
COMPONENTS = ("nb_svm", "text_svm", "style", "style_rbf")
CLASSICAL_WEIGHTS = {"nb_svm": 0.25, "text_svm": 0.25, "style": 0.50}
FUNCTION_WORDS = tuple(sorted(ENGLISH_STOP_WORDS))
PUNCTUATION = string.punctuation + "—–“”‘’…\n\t"


def style_features(texts):
    """The established project style representation, fitted without labels."""
    rows = []
    for text in texts:
        words = re.findall(r"\b\w+\b", text)
        n_words, n_chars = max(1, len(words)), max(1, len(text))
        counts = Counter(word.lower() for word in words)
        word_lengths = np.array([len(word) for word in words] or [0])
        sentences = [part for part in re.split(r"[.!?]+\s+", text) if part.strip()]
        sentence_lengths = [len(re.findall(r"\b\w+\b", part)) for part in sentences] or [0]
        row = [
            np.log1p(n_words), np.log1p(n_chars), len(sentences),
            word_lengths.mean(), word_lengths.std(),
            np.mean(sentence_lengths), np.std(sentence_lengths),
            len(counts) / n_words,
            sum(word[0].isupper() for word in words) / n_words,
            sum(word.isupper() for word in words) / n_words,
            sum(char.isdigit() for char in text) / n_chars,
            sum(char.isspace() for char in text) / n_chars,
            text.count("\n"), text.count("\n\n"), text.count("  "),
        ]
        row.extend(text.count(mark) / n_words for mark in PUNCTUATION)
        row.extend(np.count_nonzero(word_lengths == length) / n_words for length in range(1, 16))
        row.extend(counts.get(word, 0) / n_words for word in FUNCTION_WORDS)
        letters = Counter(char.lower() for char in text if char.isalpha())
        row.extend(letters.get(char, 0) / n_chars for char in string.ascii_lowercase)
        rows.append(row)
    return np.asarray(rows, dtype=np.float32)


def make_text_features():
    return FeatureUnion([
        ("word", TfidfVectorizer(
            ngram_range=(1, 2), min_df=2, max_features=80000, sublinear_tf=True,
            token_pattern=r"(?u)\b\w+\b|[^\w\s]", lowercase=False, dtype=np.float32,
        )),
        ("char", TfidfVectorizer(
            analyzer="char", min_df=3, lowercase=False, sublinear_tf=True,
            ngram_range=(1, 5), max_features=150000, dtype=np.float32,
        )),
    ], n_jobs=1)


def _validate_classes(classes):
    if not isinstance(classes, list) or len(classes) < 3:
        raise ValueError("classes must be an ordered list of at least three labels")
    if any(not isinstance(label, str) or not label.strip() for label in classes):
        raise ValueError("classes must contain non-empty strings")
    if len(set(classes)) != len(classes):
        raise ValueError("classes contains duplicates")
    return list(classes)


def read_frame(path, *, labelled):
    frame = pd.read_csv(path, dtype=str, keep_default_na=False)
    required = {"id", "text"} | ({"prompt_id", "model"} if labelled else set())
    if not required.issubset(frame.columns):
        raise ValueError(f"Missing columns in {path}: {sorted(required - set(frame.columns))}")
    if frame.empty:
        raise ValueError(f"Empty input: {path}")
    for name in required:
        if not frame[name].str.strip().ne("").all():
            raise ValueError(f"Empty {name} values in {path}")
    if frame.id.duplicated().any():
        raise ValueError(f"Duplicate IDs in {path}")
    return frame.reset_index(drop=True)


def _check_split(train, validation):
    for column in ("id", "prompt_id"):
        if set(train[column]) & set(validation[column]):
            raise ValueError(f"Training/validation overlap in {column}")


def _check_labels(frame, classes, *, require_all):
    actual, expected = set(frame.model), set(classes)
    if actual - expected or (require_all and actual != expected):
        raise ValueError("Input labels do not match the requested classes")


def fit_bundle(texts, labels, classes, seed):
    """Fit each vocabulary/scaler/classifier on the training rows only."""
    started = time.monotonic()
    texts, labels = list(texts), np.asarray(labels)
    features = make_text_features()
    matrix = features.fit_transform(texts).tocsr()
    svm = LinearSVC(C=0.3, class_weight="balanced", dual="auto",
                    random_state=seed, max_iter=5000).fit(matrix, labels)
    coefficients, intercepts = [], []
    for label in classes:
        positive = labels == label
        p = np.asarray(matrix[positive].sum(axis=0)).ravel() + 1.0
        q = np.asarray(matrix[~positive].sum(axis=0)).ravel() + 1.0
        ratio = np.log((p / p.sum()) / (q / q.sum()))
        binary = LinearSVC(C=1.0, dual="auto", max_iter=5000, random_state=seed)
        binary.fit(matrix.multiply(ratio).tocsr(), positive)
        coefficients.append(binary.coef_.ravel() * ratio)
        intercepts.append(binary.intercept_[0])
    del matrix
    style_matrix = style_features(texts)
    style = HistGradientBoostingClassifier(
        max_iter=200, max_leaf_nodes=7, learning_rate=0.08,
        l2_regularization=3.0, early_stopping=False, random_state=seed,
    ).fit(style_matrix, labels)
    # A small (roughly 2,700-row) nonlinear style model is cheap on CPU and
    # complements character/word margins without another GPU training run.
    style_rbf = make_pipeline(StandardScaler(), SVC(C=10, gamma="scale"))
    style_rbf.fit(style_matrix, labels)
    bundle = {
        "schema_version": SCHEMA_VERSION,
        "classes": list(classes),
        "components": COMPONENTS,
        "features": features,
        "nb_coef": np.vstack(coefficients),
        "nb_intercept": np.asarray(intercepts),
        "text_svm": svm,
        "style": style,
        "style_rbf": style_rbf,
        "style_function_words": FUNCTION_WORDS,
        "versions": {"sklearn": sklearn.__version__, "numpy": np.__version__,
                     "joblib": joblib.__version__},
        "seed": int(seed),
        "training_rows": len(texts),
        "fit_seconds": time.monotonic() - started,
    }
    return bundle


def load_bundle(path):
    """Load a trusted artifact produced by this helper (joblib uses pickle)."""
    bundle = joblib.load(path)
    if bundle.get("schema_version") != SCHEMA_VERSION:
        raise ValueError("Unsupported classical artifact schema")
    _validate_classes(bundle["classes"])
    if tuple(bundle["components"]) != COMPONENTS:
        raise ValueError("Unexpected classical components")
    if tuple(bundle["style_function_words"]) != FUNCTION_WORDS:
        raise ValueError("Style vocabulary differs; use the recorded sklearn version")
    return bundle


def _align(scores, model_classes, classes):
    index = {str(label): position for position, label in enumerate(model_classes)}
    if set(index) != set(classes):
        raise ValueError("Fitted classifier classes do not match the artifact")
    return np.asarray(scores)[:, [index[label] for label in classes]]


def predict_scores(bundle, texts):
    """Return four finite score matrices in the bundle's exact class order."""
    texts = [texts] if isinstance(texts, str) else list(texts)
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Prediction requires non-empty text strings")
    classes = bundle["classes"]
    if not texts:
        return {name: np.empty((0, len(classes))) for name in COMPONENTS}
    matrix = bundle["features"].transform(texts).tocsr()
    features = style_features(texts)
    scores = {
        "nb_svm": np.asarray(matrix @ bundle["nb_coef"].T) + bundle["nb_intercept"],
        "text_svm": _align(bundle["text_svm"].decision_function(matrix),
                           bundle["text_svm"].classes_, classes),
        "style": _align(np.log(np.clip(bundle["style"].predict_proba(features), 1e-6, 1)),
                        bundle["style"].classes_, classes),
        "style_rbf": _align(bundle["style_rbf"].decision_function(features),
                            bundle["style_rbf"].classes_, classes),
    }
    for name, values in scores.items():
        if values.shape != (len(texts), len(classes)) or not np.isfinite(values).all():
            raise FloatingPointError(f"Invalid {name} prediction scores")
    return scores


def normalize_scores(scores):
    scores = np.asarray(scores)
    return (scores - scores.mean(axis=1, keepdims=True)) / (scores.std(axis=1, keepdims=True) + 1e-6)


def metric_report(scores, labels, classes):
    candidates = dict(scores)
    candidates["classical"] = sum(weight * normalize_scores(scores[name])
                                  for name, weight in CLASSICAL_WEIGHTS.items())
    report = {}
    for name, values in candidates.items():
        prediction = np.asarray(classes)[values.argmax(axis=1)]
        report[name] = {
            "accuracy": float(accuracy_score(labels, prediction)),
            "balanced_accuracy": float(balanced_accuracy_score(labels, prediction)),
            "macro_f1": float(f1_score(labels, prediction, labels=classes,
                                       average="macro", zero_division=0)),
        }
    return report


def _write_scores(output, prefix, scores, frame):
    for name, values in scores.items():
        np.save(output / f"{prefix}_scores_{name}.npy", values, allow_pickle=False)
    columns = [name for name in ("id", "prompt_id") if name in frame]
    if prefix == "validation":
        columns.append("model")
    frame[columns].to_csv(output / f"{prefix}_rows.csv", index=False)


def _file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def run_job(job):
    started = time.monotonic()
    output = Path(job["output_dir"])
    output.mkdir(parents=True, exist_ok=True)
    validation = None
    train = None
    prediction = read_frame(job["predict_csv"], labelled=False) if job.get("predict_csv") else None
    if job.get("model_path"):
        if job.get("train_csv") or job.get("validation_csv"):
            raise ValueError("Inference-only jobs cannot include train/validation CSVs")
        bundle = load_bundle(job["model_path"])
        classes = bundle["classes"]
        if job.get("classes") is not None and job["classes"] != classes:
            raise ValueError("Requested classes do not match the saved artifact order")
        if prediction is None:
            raise ValueError("Inference-only jobs require predict_csv")
        model_path = Path(job["model_path"])
        sanity = {"passed": True, "rows": 0, "note": "inference from saved artifact"}
    else:
        classes = _validate_classes(job["classes"])
        train = read_frame(job["train_csv"], labelled=True)
        _check_labels(train, classes, require_all=True)
        if job.get("validation_csv"):
            validation = read_frame(job["validation_csv"], labelled=True)
            _check_split(train, validation)
            _check_labels(validation, classes, require_all=False)
        if prediction is not None and set(train.id) & set(prediction.id):
            raise ValueError("Training/prediction ID overlap")
        bundle = fit_bundle(train.text, train.model, classes, int(job.get("seed", 42)))
        model_path = output / "classical_model.joblib"
        joblib.dump(bundle, model_path, compress=3)
        probe = (validation if validation is not None else train).text.iloc[:32].tolist()
        before = predict_scores(bundle, probe)
        bundle = load_bundle(model_path)
        after = predict_scores(bundle, probe)
        for name in COMPONENTS:
            np.testing.assert_allclose(before[name], after[name], rtol=0, atol=0,
                                       err_msg=f"Reload changed {name} scores")
        sanity = {"passed": True, "rows": len(probe), "exact_score_equality": True}
        train[["id", "prompt_id", "model"]].to_csv(output / "training_rows.csv", index=False)
    summary = {
        "schema_version": SCHEMA_VERSION,
        "mode": "inference" if job.get("model_path") else "train",
        "classes": classes,
        "components": list(COMPONENTS),
        "score_semantics": "uncalibrated margins; style uses clipped log probabilities",
        "classical_weights": CLASSICAL_WEIGHTS,
        "model_path": str(model_path),
        "versions": bundle["versions"],
        "seed": bundle["seed"],
        "train_rows": bundle["training_rows"],
        "validation_rows": 0 if validation is None else len(validation),
        "predict_rows": 0 if prediction is None else len(prediction),
        "fit_seconds": bundle["fit_seconds"],
        "reload_sanity": sanity,
        "input_sha256": {name: _file_hash(job[name]) for name in
                         ("train_csv", "validation_csv", "predict_csv") if job.get(name)},
        "validation_metrics": {},
    }
    if validation is not None:
        scores = predict_scores(bundle, validation.text)
        _write_scores(output, "validation", scores, validation)
        summary["validation_metrics"] = metric_report(scores, validation.model, classes)
    if prediction is not None:
        _write_scores(output, "predict", predict_scores(bundle, prediction.text), prediction)
    own_path = Path(__file__).resolve()
    destination = (output / "classical_expert.py").resolve()
    if own_path != destination:
        shutil.copy2(own_path, destination)
    summary["helper_sha256"] = _file_hash(destination)
    summary["seconds"] = time.monotonic() - started
    (output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--job", required=True, type=Path, help="Path to a JSON job specification")
    arguments = parser.parse_args()
    job = json.loads(arguments.job.read_text(encoding="utf-8"))
    with threadpool_limits(limits=2):
        run_job(job)


if __name__ == "__main__":
    main()
