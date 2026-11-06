"""Private, Kaggle-only domain adaptation of our Target60 sparse classifier.

The four feature views and label order are inherited from our Target60 notebook,
which credits Nishant Dahal and Pickle Rick. This experiment adds independently
implemented domain weighting, repeated prompt validation and paired uncertainty.
It does not submit to Kaggle or train any public neural checkpoint.
"""
from __future__ import annotations

import argparse
import gc
import hashlib
from importlib import metadata
import json
from pathlib import Path
import shutil
import time

import joblib
import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import accuracy_score, balanced_accuracy_score
from sklearn.model_selection import GroupShuffleSplit
from sklearn.svm import LinearSVC

from target60_features import LABELS, VIEWS, prepare, encode, clean_validation_pool, predict


SEEDS = [20261027, 20261028, 20261029]
CANDIDATES = {
    "baseline": {"official_weight": 1.0, "class_balance": "pooled"},
    "official4": {"official_weight": 4.0, "class_balance": "pooled"},
    "official12": {"official_weight": 12.0, "class_balance": "pooled"},
    "official4_domain": {"official_weight": 4.0, "class_balance": "separate_smoothed", "smoothing": 100.0},
}


def fingerprint(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def dump(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n", encoding="utf-8")


def vectorize(fit_texts, validation_texts):
    """Vocabularies see fit rows only, never held-out official text."""
    train_parts, validation_parts, vectors = [], [], []
    for view, lo, hi, limit, weight in VIEWS:
        analyzer = "char" if view == "shape" else "word" if view == "small" else view
        options = dict(analyzer=analyzer, ngram_range=(lo, hi), lowercase=False,
                       sublinear_tf=True, min_df=2, max_features=limit, dtype=np.float32)
        if analyzer == "word":
            options["token_pattern"] = r"(?u)\b\w+\b|[^\w\s]"
        vectorizer = TfidfVectorizer(**options)
        train_parts.append(vectorizer.fit_transform(prepare(fit_texts, view)) * weight)
        validation_parts.append(vectorizer.transform(prepare(validation_texts, view)) * weight)
        vectors.append((view, weight, vectorizer))
        print("FEATURE", view, train_parts[-1].shape, flush=True)
    train_matrix = hstack(train_parts, format="csr")
    validation_matrix = hstack(validation_parts, format="csr")
    del train_parts, validation_parts
    gc.collect()
    return train_matrix, validation_matrix, vectors


def fit_classifier(matrix, targets, official_count, config):
    weights = np.ones(len(targets), dtype=np.float64)
    weights[:official_count] = config["official_weight"]
    balance = "balanced"
    if config["class_balance"] == "separate_smoothed":
        # Normalize each data source separately so rare external classes do not
        # also amplify official examples of those classes. Additive smoothing
        # limits sensitivity to the size of rare public-corpus classes.
        balance = None
        k = len(LABELS)
        official_y, public_y = targets[:official_count], targets[official_count:]
        official_n = np.bincount(official_y, minlength=k)
        public_n = np.bincount(public_y, minlength=k)
        official_scale = official_count / (k * np.maximum(official_n, 1))
        public_scale = (len(public_y) + k * config["smoothing"]) / (k * (public_n + config["smoothing"]))
        public_weights = public_scale[public_y]
        public_weights /= public_weights.mean()
        weights[:official_count] *= official_scale[official_y]
        weights[official_count:] = public_weights
    classifier = LinearSVC(C=.5, random_state=42, max_iter=5000,
                           class_weight=balance)
    classifier.fit(matrix, targets, sample_weight=weights)
    if not np.array_equal(classifier.classes_, np.arange(len(LABELS))):
        raise ValueError("Classifier label order differs")
    return classifier


def prompt_bootstrap(predictions, candidate, repetitions=4000):
    """Paired prompt bootstrap, preserving all repeated-split observations.

    Each occurrence gets its fold/class balanced-accuracy contribution. A prompt
    sampled twice carries all of its occurrences twice, retaining dependence
    from overlapping repeated holdouts rather than treating rows as independent.
    """
    groups = np.unique(predictions.prompt_id.to_numpy())
    denominator, numerator = [], []
    for seed, frame in predictions.groupby("seed"):
        counts = np.bincount(frame.y.to_numpy(), minlength=len(LABELS))
        row_weight = 1.0 / (len(SEEDS) * len(LABELS) * counts[frame.y.to_numpy()])
        delta = ((frame[candidate].to_numpy() == frame.y.to_numpy()).astype(float)
                 - (frame.baseline.to_numpy() == frame.y.to_numpy()).astype(float))
        work = pd.DataFrame({"prompt_id": frame.prompt_id.to_numpy(), "weight": row_weight,
                             "gain": row_weight * delta}).groupby("prompt_id").sum()
        denominator.append(work.weight.reindex(groups, fill_value=0).to_numpy())
        numerator.append(work.gain.reindex(groups, fill_value=0).to_numpy())
    denominator = np.sum(denominator, axis=0)
    numerator = np.sum(numerator, axis=0)
    rng = np.random.default_rng(20261027)
    sampled = rng.integers(0, len(groups), size=(repetitions, len(groups)))
    differences = numerator[sampled].sum(axis=1) / denominator[sampled].sum(axis=1)
    return {"mean_difference": float(numerator.sum() / denominator.sum()),
            "ci95": np.quantile(differences, [.025, .975]).tolist(),
            "probability_positive": float(np.mean(differences > 0)),
            "repetitions": repetitions, "unique_validation_prompts": len(groups),
            "unit": "prompt, with all its repeated-split occurrences",
            "limitation": "Conditional on these fitted models and selected candidate; not selection-adjusted and not leaderboard accuracy."}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resume-validation-root", type=Path,
                        help="Kaggle-mounted, hash-checked predictions from the same private experiment")
    args = parser.parse_args()
    if not Path("/kaggle/input").is_dir() or not Path("/kaggle/working").is_dir():
        raise RuntimeError("This experiment must execute only on Kaggle.")
    start = time.time()
    root, out = Path("/kaggle/input"), Path("/kaggle/working/domain_svc")
    out.mkdir(parents=True, exist_ok=True)
    official_paths = [root / "competitions/name-that-llm", root / "name-that-llm"]
    official_paths = [path for path in official_paths if (path / "train.csv").is_file()]
    pools = list(root.rglob("pool_v4.parquet"))
    if len(official_paths) != 1 or len(pools) != 1:
        raise ValueError(f"Ambiguous inputs: {official_paths}, {pools}")
    train_path, test_path = official_paths[0] / "train.csv", official_paths[0] / "test.csv"
    train = pd.read_csv(train_path, dtype=str, keep_default_na=False)
    test = pd.read_csv(test_path, dtype=str, keep_default_na=False)
    pool = pd.read_parquet(pools[0])[["text", "model"]].astype(str)
    assert len(train) == 2699 and len(pool) == 75783
    assert train.id.is_unique and test.id.is_unique
    assert set(train.id).isdisjoint(test.id)
    assert train.text.str.strip().ne("").all()
    y = encode(train)
    clean = clean_validation_pool(pool, train, threshold=.30)
    public_y = encode(clean)
    public_texts = clean.text.tolist()
    report = {"status": "running", "kernel": "kai0806dr/name-that-llm-private-domain-svc",
              "experiment": "official-domain emphasis with separate smoothed class balancing",
              "scope": "SVC only, not the complete Target60 ensemble",
              "seeds": SEEDS, "candidates": CANDIDATES, "official_rows": len(train),
              "public_rows": len(pool), "validation_public_rows": len(clean),
              "validation_pool_cosine_threshold": .30,
              "validation_limitation": "External prompt independence is not guaranteed by cosine filtering. Repeated splits overlap and are used for selection.",
              "final_fit_pool": "same filtered corpus used for validation; do not restore excluded public rows",
              "input_sha256": {"train": fingerprint(train_path), "public_pool": fingerprint(pools[0])},
              "selection_rule": "mean BA gain >=0.003 and positive gain in >=2 of 3 splits; choose highest mean BA",
              "privacy": "private", "internet": False, "executed_on": "Kaggle CPU",
              "competition_submission_performed": False, "results": []}
    dump(out / "experiment_report.json", report)
    frames = []
    completed_seeds = set()
    if args.resume_validation_root is not None:
        source = args.resume_validation_root
        previous = json.loads((source / "experiment_report.json").read_text())
        assert previous["input_sha256"] == report["input_sha256"]
        assert previous["seeds"] == SEEDS and previous["candidates"] == CANDIDATES
        assert previous["validation_public_rows"] == len(clean)
        certificate = json.loads((source / "recovery_manifest.json").read_text())
        assert certificate["source_kernel"] == "kai0806dr/name-that-llm-private-domain-svc/1"
        assert certificate["is_private"] is True
        assert certificate["files"]["experiment_report.json"] == fingerprint(source / "experiment_report.json")
        for seed in SEEDS:
            old_metrics = {entry["candidate"]: entry for entry in previous["results"] if entry["seed"] == seed}
            if set(old_metrics) != set(CANDIDATES):
                raise ValueError("Recovery requires complete validation of every candidate")
            _, validation = next(GroupShuffleSplit(n_splits=1, test_size=.20, random_state=seed)
                                 .split(train, y, train.prompt_id))
            rows = train.iloc[validation][["id", "prompt_id", "model"]].copy()
            rows["seed"], rows["y"] = seed, y[validation]
            filename = f"validation_seed{seed}.npz"
            path = source / filename
            assert certificate["files"][filename] == fingerprint(path)
            with np.load(path, allow_pickle=False) as archive:
                assert archive["ids"].tolist() == rows.id.tolist()
                assert archive["prompt_ids"].tolist() == rows.prompt_id.tolist()
                assert archive["labels"].tolist() == LABELS
                np.testing.assert_array_equal(archive["y"], y[validation])
                for name in CANDIDATES:
                    logits = archive[name]
                    assert logits.shape == (len(rows), len(LABELS)) and np.isfinite(logits).all()
                    prediction = logits.argmax(axis=1)
                    rows[name] = prediction
                    metric = old_metrics[name]
                    np.testing.assert_allclose(metric["balanced_accuracy"], balanced_accuracy_score(y[validation], prediction))
                    np.testing.assert_allclose(metric["accuracy"], accuracy_score(y[validation], prediction))
                    report["results"].append({**metric, "resumed": True})
            shutil.copy2(path, out / filename)
            frames.append(rows)
            completed_seeds.add(seed)
        pd.concat(frames, ignore_index=True).to_csv(out / "validation_predictions.csv", index=False)
        report["validation_reused_from"] = certificate
        dump(out / "experiment_report.json", report)
        print("VALIDATION_RESUMED", sorted(completed_seeds), "No validation model was retrained.", flush=True)
    for seed in SEEDS:
        if seed in completed_seeds:
            continue
        fold_started = time.time()
        fitting, validation = next(GroupShuffleSplit(n_splits=1, test_size=.20, random_state=seed)
                                   .split(train, y, train.prompt_id))
        assert len(set(train.prompt_id.iloc[validation])) == 30
        assert set(train.prompt_id.iloc[fitting]).isdisjoint(train.prompt_id.iloc[validation])
        texts = train.text.iloc[fitting].tolist() + public_texts
        target = np.r_[y[fitting], public_y]
        matrix, valid_matrix, vectors = vectorize(texts, train.text.iloc[validation].tolist())
        del texts
        rows = train.iloc[validation][["id", "prompt_id", "model"]].copy()
        rows["seed"], rows["y"] = seed, y[validation]
        arrays = {"ids": rows.id.to_numpy(dtype=str), "prompt_ids": rows.prompt_id.to_numpy(dtype=str),
                  "y": y[validation], "labels": np.array(LABELS)}
        for name, config in CANDIDATES.items():
            fitted_at = time.time()
            classifier = fit_classifier(matrix, target, len(fitting), config)
            logits = classifier.decision_function(valid_matrix)
            assert logits.shape == (len(validation), len(LABELS)) and np.isfinite(logits).all()
            prediction = logits.argmax(axis=1)
            rows[name] = prediction
            arrays[name] = logits
            metric = {"seed": seed, "candidate": name, "rows": len(validation),
                      "accuracy": float(accuracy_score(y[validation], prediction)),
                      "balanced_accuracy": float(balanced_accuracy_score(y[validation], prediction)),
                      "seconds": time.time() - fitted_at,
                      "max_solver_iterations": int(np.max(classifier.n_iter_))}
            report["results"].append(metric)
            dump(out / "experiment_report.json", report)
            print("VALIDATION", json.dumps(metric), flush=True)
            del classifier
            gc.collect()
        np.savez_compressed(out / f"validation_seed{seed}.npz", **arrays)
        frames.append(rows)
        pd.concat(frames, ignore_index=True).to_csv(out / "validation_predictions.csv", index=False)
        del matrix, valid_matrix, vectors, target, arrays
        gc.collect()
        print("FOLD_FINISHED", seed, time.time() - fold_started, flush=True)

    predictions = pd.concat(frames, ignore_index=True)
    metrics = pd.DataFrame(report["results"])
    pivot = metrics.pivot(index="seed", columns="candidate", values="balanced_accuracy")
    summaries = {}
    for name in CANDIDATES:
        gain = pivot[name] - pivot.baseline
        summaries[name] = {"mean_balanced_accuracy": float(pivot[name].mean()),
                           "fold_balanced_accuracy": pivot[name].tolist(),
                           "mean_gain_vs_baseline": float(gain.mean()),
                           "winning_splits": int((gain > 0).sum()),
                           "eligible": bool(name != "baseline" and gain.mean() >= .003 and int((gain > 0).sum()) >= 2)}
        if name != "baseline":
            summaries[name]["paired_prompt_bootstrap"] = prompt_bootstrap(predictions, name)
    eligible = [name for name, result in summaries.items() if result["eligible"]]
    selected = max(eligible, key=lambda name: summaries[name]["mean_balanced_accuracy"]) if eligible else None
    report.update(comparison=summaries, selected_candidate=selected, final_model_trained=False,
                  validation_seconds=time.time() - start)
    dump(out / "experiment_report.json", report)
    print("SELECTION", json.dumps({"selected": selected, "comparison": summaries}), flush=True)

    if selected:
        # The final model uses the same domain and filtering choices as CV.
        matrix, test_matrix, vectors = vectorize(train.text.tolist() + public_texts, test.text.tolist())
        classifier = fit_classifier(matrix, np.r_[y, public_y], len(train), CANDIDATES[selected])
        logits = classifier.decision_function(test_matrix)
        model = {"vectors": vectors, "classifier": classifier, "labels": LABELS,
                 "views": VIEWS, "domain_config": CANDIDATES[selected]}
        model_path = out / "domain_svc_model.joblib"
        joblib.dump(model, model_path, compress=3)
        del matrix, test_matrix, vectors, classifier, model
        gc.collect()
        reloaded = joblib.load(model_path)
        np.testing.assert_allclose(predict(reloaded, test.text.tolist()), logits, rtol=1e-7, atol=1e-8)
        np.savez_compressed(out / "test_logits.npz", logits=logits, ids=test.id.to_numpy(dtype=str), labels=np.array(LABELS))
        pd.DataFrame({"id": test.id, "model": np.array(LABELS)[logits.argmax(1)]}).to_parquet(out / "component_predictions.parquet", index=False)
        report.update(final_model_trained=True, model_sha256=fingerprint(model_path),
                      model_bytes=model_path.stat().st_size, reload_verified=True,
                      final_fit_rows=len(train) + len(clean), test_rows=len(test))
    report.update(status="completed", seconds=time.time() - start,
                  environment={name: metadata.version(name) for name in ["numpy", "scipy", "scikit-learn", "joblib", "pandas"]},
                  code_sha256={path.name: fingerprint(path) for path in sorted(Path(__file__).parent.glob("*.py"))})
    dump(out / "experiment_report.json", report)
    print("EXPERIMENT_COMPLETE", json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
