"""CPU baseline with prompt-grouped validation and Kaggle parquet output."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.svm import LinearSVC

from . import ROOT


def make_model():
    return Pipeline([
        ("features", FeatureUnion([
            ("word", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                    sublinear_tf=True, max_features=80000)),
            ("char", TfidfVectorizer(analyzer="char", ngram_range=(3, 5),
                                    min_df=3, sublinear_tf=True,
                                    max_features=120000, lowercase=False)),
        ])),
        ("classifier", LinearSVC(C=1.0, class_weight="balanced",
                                 dual="auto", random_state=42, max_iter=5000)),
    ])


def run(data_dir, output_dir, validate=True):
    data_dir, output_dir = Path(data_dir), Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    train = pd.read_csv(data_dir / "train.csv")
    test = pd.read_csv(data_dir / "test.csv")
    assert train[["id", "text", "model", "prompt_id"]].notna().all().all()
    assert test[["id", "text"]].notna().all().all()
    assert train.id.is_unique and test.id.is_unique
    labels = sorted(train.model.unique())
    assert len(labels) == 18
    if validate:
        cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
        oof = np.empty(len(train), dtype=object)
        scores = []
        for fold, (fit_idx, val_idx) in enumerate(
                cv.split(train.text, train.model, groups=train.prompt_id), 1):
            fit, val = train.iloc[fit_idx], train.iloc[val_idx]
            assert set(fit.prompt_id).isdisjoint(val.prompt_id)
            model = make_model()
            model.fit(fit.text, fit.model)
            oof[val_idx] = model.predict(val.text)
            score = balanced_accuracy_score(val.model, oof[val_idx])
            scores.append(score)
            print(f"Fold {fold}: balanced_accuracy={score:.4f}", flush=True)
        metrics = {
            "validation": "5-fold StratifiedGroupKFold by prompt_id, seed=42",
            "fold_scores": scores,
            "balanced_accuracy": balanced_accuracy_score(train.model, oof),
            "chance_reference": 1 / len(labels),
            "classification_report": classification_report(
                train.model, oof, output_dict=True, zero_division=0),
        }
        (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
        train[["id", "prompt_id", "model"]].assign(prediction=oof).to_csv(
            output_dir / "oof.csv", index=False)
        print(f"OOF balanced accuracy: {metrics['balanced_accuracy']:.4f}", flush=True)
    model = make_model()
    model.fit(train.text, train.model)
    submission = pd.DataFrame({"id": test.id, "model": model.predict(test.text)})
    assert len(submission) == len(test)
    assert submission.id.is_unique and submission.notna().all().all()
    assert set(submission.model) <= set(labels)
    destination = output_dir / "submission.parquet"
    submission.to_parquet(destination, index=False)
    pd.testing.assert_frame_equal(pd.read_parquet(destination), submission)
    print(f"Saved {destination}: {len(submission)} rows", flush=True)
    return submission


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/baseline")
    parser.add_argument("--skip-validation", action="store_true")
    args = parser.parse_args()
    run(args.data_dir, args.output_dir, validate=not args.skip_validation)
