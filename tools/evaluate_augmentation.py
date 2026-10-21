"""Paired baseline/augmentation experiment; validation uses original rows only."""
import argparse
import hashlib
import json
import platform
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import balanced_accuracy_score, classification_report
from sklearn.model_selection import StratifiedGroupKFold

from . import ROOT
from .baseline import make_model
from .data_registry import text_hash


def evaluate(extra_path, output_dir):
    extra_path, output_dir = Path(extra_path), Path(output_dir)
    train = pd.read_csv(ROOT / "data/train.csv")
    test = pd.read_csv(ROOT / "data/test.csv")
    extra = pd.read_csv(extra_path)
    columns = ["id", "prompt_id", "text", "model"]
    for frame in (train, extra):
        assert frame[columns].notna().all().all()
        assert frame.id.is_unique
    assert len(extra) > 0
    assert set(extra.model) <= set(train.model)
    assert set(extra.id).isdisjoint(set(train.id) | set(test.id))
    assert set(extra.prompt_id).isdisjoint(train.prompt_id)
    extra_hashes = extra.text.map(text_hash)
    assert extra_hashes.is_unique
    assert set(extra_hashes).isdisjoint(pd.concat([train.text, test.text]).map(text_hash))

    output_dir.mkdir(parents=True, exist_ok=True)
    oof = train[["id", "prompt_id", "model"]].copy()
    cv = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
    fold_metrics = []
    for fold, (fit_idx, val_idx) in enumerate(
        cv.split(train.text, train.model, groups=train.prompt_id), 1
    ):
        original_fit, val = train.iloc[fit_idx], train.iloc[val_idx]
        augmented_fit = pd.concat([original_fit[columns], extra[columns]], ignore_index=True)
        assert set(augmented_fit.prompt_id).isdisjoint(val.prompt_id)
        oof.loc[val_idx, "fold"] = fold
        result = {"fold": fold, "validation_rows": len(val), "original_fit_rows": len(original_fit),
                  "extra_fit_rows": len(extra)}
        for name, fit in (("baseline", original_fit), ("augmented", augmented_fit)):
            print(f"Fold {fold}: fitting {name} on {len(fit)} rows", flush=True)
            model = make_model()
            model.fit(fit.text, fit.model)
            predicted = model.predict(val.text)
            oof.loc[val_idx, name] = predicted
            result[name] = balanced_accuracy_score(val.model, predicted)
            print(f"Fold {fold}: {name} balanced accuracy = {result[name]:.6f}", flush=True)
            del model
        result["delta"] = result["augmented"] - result["baseline"]
        fold_metrics.append(result)
        oof.to_csv(output_dir / "oof.csv", index=False)

    assert oof[["baseline", "augmented", "fold"]].notna().all().all()
    oof["fold"] = oof["fold"].astype(int)
    metrics = {
        "validation": "Paired 5-fold StratifiedGroupKFold, prompt_id, shuffle=True, seed=42; external rows in training only",
        "original_rows": len(train), "extra_rows": len(extra),
        "extra_class_counts": extra.model.value_counts().to_dict(),
        "folds": fold_metrics,
        "class_weight": "balanced, recomputed on each actual fit set by unchanged baseline",
        "versions": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                     "pandas": pd.__version__, "numpy": np.__version__},
        "sha256": {str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path):
                   hashlib.sha256(path.read_bytes()).hexdigest()
                   for path in [ROOT / "data/train.csv", extra_path.resolve(),
                                Path(__file__).with_name("baseline.py"), Path(__file__).resolve()]},
    }
    for name in ("baseline", "augmented"):
        metrics[name] = {
            "balanced_accuracy": balanced_accuracy_score(oof.model, oof[name]),
            "classification_report": classification_report(oof.model, oof[name], output_dict=True, zero_division=0),
        }
    metrics["delta"] = metrics["augmented"]["balanced_accuracy"] - metrics["baseline"]["balanced_accuracy"]
    correct_before = (oof.baseline == oof.model).to_numpy()
    correct_after = (oof.augmented == oof.model).to_numpy()
    metrics["changes"] = {
        "fixed": int((~correct_before & correct_after).sum()),
        "broken": int((correct_before & ~correct_after).sum()),
        "changed_predictions": int((oof.baseline != oof.augmented).sum()),
    }
    # Resample whole original prompts, preserving the paired model predictions.
    # This describes uncertainty for these OOF predictions, not retraining variability.
    prompt_codes, prompts = pd.factorize(oof.prompt_id, sort=True)
    class_codes, labels = pd.factorize(oof.model, sort=True)
    counts = np.zeros((len(prompts), len(labels)))
    differences = np.zeros_like(counts)
    np.add.at(counts, (prompt_codes, class_codes), 1)
    np.add.at(differences, (prompt_codes, class_codes),
              correct_after.astype(float) - correct_before.astype(float))
    samples = np.random.default_rng(42).integers(0, len(prompts), size=(5000, len(prompts)))
    deltas = (differences[samples].sum(axis=1) / counts[samples].sum(axis=1)).mean(axis=1)
    metrics["paired_prompt_bootstrap"] = {
        "resamples": len(samples), "seed": 42,
        "delta_95_percentile_interval": np.quantile(deltas, [0.025, 0.975]).tolist(),
        "limitation": "Conditional on fixed OOF predictions; does not capture retraining variability or test distribution shift.",
    }
    per_class = []
    for label in labels:
        before = metrics["baseline"]["classification_report"][label]
        after = metrics["augmented"]["classification_report"][label]
        per_class.append({"model": label, "support": before["support"],
                          "baseline_recall": before["recall"], "augmented_recall": after["recall"],
                          "delta_recall": after["recall"] - before["recall"]})
    pd.DataFrame(per_class).to_csv(output_dir / "per_class.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(output_dir / "folds.csv", index=False)
    oof.to_csv(output_dir / "oof.csv", index=False)
    (output_dir / "metrics.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print(json.dumps({key: metrics[key] for key in ["delta", "changes", "paired_prompt_bootstrap"]}, indent=2))
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--extra", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "outputs/astra_augmentation")
    args = parser.parse_args()
    evaluate(args.extra, args.output_dir)
