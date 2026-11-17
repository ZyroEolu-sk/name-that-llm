"""Fit class biases on development only, seal, then evaluate historical holdout."""
from pathlib import Path
from datetime import datetime, timezone
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.model_selection import GroupKFold
from evaluate import ROOT, CAMPAIGN, collect, read, sha, save, metrics, bootstrap

OUT = ROOT / "outputs/qwen_thresholds_v1"
POLICY = dict(models=["base", "attention_pool", "rdrop", "pool_rdrop_50_50"],
              rule="argmax(log(p_class)+bias_class) = argmax(p_class / exp(-bias_class))",
              bias_grid=[-1, -.75, -.5, -.25, 0, .25, .5, .75, 1],
              coordinate_passes=3, shrinkage=[0, .25, .5, .75, 1],
              inner_folds=6, group="prompt_id", selection="inner development OOF balanced accuracy; ties prefer lower shrinkage",
              bootstrap="3000 paired prompt resamples, seed20261115",
              scope="Exploratory: development already selected checkpoints, historical holdout reused; no independent confirmation",
              historical_qwen_excluded="Development was part of encoder training; no valid development predictions for threshold selection",
              no_training=True, no_holdout_tuning=True)


def adjust(p, bias):
    return softmax(np.log(np.clip(p, np.finfo(float).eps, 1)) + bias, axis=1)


def fit_bias(p, y):
    """Bounded coordinate search, with minimum-size biases to break exact ties."""
    z = np.log(np.clip(p, np.finfo(float).eps, 1))
    count = np.bincount(y, minlength=p.shape[1])
    assert (count > 0).all()
    weights = 1. / (p.shape[1] * count[y])
    bias = np.zeros(p.shape[1])
    def rank(b):
        ba = float(weights @ ((z + b).argmax(1) == y))
        return round(ba, 12), -float(b @ b)
    for _ in range(POLICY["coordinate_passes"]):
        previous = bias.copy()
        for column in range(p.shape[1]):
            best, best_key = bias.copy(), rank(bias)
            for value in POLICY["bias_grid"]:
                candidate = bias.copy()
                candidate[column] = value
                key = rank(candidate)
                if key > best_key:
                    best, best_key = candidate, key
            bias = best
        if np.array_equal(previous, bias):
            break
    assert rank(bias)[0] >= rank(np.zeros_like(bias))[0]
    return bias


def select_on_development(p, y, prompts, labels):
    candidates = {strength: np.empty_like(p) for strength in POLICY["shrinkage"]}
    folds = []
    splitter = GroupKFold(n_splits=POLICY["inner_folds"])
    for train, valid in splitter.split(p, y, prompts):
        assert set(prompts[train]).isdisjoint(prompts[valid])
        bias = fit_bias(p[train], y[train])
        for strength in candidates:
            candidates[strength][valid] = adjust(p[valid], strength * bias)
        folds.append(dict(fit_prompts=sorted(set(prompts[train])), validation_prompts=sorted(set(prompts[valid])),
                          fitted_bias=bias.tolist()))
    scores = {strength: metrics(y, prob, labels)[0] for strength, prob in candidates.items()}
    selected = max(scores, key=lambda strength: (round(scores[strength]["balanced_accuracy"], 12), -strength))
    bias = selected * fit_bias(p, y)
    return dict(strength=selected, bias=bias.tolist(), threshold=np.exp(-bias).tolist(),
                inner_oof_metrics=scores, folds=folds,
                final_development_fit_metrics=metrics(y, adjust(p, bias), labels)[0])


def models_from(collection):
    p = {name: collection[name] for name in ["base", "attention_pool", "rdrop"]}
    p["pool_rdrop_50_50"] = (p["attention_pool"] + p["rdrop"]) / 2
    return p


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT / "policy.json").exists():
        assert read(OUT / "policy.json") == POLICY
    else:
        save(OUT / "policy.json", POLICY)
    protocol = read(CAMPAIGN / "protocol.json")
    assert read(CAMPAIGN / "independent_audit.json")["passed"]
    frame = pd.read_csv(ROOT / "data/train.csv", dtype=str).set_index("id")
    assert frame.index.is_unique and sha(ROOT / "data/train.csv") == protocol["data_sha256"]
    labels, yd, groups, dev, evidence = collect("dev", protocol, frame)
    dev = models_from(dev)
    selected = {name: select_on_development(p, yd, groups, labels) for name, p in dev.items()}
    selection_path = OUT / "selection.json"
    selection = dict(labels=labels, policy_sha256=sha(OUT / "policy.json"), development_evidence=evidence, models=selected)
    if selection_path.exists():
        assert read(selection_path) == json.loads(json.dumps(selection)), "Previously sealed threshold selection changed"
    else:
        save(selection_path, selection)
    sealed_sha = sha(selection_path)
    print('Thresholds sealed before reading holdout:', sealed_sha, flush=True)
    _, yh, prompts, held, _ = collect("holdout", protocol, frame)
    held = models_from(held)
    rows, comparisons, predictions = [], {}, {}
    for name, p in held.items():
        chosen = selected[name]
        adjusted = adjust(p, np.array(chosen["bias"]))
        before = metrics(yh, p, labels)[0]
        after, authors, _, _ = metrics(yh, adjusted, labels)
        authors.to_csv(OUT / f"{name}_authors.csv", index=False)
        orig_boot, adj_boot = bootstrap(yh, p, prompts, labels), bootstrap(yh, adjusted, prompts, labels)
        a, b = p.argmax(1) == yh, adjusted.argmax(1) == yh
        comparisons[name] = dict(before=before, after=after, strength=chosen["strength"],
                                 corrected=int((~a & b).sum()), introduced=int((a & ~b).sum()),
                                 ci95={k: np.quantile(adj_boot[k] - orig_boot[k], [.025, .975]).tolist() for k in before})
        raw_dev = chosen["inner_oof_metrics"][0]["balanced_accuracy"]
        tuned_dev = chosen["inner_oof_metrics"][chosen["strength"]]["balanced_accuracy"]
        rows.append(dict(model=name, shrinkage=chosen["strength"], development_inner_oof_before=raw_dev,
                         development_inner_oof_after=tuned_dev, before_correct=int(a.sum()), after_correct=int(b.sum()),
                         before_ba=before["balanced_accuracy"], after_ba=after["balanced_accuracy"],
                         delta_ba_pp=100 * (after["balanced_accuracy"] - before["balanced_accuracy"]),
                         macro_f1=after["macro_f1"], log_loss=after["log_loss"]))
        predictions[name] = adjusted
    pd.DataFrame(rows).to_csv(OUT / "summary_all.csv", index=False)
    np.savez_compressed(OUT / "holdout_predictions.npz", ids=np.array(protocol["partitions"]["holdout"]),
                        labels=np.array(labels), targets=yh, **predictions)
    assert sha(selection_path) == sealed_sha
    result = dict(status="complete", policy=POLICY, selection_sha256=sealed_sha, summary=rows, comparisons=comparisons,
                  validation=dict(prompt_disjoint_inner_folds=True, selection_sealed_before_holdout=True,
                                  prediction_sha256=sha(OUT / "holdout_predictions.npz")), utc=datetime.now(timezone.utc).isoformat())
    save(OUT / "results.json", result)
    save(ROOT / "reports/qwen_thresholds_20261115.json", result)
    print(pd.DataFrame(rows).to_string(index=False))


if __name__ == "__main__":
    main()
