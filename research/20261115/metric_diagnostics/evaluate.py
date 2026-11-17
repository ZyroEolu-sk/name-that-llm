"""Read saved predictions; never train, select checkpoints, or touch campaign files."""

import os

os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import argparse
import fcntl
import hashlib
import json
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix

ROOT = Path(__file__).resolve().parents[3]
CAMPAIGN = ROOT / "outputs/qwen_followup_gpu_v1"
BASE = ROOT / "outputs/pca_qwen_lora_v1"
OUT = ROOT / "outputs/qwen_metric_diagnostics_v1"
ARMS = ("attention_pool", "cnn_attention", "rdrop")
POLICY = {
    "primary": "balanced_accuracy",
    "secondary": ["macro_f1", "log_loss", "accuracy", "per_class_precision_recall_f1"],
    "ensemble": "arithmetic probability mean, 50% clean base + 50% each arm",
    "ensemble_weight_search": False,
    "bootstrap": {"unit": "prompt_id", "paired": True, "draws": 3000, "seed": 20261115},
    "checkpoint_selection": "unchanged: development balanced accuracy, then cross entropy",
    "holdout_gate": "all arms complete and independent final audit passed",
    "scope": "Exploratory historical holdout; development is selection data; no new seeds or submissions",
    "zero_division": 0,
    "log_loss": "float64 probabilities normalized after validation; natural log, clip at float64 epsilon",
}


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def load_predictions(path, ids, labels, targets):
    """Align explicit IDs/classes, rejecting ambiguous, missing or corrupt arrays."""
    with np.load(path, allow_pickle=False) as data:
        found = data["ids"].tolist()
        assert len(set(found)) == len(found) and set(found) == set(ids), "ID mismatch"
        order = np.array([found.index(i) for i in ids])
        p = data["probabilities"].astype(np.float64)[order]
        source_labels = data["labels"].tolist() if "labels" in data else labels
        assert len(set(source_labels)) == len(labels) and set(source_labels) == set(labels)
        if "targets" in data:
            original = np.asarray(source_labels)[data["targets"][order]]
            assert np.array_equal(original, np.asarray(labels)[targets]), "Target mismatch"
        p = p[:, [source_labels.index(label) for label in labels]]
    assert p.shape == (len(ids), len(labels))
    assert np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
    assert np.allclose(p.sum(1), 1, atol=1e-5), "Invalid probability sums"
    return p / p.sum(1, keepdims=True)


def from_confusion(cm):
    support = cm.sum(-1)
    predicted = cm.sum(-2)
    tp = np.diagonal(cm, axis1=-2, axis2=-1)
    recall = np.divide(tp, support, out=np.zeros_like(tp, dtype=float), where=support > 0)
    precision = np.divide(tp, predicted, out=np.zeros_like(tp, dtype=float), where=predicted > 0)
    f1 = np.divide(2 * tp, support + predicted, out=np.zeros_like(tp, dtype=float), where=(support + predicted) > 0)
    return recall, precision, f1


def metrics(y, p, labels):
    cm = confusion_matrix(y, p.argmax(1), labels=np.arange(len(labels)))
    assert (cm.sum(1) > 0).all(), "Every author must be represented"
    recall, precision, f1 = from_confusion(cm)
    losses = -np.log(np.clip(p[np.arange(len(y)), y], np.finfo(float).eps, 1))
    summary = dict(accuracy=float(np.trace(cm) / len(y)), balanced_accuracy=float(recall.mean()),
                   macro_f1=float(f1.mean()), log_loss=float(losses.mean()))
    per_class = pd.DataFrame(dict(author=labels, support=cm.sum(1), predicted=cm.sum(0),
                                  precision=precision, recall=recall, f1=f1))
    return summary, per_class, cm, losses


def bootstrap(y, p, prompts, labels):
    groups, inverse = np.unique(prompts, return_inverse=True)
    matrices, loss_sums, counts = [], [], []
    for g in range(len(groups)):
        ix = inverse == g
        _, _, cm, losses = metrics(y[ix], p[ix], labels)
        matrices.append(cm)
        loss_sums.append(losses.sum())
        counts.append(ix.sum())
    # Same prompt draws for every model => paired intervals for differences.
    cfg = POLICY["bootstrap"]
    rng = np.random.default_rng(cfg["seed"])
    draws = rng.integers(len(groups), size=(cfg["draws"], len(groups)))
    weights = np.eye(len(groups), dtype=np.int64)[draws].sum(1)
    cms = np.einsum("bg,gij->bij", weights, np.asarray(matrices))
    recall, _, f1 = from_confusion(cms)
    sizes = weights @ np.asarray(counts)
    return dict(balanced_accuracy=recall.mean(1), macro_f1=f1.mean(1),
                accuracy=np.trace(cms, axis1=1, axis2=2) / sizes,
                log_loss=(weights @ np.asarray(loss_sums)) / sizes)


def collect(split, protocol, frame):
    labels = protocol["labels"]
    ids = protocol["partitions"][split]
    rows = frame.loc[ids]
    y = rows.model.map({v: i for i, v in enumerate(labels)}).to_numpy(dtype=int)
    models, evidence = {}, {}
    for name, folder in [("base", BASE), *[(arm, CAMPAIGN / arm) for arm in ARMS]]:
        complete_path = folder / "encoder/complete.json"
        if not complete_path.exists():
            continue
        completed = read(complete_path)
        assert completed["status"] == "complete"
        assert sha(folder / "encoder/selected.pt") == completed["checkpoint_sha256"]
        assert sha(folder / "protocol.json") == completed["protocol_sha256"]
        if split == "dev":
            path = folder / "encoder/development.npz"
        elif name == "base":
            path = BASE / "clean_qwen_head_predictions.npz"
        else:
            path = folder / "holdout_predictions.npz"
            audit = read(folder / "final_audit.json")
            assert audit["passed"] and sha(path) == audit["predictions_sha256"]
            assert audit["selected_sha256"] == completed["checkpoint_sha256"]
        p = load_predictions(path, ids, labels, y)
        score = metrics(y, p, labels)[0]
        if split == "dev":
            assert abs(score["balanced_accuracy"] - completed["best_development_ba"]) < 1e-10
        else:
            old = read(BASE / "clean_qwen_head.json")["metrics"] if name == "base" else read(folder / "results.json")["holdout"]
            assert abs(score["balanced_accuracy"] - old["balanced_accuracy"]) < 1e-10
            assert abs(score["log_loss"] - old["cross_entropy"]) < 1e-5
        models[name] = p
        evidence[name] = dict(predictions=str(path.relative_to(ROOT)), predictions_sha256=sha(path),
                              selected_step=completed["selected_step"], checkpoint_sha256=completed["checkpoint_sha256"],
                              stop_reason=completed["stop_reason"])
    assert "base" in models
    for arm in ARMS:
        if arm in models:
            models[f"base_{arm}_50_50"] = (models["base"] + models[arm]) / 2
    return labels, y, rows.prompt_id.to_numpy(), models, evidence


def report_split(split, protocol, frame):
    labels, y, prompts, models, evidence = collect(split, protocol, frame)
    folder = OUT / split
    folder.mkdir(parents=True, exist_ok=True)
    scores, boots, comparisons, summary_rows = {}, {}, {}, []
    for name, p in models.items():
        score, authors, cm, _ = metrics(y, p, labels)
        scores[name] = score
        authors.to_csv(folder / f"{name}_authors.csv", index=False)
        pd.DataFrame(cm, index=labels, columns=labels).to_csv(folder / f"{name}_confusion_counts.csv")
        pd.DataFrame(cm / cm.sum(1, keepdims=True), index=labels, columns=labels).to_csv(folder / f"{name}_confusion_recall.csv")
        if split == "holdout":
            boots[name] = bootstrap(y, p, prompts, labels)
        row = dict(model=name, **score, delta_ba_pp=100 * (score["balanced_accuracy"] - scores["base"]["balanced_accuracy"]))
        summary_rows.append(row)
        if name != "base":
            a, b = models["base"].argmax(1) == y, p.argmax(1) == y
            comparison = dict(corrected=int((~a & b).sum()), introduced=int((a & ~b).sum()),
                              both_wrong=int((~a & ~b).sum()),
                              disagreement=float((models["base"].argmax(1) != p.argmax(1)).mean()),
                              delta={k: score[k] - scores["base"][k] for k in score})
            if split == "holdout":
                comparison["paired_prompt_ci95"] = {
                    k: np.quantile(boots[name][k] - boots["base"][k], [.025, .975]).tolist() for k in score}
            comparisons[name] = comparison
    table = pd.DataFrame(summary_rows)
    table.to_csv(folder / "summary_all.csv", index=False)
    table[table.delta_ba_pp >= -1e-10].to_csv(folder / "summary_nonnegative.csv", index=False)
    result = dict(split=split, rows=len(y), prompts=len(set(prompts)), labels=labels, metrics=scores,
                  comparisons_to_base=comparisons, evidence=evidence,
                  ci_units="proportions for BA/F1/accuracy; natural-log units for log_loss; differences are candidate minus base",
                  limitation="Selection data, descriptive only" if split == "dev" else POLICY["scope"])
    save(folder / "results.json", result)
    return result


def generate():
    OUT.mkdir(parents=True, exist_ok=True)
    policy = OUT / "policy.json"
    if policy.exists():
        assert read(policy) == POLICY, "Diagnostic policy changed"
    else:
        save(policy, POLICY)
    protocol = read(CAMPAIGN / "protocol.json")
    assert sha(ROOT / "research/20261114/qwen_followup_gpu/core.py") == protocol["source_sha256"]
    assert sha(ROOT / "data/train.csv") == protocol["data_sha256"]
    parent = read(BASE / "protocol.json")
    assert parent["labels"] == protocol["labels"] and parent["partitions"] == protocol["partitions"]
    assert read(BASE / "final_audit.json")["passed"]
    frame = pd.read_csv(ROOT / "data/train.csv", dtype=str, keep_default_na=False).set_index("id")
    assert frame.index.is_unique
    dev = report_split("dev", protocol, frame)
    audit_path = CAMPAIGN / "independent_audit.json"
    ready = audit_path.exists() and read(audit_path).get("passed") is True
    if ready:
        assert read(CAMPAIGN / "gpu_final_audit.json")["passed"]
        assert set(read(audit_path)["arms"]) == set(ARMS)
        assert all((CAMPAIGN / arm / "encoder/complete.json").exists() for arm in ARMS)
        report_split("holdout", protocol, frame)
    state = dict(status="complete" if ready else "waiting_final_audit", updated_utc=datetime.now(timezone.utc).isoformat(),
                 development_models=list(dev["evidence"]), holdout_evaluated=bool(ready),
                 policy_sha256=sha(policy), evaluator_sha256=sha(Path(__file__)), campaign_source_sha256=protocol["source_sha256"])
    save(OUT / "state.json", state)
    return state


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fingerprint = None
        try:
            while True:
                paths = [CAMPAIGN / arm / "encoder/complete.json" for arm in ARMS] + [CAMPAIGN / "independent_audit.json"]
                current = [(str(p), p.stat().st_mtime_ns) for p in paths if p.exists()]
                if current != fingerprint:
                    state = generate()
                    print(json.dumps(state), flush=True)
                    fingerprint = current
                    if state["status"] == "complete":
                        break
                if not args.watch:
                    break
                campaign_state = read(CAMPAIGN / "gpu_state.json")
                if campaign_state.get("phase") == "failed" or (CAMPAIGN / "finalizer_error.json").exists():
                    raise RuntimeError("Campaign/auditor failed; no automatic restart")
                pid = read(CAMPAIGN / "finalizer_launch.json")["pid"]
                proc = Path(f"/proc/{pid}/cmdline")
                if not proc.exists() or b"qwen_followup_gpu/finalize.py" not in proc.read_bytes():
                    # Recheck the completed audit before deciding the observer disappeared.
                    if (CAMPAIGN / "independent_audit.json").exists():
                        continue
                    raise RuntimeError("Final auditor stopped before publishing its audit")
                time.sleep(30)
        except Exception:
            save(OUT / "error.json", dict(error=traceback.format_exc(), utc=datetime.now(timezone.utc).isoformat()))
            raise


if __name__ == "__main__":
    main()
