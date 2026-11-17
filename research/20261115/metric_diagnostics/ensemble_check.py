"""Fixed-weight, exploratory ensemble comparisons using cached holdout predictions."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.special import softmax
from evaluate import ROOT, CAMPAIGN, BASE, read, sha, save, load_predictions, metrics, bootstrap

OUT = ROOT / "outputs/qwen_ensemble_complement_v1"
POLICY = dict(
    references=["historical_qwen_pair", "clean_boosting"],
    additions={"clean_base": [.8, .2], "attention_pool": [.8, .2], "rdrop": [.8, .2],
               "pool_and_rdrop": [.8, .1, .1]},
    additional_pair="50% pooling + 50% R-Drop",
    weight_search=False, training=False, kaggle_submission=False,
    selection="No final-model selection; historical holdout already examined; exploratory comparisons only",
    full_reliable_ensemble="Not evaluated: no independent predictions on these 540 rows; public components saw official train",
    bootstrap="3000 paired prompt resamples, seed20261115, unadjusted percentile95 intervals",
)


def align(path, key, ids, labels, targets, logits=False):
    with np.load(path, allow_pickle=False) as x:
        found, cols = x["ids"].tolist(), x["labels"].tolist()
        assert len(set(found)) == len(ids) and set(found) == set(ids)
        assert len(set(cols)) == len(labels) and set(cols) == set(labels)
        ix = [found.index(i) for i in ids]
        if "targets" in x:
            assert np.array_equal(np.asarray(cols)[x["targets"][ix]], np.asarray(labels)[targets])
        p = x[key][ix][:, [cols.index(c) for c in labels]].astype(float)
    assert np.isfinite(p).all()
    if logits:
        p = softmax(p, axis=1)
    assert p.shape == (len(ids), len(labels)) and (p >= 0).all() and (p <= 1).all()
    assert np.allclose(p.sum(1), 1, atol=1e-5)
    return p / p.sum(1, keepdims=True)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    policy_path = OUT / "policy.json"
    if policy_path.exists():
        assert read(policy_path) == POLICY
    else:
        save(policy_path, POLICY)
    protocol = read(CAMPAIGN / "protocol.json")
    ids, labels = protocol["partitions"]["holdout"], protocol["labels"]
    assert read(CAMPAIGN / "independent_audit.json")["passed"]
    assert sha(ROOT / "data/train.csv") == protocol["data_sha256"]
    frame = pd.read_csv(ROOT / "data/train.csv", dtype=str).set_index("id")
    assert frame.index.is_unique
    y = frame.loc[ids, "model"].map({c: i for i, c in enumerate(labels)}).to_numpy(int)
    prompts = frame.loc[ids, "prompt_id"].to_numpy()
    sources, p = {}, {}
    evidence = read(ROOT / "outputs/qwen_metric_diagnostics_v1/holdout/results.json")["evidence"]
    for name in ["base", "attention_pool", "rdrop"]:
        e = evidence[name]
        path = ROOT / e["predictions"]
        assert sha(path) == e["predictions_sha256"]
        p["clean_base" if name == "base" else name] = load_predictions(path, ids, labels, y)
        sources[name] = e
    old = ROOT / "outputs/ideas_qwen_complement_v1"
    oldproto = read(old / "ideas/protocol.json")["qwen_reference"]
    members = []
    for member in oldproto["members"]:
        path = ROOT / member["path"]
        assert sha(path) == member["sha256"]
        members.append(align(path, "logits", ids, labels, y, logits=True))
    p["historical_qwen_pair"] = np.mean(members, axis=0)
    cached = load_predictions(old / "qwen_reference.npz", ids, labels, y)
    np.testing.assert_allclose(p["historical_qwen_pair"], cached, atol=1e-12, rtol=1e-12)
    assert abs(metrics(y, cached, labels)[0]["accuracy"] - read(old / "results.json")["qwen_reference_accuracy"]) < 1e-12
    sources["historical_qwen_pair"] = oldproto
    boost = ROOT / "outputs/llm_boosting_v1"
    bresult, baudit = read(boost / "results.json"), read(boost / "final_audit.json")
    assert baudit["passed"] and baudit["all_exposures_clean"]
    assert sha(boost / "holdout_predictions.npz") == bresult["predictions_sha256"]
    assert sha(boost / "selection.json") == baudit["selection_sha256"]
    p["clean_boosting"] = align(boost / "holdout_predictions.npz", "boost_selected", ids, labels, y)
    bscore = metrics(y, p["clean_boosting"], labels)[0]
    assert abs(bscore["accuracy"] - bresult["holdout"]["boost_selected"]["accuracy"]) < 1e-12
    assert abs(bscore["log_loss"] - bresult["holdout"]["boost_selected"]["cross_entropy"]) < 1e-5
    sources["clean_boosting"] = dict(path=str((boost / "holdout_predictions.npz").relative_to(ROOT)),
                                      key="boost_selected", sha256=bresult["predictions_sha256"])
    recipes = {name: {name: 1.0} for name in p}
    for ref in POLICY["references"]:
        for addition in POLICY["additions"]:
            recipe = {ref: .8, "attention_pool": .1, "rdrop": .1} if addition == "pool_and_rdrop" else {ref: .8, addition: .2}
            name = f"{ref}_plus_{addition}"
            p[name] = sum(weight * p[member] for member, weight in recipe.items())
            recipes[name] = recipe
    p["pool_rdrop_50_50"] = .5 * p["attention_pool"] + .5 * p["rdrop"]
    recipes["pool_rdrop_50_50"] = dict(attention_pool=.5, rdrop=.5)
    scores, boots = {}, {}
    rows = []
    for name, prob in p.items():
        assert np.allclose(prob.sum(1), 1)
        score, authors, cm, _ = metrics(y, prob, labels)
        scores[name] = score
        boots[name] = bootstrap(y, prob, prompts, labels)
        rows.append(dict(model=name, correct=int((prob.argmax(1) == y).sum()), **score))
        authors.to_csv(OUT / f"{name}_authors.csv", index=False)
    comparisons = []
    def compare(reference, candidate):
        a, b = p[reference].argmax(1) == y, p[candidate].argmax(1) == y
        row = dict(reference=reference, candidate=candidate, corrected=int((~a & b).sum()),
                   introduced=int((a & ~b).sum()), net_correct=int(b.sum() - a.sum()),
                   disagreement=float((p[reference].argmax(1) != p[candidate].argmax(1)).mean()))
        assert row["net_correct"] == row["corrected"] - row["introduced"]
        for metric in ["balanced_accuracy", "macro_f1", "log_loss"]:
            scale = 1 if metric == "log_loss" else 100
            prefix = metric + ("" if scale == 1 else "_pp")
            row["delta_" + prefix] = scale * (scores[candidate][metric] - scores[reference][metric])
            ci = scale * np.quantile(boots[candidate][metric] - boots[reference][metric], [.025, .975])
            row[prefix + "_ci95_low"], row[prefix + "_ci95_high"] = ci.tolist()
        comparisons.append(row)
    for ref in POLICY["references"]:
        for addition in POLICY["additions"]:
            compare(ref, f"{ref}_plus_{addition}")
        for addition in ["attention_pool", "rdrop", "pool_and_rdrop"]:
            compare(f"{ref}_plus_clean_base", f"{ref}_plus_{addition}")
        # Raw members: potential complementarity, not a deployable oracle.
        compare(ref, "attention_pool")
        compare(ref, "rdrop")
    compare("attention_pool", "pool_rdrop_50_50")
    pd.DataFrame(rows).to_csv(OUT / "summary_all.csv", index=False)
    pd.DataFrame(comparisons).to_csv(OUT / "comparisons_all.csv", index=False)
    np.savez_compressed(OUT / "predictions.npz", ids=np.asarray(ids), labels=np.asarray(labels), targets=y, **p)
    result = dict(status="complete", rows=len(y), prompts=len(set(prompts)), policy=POLICY,
                  source_evidence=sources, recipes=recipes, metrics=scores, comparisons=comparisons,
                  prediction_sha256=sha(OUT / "predictions.npz"), script_sha256=sha(Path(__file__)),
                  validation=dict(ids_aligned=True, classes_aligned=True, historical_pair_reproduced=True,
                                  boosting_reproduced=True, source_hashes_verified=True, no_training=True))
    save(OUT / "results.json", result)
    save(ROOT / "reports/qwen_ensemble_complement_20261115.json", result)
    print(pd.DataFrame(rows).to_string(index=False))
    print(pd.DataFrame(comparisons)[["reference", "candidate", "net_correct", "delta_balanced_accuracy_pp",
                                   "balanced_accuracy_pp_ci95_low", "balanced_accuracy_pp_ci95_high"]].to_string(index=False))


if __name__ == "__main__":
    main()
