import hashlib, json, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, log_loss
ROOT=Path.cwd();OUT=ROOT/"outputs/pca_geometry_v1"
def sha(p):
 with open(p,"rb") as h:return hashlib.file_digest(h,"sha256").hexdigest()
protocol=json.loads((OUT/"protocol.json").read_text())
assert sha(ROOT/"research/20261114/pca_geometry/core.py")==protocol["code_sha256"]
assert sha(ROOT/protocol["source_checkpoint"])==protocol["checkpoint_sha256"]
frame=pd.read_csv(ROOT/"data/train.csv",dtype=str,keep_default_na=False)
selected=json.loads((OUT/"selections.json").read_text())
trials=[t for family in selected["all_trials"].values() for t in family]
assert len(trials)==62 and len(selected["chosen"])==24
max_probability_error=0.
for rec in trials:
 p=OUT/"trials"/rec["name"]/"predictions.npz"
 assert sha(p)==rec["predictions_sha256"]
 with np.load(p,allow_pickle=False) as a:
  assert a["ids"].tolist()==frame.id.tolist()
  assert a["labels"].tolist()==protocol["labels"]
  prob=a["probabilities"]
  assert prob.shape==(2699,18) and np.isfinite(prob).all() and (prob>=0).all()
  max_probability_error=max(max_probability_error,float(np.max(np.abs(prob.astype(float).sum(1)-1))))
assert max_probability_error<1e-6
results=json.loads((OUT/"results.json").read_text())
with np.load(OUT/"heldout_predictions.npz",allow_pickle=False) as a:
 assert a["ids"].tolist()==protocol["partitions"]["holdout"]
 assert a["labels"].tolist()==protocol["labels"]
 for name,record in results["families"].items():
  prob=a[name];y=a["targets"]
  acc=float(np.mean(prob.argmax(1)==y))
  assert abs(acc-record["holdout"]["accuracy"])<1e-12
  assert abs(balanced_accuracy_score(y,prob.argmax(1))-record["holdout"]["balanced_accuracy"])<1e-12
  assert record["selected_trial"]==selected["chosen"][name]["name"]
# Explain sklearn warnings from mixed float32/float64 sums; independently recompute normalized CE.
q=np.load(ROOT/"outputs/ideas_qwen_complement_v1/qwen_reference.npz",allow_pickle=False)
ix={v:i for i,v in enumerate(q["ids"])}
order=[ix[v] for v in protocol["partitions"]["holdout"]]
qprob=q["probabilities"][order]
max_ce_difference=0.
with np.load(OUT/"heldout_predictions.npz",allow_pickle=False) as a:
 for name,record in results["families"].items():
  mix=.8*qprob+.2*a[name]
  norm=mix/mix.sum(1,keepdims=True)
  assert np.array_equal(norm.argmax(1),mix.argmax(1))
  max_ce_difference=max(max_ce_difference,abs(log_loss(a["targets"],norm,labels=np.arange(18))-record["ensemble"]["cross_entropy"]))
assert max_ce_difference<1e-6
# Exercise the general comparison reader in isolation, without rerunning historical exports.
book=json.loads((ROOT/"notebooks/comparacion_todos_los_experimentos.ipynb").read_text())
cell=next(c for c in book["cells"] if c.get("id")=="pca-geometry-results")
rows=[];effects=[]
env=dict(ROOT=ROOT,np=np,pd=pd,read=lambda p:json.loads((ROOT/p).read_text()),
         display=lambda *a:None,Markdown=lambda x:x,
         add=lambda *a,**kw:rows.append((a,kw)),contrast=lambda *a,**kw:effects.append((a,kw)))
exec(compile("".join(cell["source"]),"comparison-reader","exec"),env)
assert len(rows)==len(effects)==48
output=dict(passed=True,families=24,trials=62,fc_fits=sum(t["kind"]=="fc" for t in trials),
 neighbor_configurations=sum(t["kind"]=="neighbors" for t in trials),
 all_predictions_aligned=True,holdout_metrics_recomputed=True,
 checkpoint_and_code_unchanged=True,general_reader_rows=48,
 max_probability_sum_error=max_probability_error,
 max_ensemble_ce_difference_after_float64_renormalization=max_ce_difference,
 probability_warning="Mixed float32/float64 roundoff only; normalized recomputation leaves every prediction unchanged.",
 stop_reasons={s:sum(t["stop_reason"]==s for t in trials) for s in sorted({t["stop_reason"] for t in trials})})
(OUT/"final_audit.json").write_text(json.dumps(output,indent=2)+"\n")
report=json.loads((ROOT/"reports/pca_geometry_execution_20261114.json").read_text())
report.update(status="complete",completed_state=json.loads((OUT/"state.json").read_text()),
 final_audit=output,results="outputs/pca_geometry_v1/results.json",
 angular_diagnostics="outputs/pca_geometry_v1/angular_diagnostics.json",
 best_observed_individual=max(results["families"],key=lambda k:results["families"][k]["holdout"]["accuracy"]),
 qwen_accuracy=results["qwen_accuracy"],
 conclusion="Small exploratory individual gains; no mixture beats Qwen alone. No automatic extra seeds.")
report["checks"]["pipeline"]=json.loads((OUT/"pipeline_checks.json").read_text())
(ROOT/"reports/pca_geometry_execution_20261114.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print(json.dumps(output,indent=2))

