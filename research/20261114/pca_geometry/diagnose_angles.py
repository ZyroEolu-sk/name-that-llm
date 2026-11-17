"""Post-extraction diagnostic on development only; does not select or train models."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/"outputs/pca_geometry_v1"
protocol=json.loads((OUT/"protocol.json").read_text())
frame=pd.read_csv(ROOT/"data/train.csv",dtype=str,keep_default_na=False)
lookup={v:i for i,v in enumerate(frame.id)}
fit=np.array([lookup[v] for v in protocol["partitions"]["fit"]])
dev=np.array([lookup[v] for v in protocol["partitions"]["dev"]])
labelmap={v:i for i,v in enumerate(protocol["labels"])}
y=frame.model.map(labelmap).to_numpy()
with np.load(OUT/"local_affinities.npz",allow_pickle=False) as cache:
 assert cache["fit_ids"].tolist()==protocol["partitions"]["fit"]
 affinity=cache["affinity"][dev]
same=y[dev,None]==y[fit][None,:]
assert not set(frame.prompt_id.iloc[fit])&set(frame.prompt_id.iloc[dev])
records=[]
for mode,layers in [("last",[3]),("last4",[0,1,2,3])]:
 for ri,rank in enumerate([1,4,8]):
  a=affinity[:,layers,ri].mean(1)
  within=(a*same).sum(1)/same.sum(1)
  between=(a*~same).sum(1)/(~same).sum(1)
  delta=within-between
  groups=frame.prompt_id.iloc[dev].to_numpy()
  differences=np.array([delta[groups==g].mean() for g in sorted(set(groups))])
  rng=np.random.default_rng(20261114)
  boot=differences[rng.integers(len(differences),size=(3000,len(differences)))].mean(1)
  records.append(dict(mode=mode,rank=rank,mean_affinity_same_llm=float(within.mean()),
                      mean_affinity_other_llm=float(between.mean()),difference=float(delta.mean()),
                      prompt_bootstrap_ci95=np.quantile(boot,[.025,.975]).tolist(),
                      queries_with_positive_difference=float((delta>0).mean())))
out=dict(partition="development only",queries=len(dev),references=len(fit),
         statistic="mean squared principal cosine, not raw angle; every query/reference has different prompts",
         purpose="Descriptive hypothesis check, no changes to selection or hyperparameters",results=records)
(OUT/"angular_diagnostics.json").write_text(json.dumps(out,indent=2)+"\n")
print(pd.DataFrame(records).to_string(index=False))

