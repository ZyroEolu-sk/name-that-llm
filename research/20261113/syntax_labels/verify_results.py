"""Recompute final effects independently from portable prediction arrays."""
import hashlib
import json
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score

ROOT=Path(__file__).resolve().parents[3]
FOLDERS={
    'text':ROOT/'outputs/ideas_convergence_v1/originals/control_seed44',
    'text_pos':ROOT/'outputs/pos_labels_v1/pos_labels/text_pos_seed44',
    'pos_only':ROOT/'outputs/pos_labels_v1/pos_labels/pos_only_seed44',
    'syntax':ROOT/'outputs/syntax_labels_v1/syntax_labels/syntax_seed44',
    'syntax_shuffled':ROOT/'outputs/syntax_labels_v1/syntax_labels/syntax_shuffled_seed44',
}
def sha(path):
    with path.open('rb') as handle:return hashlib.file_digest(handle,'sha256').hexdigest()

frame=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False).set_index('id')
predictions={};records={};sources={};summary=[]
for name,folder in FOLDERS.items():
    p=folder/'complete.json'
    if not p.exists():continue
    record=json.loads(p.read_text());arr=np.load(folder/'heldout.npz',allow_pickle=False)
    assert sha(folder/'heldout.npz')==record['heldout_sha256']
    assert sha(folder/'selected.pt')==record['checkpoint_sha256']
    assert len(arr['ids'])==len(set(arr['ids']))==540
    assert np.isfinite(arr['probabilities']).all() and np.allclose(arr['probabilities'].sum(1),1,atol=1e-5)
    protocol=json.loads((folder.parent/'protocol.json').read_text())
    assert arr['ids'].tolist()==protocol['partitions']['holdout']
    assert not set(arr['ids'])&set(protocol['partitions']['fit'])
    groups=frame.loc[arr['ids'],'prompt_id'].to_numpy()
    assert not set(groups)&set(frame.loc[protocol['partitions']['fit'],'prompt_id'])
    assert arr['labels'].tolist()==protocol['labels']
    expected=np.array([protocol['labels'].index(x) for x in frame.loc[arr['ids'],'model']])
    assert np.array_equal(arr['targets'],expected)
    predicted=arr['probabilities'].argmax(1)
    accuracy=float((predicted==expected).mean());ba=float(balanced_accuracy_score(expected,predicted))
    assert np.isclose(record['accuracy'],accuracy,atol=1e-12)
    assert np.isclose(record['balanced_accuracy'],ba,atol=1e-12)
    if 'text' in predictions:
        assert np.array_equal(arr['ids'],predictions['text']['ids'])
        assert record['environment']==records['text']['environment']
    predictions[name]=dict(ids=arr['ids'],targets=expected,correct=predicted==expected,groups=groups)
    records[name]=record;sources[name]=dict(complete_sha256=sha(p),heldout_sha256=record['heldout_sha256'])
    summary.append(dict(variant=name,accuracy=accuracy,balanced_accuracy=ba,correct=int((predicted==expected).sum()),
        optimizer_steps=record['optimizer_steps'],selected_step=record['selected_step'],stop_reason=record['stop_reason']))

pairs=[('text_pos','text'),('pos_only','text'),('syntax','text'),('syntax','text_pos'),
       ('syntax_shuffled','text'),('syntax_shuffled','text_pos'),('syntax','syntax_shuffled')]
comparisons=[]
for variant,control in pairs:
    if variant not in predictions or control not in predictions:continue
    v=predictions[variant];c=predictions[control];groups=v['groups'];unique=sorted(set(groups))
    assert len(unique)==30
    assert all(np.array_equal(np.sort(v['targets'][groups==g]),np.arange(18)) for g in unique)
    difference=v['correct'].astype(float)-c['correct']
    effects=np.array([difference[groups==g].mean() for g in unique])
    rng=np.random.RandomState(20261113)
    interval=np.quantile(effects[rng.randint(len(unique),size=(5000,len(unique)))].mean(1)*100,[.025,.975]).tolist()
    delta=float(difference.mean()*100)
    comparisons.append(dict(variant=variant,control=control,delta_accuracy_pp=delta,
        paired_prompt_95_interval_pp=interval,interval_includes_zero=interval[0]<=0<=interval[1],
        passes_one_pp_threshold=delta>=1.-1e-10,
        net_correct=int(v['correct'].sum()-c['correct'].sum())))
report=dict(status='complete' if len(records)==5 else 'partial',verified_fits=len(records),expected_fits=5,
    summary=summary,comparisons=comparisons,sources=sources,
    interpretation='Single seed, historical holdout; prompt intervals conditional on fits, no multiplicity correction')
out=ROOT/'reports/syntax_pos_verified_20261113.json'
out.write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps({k:v for k,v in report.items() if k!='sources'},indent=2))
