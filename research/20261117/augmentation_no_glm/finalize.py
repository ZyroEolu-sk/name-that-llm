"""Read-only independent result audit after the training process releases its lock."""
from pathlib import Path
from datetime import datetime,timezone
import fcntl,hashlib,json,os,time,traceback
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/augmentation_no_glm_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)
def audit():
 import numpy as np
 import pandas as pd
 import torch
 from sklearn.metrics import f1_score,log_loss
 frozen=json.loads((OUT/'frozen.json').read_text())
 for name,h in frozen['files_sha256'].items():assert sha(OUT/name)==h
 build=json.loads((ROOT/'research/20261117/augmentation_no_glm/build_manifest.json').read_text())
 for name,h in build['files_sha256'].items():assert sha(ROOT/name)==h
 result=json.loads((OUT/'results.json').read_text());selection=json.loads((OUT/'selections.json').read_text())
 assert sha(OUT/'selections.json')==result['selection_sha256']
 frame=pd.concat([pd.read_csv(OUT/'original.csv',dtype=str),pd.read_csv(OUT/'augmentation.csv',dtype=str)],ignore_index=True)
 ids=frame.id.tolist();lookup={v:i for i,v in enumerate(ids)};labels=frozen['labels']
 y=frame.model.map(dict(zip(labels,range(18)))).to_numpy()
 held=np.array([lookup[v] for v in frozen['partitions']['holdout']]);dev=np.array([lookup[v] for v in frozen['partitions']['dev']])
 excluded=np.array([lookup[v] for v in frozen['excluded_original_fit_ids']]);original=np.array([lookup[v] for v in frozen['partitions']['fit'] if v not in set(frozen['excluded_original_fit_ids'])]);synthetic=np.arange(2699,len(frame))
 assert not set(frame.model.iloc[np.r_[original,synthetic]])&set(frozen['excluded_training_labels'])
 predictions={}
 for name in ['control','natural','balanced']:
  with np.load(OUT/name/'holdout_predictions.npz',allow_pickle=False) as p:
   assert p['ids'].tolist()==frozen['partitions']['holdout'] and p['labels'].tolist()==labels
   probs=p['probabilities'];assert np.isfinite(probs).all() and np.allclose(probs.sum(1),1,atol=1e-5)
   correct=probs.argmax(1)==y[held]
   ba=float(np.mean([correct[y[held]==i].mean() for i in range(18)]))
   r=result['control'] if name=='control' else result['arms'][name]['holdout']
   assert abs(ba-r['balanced_accuracy'])<1e-10
   assert abs(float(f1_score(y[held],probs.argmax(1),average='macro'))-r['macro_f1'])<1e-10
   normalized=probs.astype(np.float64);normalized/=normalized.sum(1,keepdims=True)
   assert abs(float(log_loss(y[held],normalized,labels=np.arange(18)))-r['cross_entropy'])<1e-10
   predictions[name]=correct
  if name=='control':continue
  folder=OUT/name/'encoder';complete=json.loads((folder/'complete.json').read_text())
  assert complete==selection[name]['complete'] and sha(folder/'selected.pt')==complete['checkpoint_sha256']
  resume=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
  assert resume['step']==complete['optimizer_steps']==300
  assert all(k in resume for k in ['optimizer','python_rng','numpy_rng','torch_rng','cuda_rng'])
  assert sha(folder/'resume.pt')==selection[name]['audit']['resume_sha256']
  with np.load(folder/'training_exposure.npz',allow_pickle=False) as a,np.load(OUT/f'{name}_planned_schedule.npz') as plan:
   schedule=plan['indices'];expected=np.bincount(schedule.flatten(),minlength=len(frame))
   assert a['ids'].tolist()==ids and np.array_equal(a['counts'],expected) and np.array_equal(resume['observed'],expected)
   assert not expected[np.r_[dev,held,excluded]].any() and expected.sum()==4800
   assert expected[original].sum()==expected[synthetic].sum()==2400
   assert set(schedule[:,0::2].flatten())<=set(original) and set(schedule[:,1::2].flatten())<=set(synthetic)
  del resume
 groups=frame.prompt_id.iloc[held].to_numpy();unique=sorted(set(groups))
 for arm,base,key in [('natural','control','comparison'),('balanced','control','comparison'),('balanced','natural','balanced_vs_natural')]:
  delta=predictions[arm].astype(float)-predictions[base].astype(float)
  per_prompt=np.array([delta[groups==g].mean() for g in unique])
  rng=np.random.default_rng(20261114);boot=per_prompt[rng.integers(len(unique),size=(3000,len(unique)))].mean(1)*100
  ci=np.quantile(boot,[.025,.975]);comparison=result[key] if key=='balanced_vs_natural' else result['arms'][arm][key]
  assert np.allclose(ci,comparison['paired_prompt_ci95_pp'],atol=1e-10)
  assert abs(delta.mean()*100-comparison['delta_ba_pp'])<1e-10
 for arm in ['natural','balanced']:
  with np.load(OUT/'matched_controls'/arm/'holdout_predictions.npz') as baseline:
   assert baseline['ids'].tolist()==frozen['partitions']['holdout']
   previous=baseline['probabilities'].argmax(1)==y[held]
  delta=predictions[arm].astype(float)-previous.astype(float)
  per_prompt=np.array([delta[groups==g].mean() for g in unique]);rng=np.random.default_rng(20261114)
  ci=np.quantile(per_prompt[rng.integers(len(unique),size=(3000,len(unique)))].mean(1)*100,[.025,.975])
  comparison=result['arms'][arm]['matched_comparison']
  assert np.allclose(ci,comparison['paired_prompt_ci95_pp'],atol=1e-10)
  assert abs(delta.mean()*100-comparison['delta_ba_pp'])<1e-10
  glm=np.isin(y[held],[labels.index(x) for x in frozen['excluded_training_labels']]);assert glm.sum()==60
  for name,mask in [('glm',glm),('other_models',~glm)]:
   group=result['arms'][arm]['holdout_groups'][name]
   assert group['rows']==int(mask.sum())
   assert abs(group['accuracy']-predictions[arm][mask].mean())<1e-10
   assert abs(group['baseline_accuracy']-previous[mask].mean())<1e-10
 report=dict(passed=True,utc=datetime.now(timezone.utc).isoformat(),independent_saved_prediction_metrics=True,
             prompt_bootstrap_recomputed=True,matched_comparisons_verified=True,zero_glm_training_exposure=True,all18_classes_evaluated=True,exposure_and_resume_verified=True,all_frozen_hashes_verified=True,
             source_and_notebook_unchanged=True,selection_sha256=sha(OUT/'selections.json'),results_sha256=sha(OUT/'results.json'))
 save(OUT/'independent_audit.json',report)
 save(ROOT/'reports/augmentation_no_glm_execution_20261117.json',dict(status='complete_independently_audited',**report,results=result))
 return report

def main():
 with (OUT/'finalizer.lock').open('a') as observer:
  fcntl.flock(observer,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   if (OUT/'error.json').exists():
    save(OUT/'finalizer_state.json',dict(status='training_failed',error=json.loads((OUT/'error.json').read_text())));return
   state=json.loads((OUT/'gpu_state.json').read_text()) if (OUT/'gpu_state.json').exists() else {}
   if state.get('phase')=='complete':
    with (OUT/'gpu.lock').open('a') as lock:
     try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
     except BlockingIOError:time.sleep(5);continue
     report=audit();save(OUT/'finalizer_state.json',dict(status='complete',**report));print(json.dumps(report),flush=True);return
   save(OUT/'finalizer_state.json',dict(status='waiting_training',pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),training_phase=state.get('phase')))
   time.sleep(30)
if __name__=='__main__':
 try:main()
 except BaseException as exc:
  save(OUT/'independent_audit.json',dict(passed=False,error=repr(exc),traceback=traceback.format_exc()));raise
