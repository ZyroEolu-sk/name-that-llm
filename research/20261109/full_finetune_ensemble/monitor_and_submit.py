"""Audit remote results and submit exactly once under the user's instruction."""
from pathlib import Path
import datetime as dt
import fcntl
import hashlib
import json
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/full_finetune_ensemble_20261109'
STATE=ROOT/'reports/full_finetune_ensemble_execution_20261109.json'
api=KaggleApi();api.authenticate()

def save(s,phase,**kw):
    s.update(kw);s['phase']=phase;s['updated_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    t=STATE.with_suffix('.tmp');t.write_text(json.dumps(s,indent=2)+'\n');t.replace(STATE)
    print(json.dumps({k:s.get(k) for k in ['updated_utc','phase','remote_status','submission_ref']}),flush=True)

def one(root,name):
    p=list(Path(root).rglob(name));assert len(p)==1,(name,p);return p[0]

def pull(kernel,destination,pattern):
    api.kernels_output(kernel,str(destination),file_pattern=pattern,quiet=True,page_size=100)

def wait(s,kernel,phase):
    start=time.monotonic()
    while True:
        status=str(api.kernels_status(kernel).status).upper()
        save(s,phase,remote_status=status)
        if 'COMPLETE' in status:return
        if any(x in status for x in ['ERROR','FAIL','CANCEL']):
            pull(kernel,OUT/(phase+'_failure'),r'(?!)')
            save(s,phase+'_failed');raise RuntimeError(status)
        if time.monotonic()-start>9*3600:raise TimeoutError('Remote execution exceeded monitor window')
        time.sleep(30)

def audit(s):
    dest=OUT/'training_results'
    pull(s['train_kernel'],dest,r'(?:^|/)(?:ensemble[.]json|comparison[.]json|heldout_scores[.]npz|selection_scores[.]npz|.*gradient_audit[.]json|.*history[.]json|complete[.]json|token_audit[.]json|splits[.]json)$')
    meta=json.loads(one(dest,'ensemble.json').read_text());comp=json.loads(one(dest,'comparison.json').read_text())
    with (ROOT/'research/20261109/full_finetune_ensemble/core.py').open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==meta['core_sha256']
    frame=pd.read_csv(ROOT/'data/train.csv',dtype=str).set_index('id')
    arr=np.load(one(dest,'heldout_scores.npz'),allow_pickle=False);labels=arr['labels'].tolist()
    assert labels==meta['labels']
    y=frame.loc[arr['ids'].tolist()].model.map(dict(zip(labels,range(18)))).to_numpy()
    assert np.array_equal(y,arr['targets']) and len(y)==540
    assert set(comp['outer_fit_ids']).isdisjoint(comp['outer_valid_ids'])
    fit_groups=set(frame.loc[comp['outer_fit_ids']].prompt_id);valid_groups=set(frame.loc[comp['outer_valid_ids']].prompt_id)
    assert fit_groups.isdisjoint(valid_groups)
    assert set(frame.loc[comp['inner_fit_ids']].prompt_id).isdisjoint(set(frame.loc[comp['inner_dev_ids']].prompt_id))
    for arm in ['plain','linguistic_memory']:
        for stage,item in meta['gradient_audits'][arm].items():
            assert item['frozen_parameters']==0 and item['trainable_parameters']==item['total_parameters']
            assert item['parameters_without_gradient']==[]
            assert all(v>0 for v in item['watched_parameter_max_changes'].values())
    def norm(a):return (a-a.mean(-1,keepdims=True))/np.maximum(a.std(-1,keepdims=True),1e-8)
    mixed=sum(w*norm(arr[arm].astype(float)) for arm,w in zip(meta['members'],meta['weights']))
    assert np.allclose(mixed,arr['mixed'],atol=1e-8)
    for arm in meta['members']+['weighted_ensemble']:
        scores=mixed if arm=='weighted_ensemble' else arr[arm]
        assert np.isfinite(scores).all()
        assert abs(balanced_accuracy_score(y,scores.argmax(-1))-comp['scores'][arm])<1e-10
    selection=np.load(one(dest,'selection_scores.npz'),allow_pickle=False)
    sy=frame.loc[selection['ids'].tolist()].model.map(dict(zip(labels,range(18)))).to_numpy()
    assert np.array_equal(sy,selection['targets'])
    for row in comp['weight_grid']:
        values=sum(w*norm(selection[arm].astype(float)) for arm,w in zip(meta['members'],row['weights']))
        assert abs(balanced_accuracy_score(sy,values.argmax(-1))-row['balanced_accuracy'])<1e-10
    chosen=max(comp['weight_grid'],key=lambda r:(r['balanced_accuracy'],-sum((np.array(r['weights'])-1/3)**2),r['weights'][0]))
    assert chosen['weights']==meta['weights']==comp['weights']
    save(s,'training_audited',validation=comp['scores'],weights=meta['weights'],all_backbone_weights_trained=True)
    return meta,comp

def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'monitor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    s=json.loads(STATE.read_text())
    if s.get('submission_ref'):print('Already submitted; no duplicate.',s['submission_ref']);return
    if s.get('submission_state')=='requesting':raise RuntimeError('Uncertain prior submission: inspect history first')
    wait(s,s['train_kernel'],'training_running')
    meta,comp=audit(s)
    if not s.get('inference_version'):
        if s.get('inference_push_state')=='requesting':raise RuntimeError('Uncertain inference push: inspect kernel versions')
        save(s,'inference_push_requested',inference_push_state='requesting')
        response=api.kernels_push(str(ROOT/'notebooks/kaggle/full_finetune_ensemble_inference'),acc='NvidiaTeslaT4')
        result=response.to_dict();(OUT/'inference_push_response.json').write_text(json.dumps(result,indent=2))
        version=result.get('versionNumber',result.get('version_number'));assert version
        save(s,'inference_running',inference_version=version,inference_push_state='accepted')
    wait(s,s['inference_kernel'],'inference_running')
    dest=OUT/'inference_results'
    pull(s['inference_kernel'],dest,r'(?:^|/)(?:submission[.]parquet|inference_report[.]json|test_scores[.]npz)$')
    sub=pd.read_parquet(one(dest,'submission.parquet'));test=pd.read_csv(ROOT/'data/test.csv',dtype=str)
    assert sub.id.tolist()==test.id.tolist() and sub.columns.tolist()==['id','model'] and sub.id.is_unique
    assert sub.model.notna().all() and set(sub.model)<=set(meta['labels'])
    report=json.loads(one(dest,'inference_report.json').read_text())
    assert report['offline'] and report['weights']==meta['weights'] and report['core_sha256']==meta['core_sha256']
    message=(f"Full fine-tuning ModernBERT-base + joint linguistic-memory model + TF-IDF; inner-dev score weights {meta['weights']}; "
             f"outer prompt holdout BA {comp['scores']['weighted_ensemble']:.6f}, one seed. All backbone weights trained. Offline inference; experimental submission.")
    save(s,'submitting',submission_state='requesting',submission_message=message)
    response=api.competition_submit_code(file_name='submission.parquet',message=message,competition='name-that-llm',kernel=s['inference_kernel'],kernel_version=s['inference_version'],quiet=True)
    result=response.to_dict();(OUT/'submission_response.json').write_text(json.dumps(result,indent=2))
    assert result.get('ref');save(s,'submitted',submission_state='accepted',submission_ref=result['ref'])

if __name__=='__main__':main()
