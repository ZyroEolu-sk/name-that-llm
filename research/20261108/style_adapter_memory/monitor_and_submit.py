"""Finish the explicitly requested private Kaggle run and one code submission.

Durable state, a single supervisor lock, no retry of uncertain submissions.
All predictions are checked before the authorized competition submission.
"""
from pathlib import Path
import datetime as dt
import fcntl
import hashlib
import json
import re
import sys
import time
import numpy as np
import pandas as pd
from sklearn.metrics import balanced_accuracy_score
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/style_adapter_memory_20261108'
STATE=ROOT/'reports/style_adapter_memory_execution_20261108.json'
API=KaggleApi();API.authenticate()


def sha(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(state,phase=None,**kwargs):
    state.update(kwargs)
    if phase:state['phase']=phase
    state['updated_utc']=dt.datetime.now(dt.timezone.utc).isoformat()
    temp=STATE.with_suffix('.tmp');temp.write_text(json.dumps(state,indent=2)+'\n');temp.replace(STATE)
    print(json.dumps({k:state.get(k) for k in ['updated_utc','phase','train_version','inference_version','submission_ref']}),flush=True)


def wait_for(kernel,state,phase):
    started=time.monotonic();iteration=0
    while True:
        response=API.kernels_status(kernel)
        status=str(response.status).upper()
        if 'COMPLETE' in status:return
        if any(s in status for s in ['ERROR','CANCEL','FAIL']):
            save(state,phase+'_failed',remote_status=status)
            API.kernels_output(kernel,str(OUT/(phase+'_failure')),file_pattern='__no_files__',quiet=True,page_size=100)
            raise RuntimeError(f'{kernel}: {status}')
        if time.monotonic()-started>9*3600:raise TimeoutError('Remote run exceeded nine-hour monitor window')
        if iteration%4==0:save(state,phase,remote_status=status)
        iteration+=1;time.sleep(25)


def pull(kernel,dest,pattern):
    files,_=API.kernels_output(kernel,str(dest),file_pattern=pattern,quiet=True,page_size=100)
    return [Path(x) for x in files]


def one(root,name):
    files=list(Path(root).rglob(name));assert len(files)==1,(name,files)
    return files[0]


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    lock=(OUT/'monitor.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads(STATE.read_text())
    if state.get('submission_ref'):
        print('Submission already recorded; no duplicate.',state['submission_ref']);return
    if state.get('submission_state')=='requesting':
        raise RuntimeError('Previous submission outcome is uncertain; inspect competition history before retry.')
    wait_for(state['train_kernel'],state,'training_running')
    save(state,'auditing_training')
    dest=OUT/'training_results'
    pull(state['train_kernel'],dest,r'(?:^comparison[.]json$|style_memory_bundle/(?:heads/(?:comparison[.]json|heldout_probabilities[.]npz)|model_meta[.]json|provenance[.]json|qwen_reproduction[.]json)$)')
    comp=json.loads((dest/'comparison.json').read_text())
    nested=one(dest/'style_memory_bundle/heads','comparison.json')
    assert json.loads(nested.read_text())==comp
    arrays=np.load(one(dest,'heldout_probabilities.npz'),allow_pickle=False)
    frame=pd.read_csv(ROOT/'data/train.csv').set_index('id')
    labels=arrays['labels'].tolist();ids=arrays['ids'].tolist()
    expected=frame.loc[ids].model.map({x:i for i,x in enumerate(labels)}).to_numpy()
    assert len(ids)==540 and len(set(ids))==540 and np.array_equal(expected,arrays['targets'])
    assert set(ids)==set(comp['outer_valid_ids']) and set(ids).isdisjoint(comp['outer_fit_ids'])
    for arm in ['control','linguistic','memory']:
        probabilities=arrays[arm]
        assert probabilities.shape==(3,540,18) and np.isfinite(probabilities).all()
        assert np.allclose(probabilities.sum(-1),1,atol=1e-5)
        scores=[float(balanced_accuracy_score(expected,p.argmax(1))) for p in probabilities]
        assert np.allclose(scores,comp['arms'][arm]['per_seed_ba'],atol=1e-10)
        assert abs(np.mean(scores)-comp['arms'][arm]['mean_seed_ba'])<1e-10
    chosen=max(['linguistic','memory'],key=lambda k:(np.mean(comp['selection'][k]),k=='linguistic'))
    assert chosen==comp['selected']
    model_meta=json.loads(one(dest,'model_meta.json').read_text())
    assert model_meta['selected']==chosen
    implementation=ROOT/'research/20261108/style_adapter_memory/implementation.py'
    assert sha(implementation)==model_meta['implementation_sha256']
    repro=json.loads(one(dest,'qwen_reproduction.json').read_text());assert repro['argmax_agreement']>=.99
    audit={'checked_utc':dt.datetime.now(dt.timezone.utc).isoformat(),'selected':chosen,
      'scope':comp['scope'],'arms':comp['arms'],'frozen_qwen_ba':comp['frozen_qwen_ba'],
      'independent_recomputation':'All 3x3 seed BA values, held-out IDs, targets, normalization and development-only architecture choice verified.',
      'implementation_sha256':model_meta['implementation_sha256'],'qwen_reproduction':repro}
    (ROOT/'reports/style_adapter_memory_results_20261108.json').write_text(json.dumps(audit,indent=2)+'\n')
    save(state,'training_audited',selected=chosen,validation=comp['arms'][chosen])
    if not state.get('inference_version'):
        if state.get('inference_push')=='requesting':raise RuntimeError('Uncertain inference push; inspect kernel versions.')
        folder=ROOT/'notebooks/kaggle/style_adapter_memory_inference'
        metadata=json.loads((folder/'kernel-metadata.json').read_text())
        assert metadata['enable_internet'] is False and metadata['is_private'] is True
        assert metadata['kernel_sources']==[state['train_kernel']]
        save(state,'inference_push_requested',inference_push='requesting',inference_code_sha256=sha(folder/'inference.py'))
        response=API.kernels_push(str(folder),acc='NvidiaTeslaT4')
        record=response.to_dict()
        (OUT/'inference_push_response.json').write_text(json.dumps(record,indent=2)+'\n')
        version=record.get('versionNumber',record.get('version_number'))
        assert version is not None,record
        save(state,'inference_running',inference_push='accepted',inference_version=int(version))
    wait_for(state['inference_kernel'],state,'inference_running')
    dest=OUT/'inference_results'
    pull(state['inference_kernel'],dest,r'(?:^|/)(?:submission[.]parquet|inference_report[.]json|test_probabilities[.]npz)$')
    sub=pd.read_parquet(one(dest,'submission.parquet'))
    test=pd.read_csv(ROOT/'data/test.csv')
    assert sub.columns.tolist()==['id','model'] and sub.id.tolist()==test.id.tolist()
    assert sub.id.is_unique and sub.model.notna().all() and set(sub.model)<=set(labels)
    ir=json.loads(one(dest,'inference_report.json').read_text())
    assert ir['offline'] is True and ir['memory_updates'] is False
    assert ir['implementation_sha256']==model_meta['implementation_sha256']
    local_ba=comp['arms'][chosen]['mean_seed_ba']
    message=(f'Experimental linguistic-memory-v1 20261108: frozen Qwen14B-LoRA + {chosen} branch; '
       f'3 head seeds, inner-dev selection; component holdout mean BA {local_ba:.6f}. '
       'Offline inference. Separate from historical full ensemble; no leaderboard improvement claim.')
    save(state,'submitting',submission_state='requesting',submission_message=message,
      submission_file_sha256=sha(one(dest,'submission.parquet')))
    response=API.competition_submit_code(file_name='submission.parquet',message=message,
      competition='name-that-llm',kernel=state['inference_kernel'],kernel_version=state['inference_version'],quiet=True)
    record=response.to_dict();(OUT/'competition_submission_response.json').write_text(json.dumps(record,indent=2)+'\n')
    ref=record.get('ref');assert ref is not None,record
    save(state,'submitted',submission_state='accepted',submission_ref=ref)


if __name__=='__main__':
    try:main()
    except Exception as error:
        print(type(error).__name__,str(error),flush=True)
        raise
