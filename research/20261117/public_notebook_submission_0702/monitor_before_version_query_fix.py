"""Create a private exact-code reproduction, submit its fixed version once, and observe."""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import time
import traceback
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/public_notebook_submission_0702_20261117'
REPORT=ROOT/'reports/public_notebook_submission_0702_20261117.json'
KERNEL='shengkaizhu/ntl-public-0702-reproduction'
EXPECTED='f480228d2e7d119599305090264223f6948b40141d1be261cd5c6cb55677b863'

def main():
    lock=(OUT/'monitor.lock').open('a')
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    state=json.loads(REPORT.read_text())
    def save(status,**kw):
        state.update(status=status,pid=os.getpid(),updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),**kw)
        tmp=REPORT.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(REPORT)
        print(json.dumps({'status':status,**kw}),flush=True)
    def write(name,obj):
        (OUT/name).write_text(json.dumps(obj,indent=2,default=str)+'\n')
    def read_call(fn):
        for attempt in range(5):
            try:return fn()
            except Exception as exc:
                if attempt==4:raise
                print('Read retry',attempt+1,type(exc).__name__,flush=True);time.sleep(20)
    try:
        assert state['execution_and_submission_authorized'] and state['license_uncertainty_accepted']
        metadata=json.loads((OUT/'kernel/kernel-metadata.json').read_text())
        source=OUT/'kernel'/metadata['code_file']
        assert hashlib.sha256(source.read_bytes()).hexdigest()==EXPECTED
        assert metadata['id']==KERNEL and metadata['is_private'] is True and metadata['enable_internet'] is False
        api=KaggleApi();api.authenticate()
        if state.get('push_request')=='requesting' or state.get('submission_request')=='requesting':
            raise RuntimeError('Uncertain remote write: reconcile remotely before any further write')
        if not state.get('kernel_created'):
            existing=read_call(lambda:api.competition_submissions('name-that-llm'))
            assert not any('ntl-public-0702-reproduction' in str(x.to_dict()) for x in existing),'Existing submission requires reconciliation'
            save('creating_private_kernel',push_request='requesting')
            response=api.kernels_push(str(OUT/'kernel'),timeout='32400',acc='NvidiaTeslaT4').to_dict()
            write('push_response.json',response)
            assert response.get('versionNumber') and response.get('url','').rstrip('/').endswith('/'+KERNEL),response
            save('kernel_created',push_request='accepted',push_response=response,kernel=KERNEL,kernel_created=True,version=response['versionNumber'])
        if not state.get('submission_ref'):
            while True:
                status=str(read_call(lambda:api.kernels_status(KERNEL)).status).upper()
                save('waiting_kernel',remote_status=status)
                if 'COMPLETE' in status:break
                if any(x in status for x in ('ERROR','FAIL','CANCEL')):
                    raise RuntimeError('Remote notebook failed: '+status)
                time.sleep(30)
            read_call(lambda:api.kernels_pull(KERNEL+'/'+str(state['version']),str(OUT/'remote_snapshot'),metadata=True,quiet=True))
            remote_meta=json.loads((OUT/'remote_snapshot/kernel-metadata.json').read_text())
            assert remote_meta['is_private'] is True and remote_meta['enable_internet'] is False
            remote_nb=json.loads((OUT/'remote_snapshot'/remote_meta['code_file']).read_text())
            local_nb=json.loads(source.read_text())
            def cells(nb):return [(c['cell_type'],''.join(c.get('source',[]))) for c in nb['cells']]
            assert cells(remote_nb)==cells(local_nb),'Remote source differs from fixed source'
            read_call(lambda:api.kernels_output(KERNEL,str(OUT/'output'),file_pattern=r'(^|/)submission[.]parquet$',quiet=True))
            files=list((OUT/'output').rglob('submission.parquet'));assert len(files)==1
            sub=pd.read_parquet(files[0]);test=pd.read_csv(ROOT/'data/test.csv',dtype=str)
            labels=set(pd.read_csv(ROOT/'data/train.csv',dtype=str).model)
            assert sub.columns.tolist()==['id','model'] and sub.id.is_unique and not sub.isna().any().any()
            assert sub.id.astype(str).tolist()==test.id.tolist() and set(sub.model)<=labels
            save('submitting_code',remote_cells_verified=True,remote_private_verified=True,submission_request='requesting',public_smoke_rows=len(sub))
            response=api.competition_submit_code(file_name='submission.parquet',competition='name-that-llm',kernel=KERNEL,kernel_version=state['version'],quiet=True,message='Private experimental reproduction of alexchilton/name-that-llm-0-702-all-public-what-failed v30, unchanged code and credits. Author reports 0.702; measuring reproducibility, not guaranteed score. Asset license review unresolved.').to_dict()
            write('submission_response.json',response);assert response.get('ref'),response
            save('submitted',submission_request='accepted',submitted=True,submission_ref=response['ref'])
        while True:
            entries=read_call(lambda:api.competition_submissions('name-that-llm'))
            matches=[x for x in entries if str(x.ref)==str(state['submission_ref'])]
            assert len(matches)==1
            entry=matches[0];row=entry.to_dict();row.update(status=str(entry.status),publicScore=entry.public_score,privateScore=entry.private_score)
            write('submission_status.json',row)
            status=str(entry.status).upper()
            save('competition_running',submission_status=row)
            if 'COMPLETE' in status:
                save('complete',submission_status=row);return
            if any(x in status for x in ('ERROR','FAIL','CANCEL')):
                save('competition_failed',submission_status=row);return
            time.sleep(60)
    except Exception as exc:
        save('error',error=repr(exc),traceback=traceback.format_exc());raise

if __name__=='__main__':main()
