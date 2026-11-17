"""Run a frozen notebook without editing its source; audit persisted classifications."""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[3]
os.chdir(ROOT)
OUT = ROOT/'outputs/screening_v1'
OUT.mkdir(parents=True, exist_ok=True)


def save(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, default=str)+'\n')
    temp.replace(path)


def main():
    assert not (OUT/'USER_PAUSED.json').exists(), 'User requested stop after first Qwen; resume only with explicit authorization'
    job = json.loads((OUT/'plan.json').read_text())['jobs'][int(sys.argv[1])]
    path = ROOT/job['notebook']
    assert hashlib.sha256(path.read_bytes()).hexdigest() == job['notebook_sha256']
    statefile = OUT/(job['id']+'_state.json')
    def state(status, **extra):
        save(statefile, dict(status=status, pid=os.getpid(), utc=dt.datetime.now(dt.timezone.utc).isoformat(), **extra))
        print(status, extra, flush=True)
    ns = {}
    try:
        solar = Path('/home/sheng/proyectos/filament-segmentation-2026/runs')
        while True:
            priority={}
            for name in ['mitb2-20261114','augmentation43','gpu_priority46']:
                p=solar/name/'status.json'
                if p.exists():priority[name]=json.loads(p.read_text()).get('phase')
            allowed=not (solar/'GPU_LOCK').exists() and all(v==('comparison_complete' if k=='mitb2-20261114' else 'complete') for k,v in priority.items())
            with (ROOT/'outputs/ideas_convergence_v1/training.lock').open('a') as h:
                try:
                    fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    free=True
                except BlockingIOError:free=False
            if allowed and free:break
            state('waiting_gpu',solar=priority,project_lock_free=free);time.sleep(30)
        book=json.loads(path.read_text())
        for cell in book['cells']:
            if cell['cell_type']!='code':continue
            state('running',cell=cell.get('id'))
            exec(compile(''.join(cell['source']),str(path)+':'+cell.get('id',''), 'exec'),ns)
        import numpy as np
        import pandas as pd
        from sklearn.metrics import balanced_accuracy_score
        frame=pd.read_csv(ROOT/'data/train.csv',dtype=str).set_index('id')
        verified=[]
        for p in (ROOT/job['output']).rglob('complete.json'):
            r=json.loads(p.read_text())
            pred=p.parent/'heldout.npz'
            if not pred.exists():continue
            a=np.load(pred,allow_pickle=False);labels=a['labels'].tolist()
            y=frame.loc[a['ids'].tolist()].model.map(dict(zip(labels,range(len(labels))))).to_numpy()
            assert np.array_equal(y,a['targets']) and np.isfinite(a['probabilities']).all()
            assert abs(balanced_accuracy_score(y,a['probabilities'].argmax(1))-r['balanced_accuracy'])<1e-10
            assert hashlib.sha256(pred.read_bytes()).hexdigest()==r['heldout_sha256']
            verified.append(str(p.relative_to(ROOT)))
        if job.get('audit_type')=='qwen_combo':
            folder=ROOT/job['output']
            assert json.loads((folder/'final_audit.json').read_text())['passed']
            for arm,r in json.loads((folder/'results.json').read_text())['arms'].items():
                p=folder/arm/'holdout_predictions.npz';a=np.load(p,allow_pickle=False)
                labels=a['labels'].tolist();y=frame.loc[a['ids'].tolist()].model.map(dict(zip(labels,range(len(labels))))).to_numpy()
                assert np.isfinite(a['probabilities']).all()
                assert abs(balanced_accuracy_score(y,a['probabilities'].argmax(1))-r['holdout']['balanced_accuracy'])<1e-10
                assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads((folder/arm/'final_audit.json').read_text())['predictions_sha256']
                verified.append(str(p.relative_to(ROOT)))
        if job.get('audit_type')=='local_reference':
            folder=ROOT/job['output'];r=json.loads((folder/'results.json').read_text())
            p=folder/'holdout_predictions.npz';a=np.load(p,allow_pickle=False)
            assert hashlib.sha256(p.read_bytes()).hexdigest()==r['predictions_sha256']
            labels=a['labels'].tolist();y=frame.loc[a['ids'].tolist()].model.map(dict(zip(labels,range(len(labels))))).to_numpy()
            assert np.array_equal(y,a['targets'])
            for row in r['summary']:
                pred=a[row['model']];assert np.isfinite(pred).all() and np.allclose(pred.sum(1),1)
                assert abs(balanced_accuracy_score(y,pred.argmax(1))-row['balanced_accuracy'])<1e-10
                verified.append(row['model'])
        assert len(verified)==job['fits'], (job['id'],len(verified),job['fits'])
        state('complete',verified_results=verified)
    except BaseException as exc:
        state('failed',error=repr(exc),traceback=traceback.format_exc())
        raise
    finally:
        for h in ns.get('LOCKS',[]):h.close()


if __name__=='__main__':main()
