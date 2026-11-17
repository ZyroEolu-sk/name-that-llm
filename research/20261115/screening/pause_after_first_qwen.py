"""Honor the requested stop after the first Qwen, preserving its completed training."""
import datetime as dt
import fcntl
import hashlib
import json
import os
from pathlib import Path
import signal
import time
import traceback

ROOT=Path(__file__).resolve().parents[3]
QUEUE=ROOT/'outputs/screening_v1'
CAMPAIGN=ROOT/'outputs/screening_qwen_combo_v1'
REPORT=ROOT/'reports/screening_pause_after_first_qwen_20261115.json'


def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()


def save(p,value):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)


def main():
    lock=(QUEUE/'pause_after_first.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    request=json.loads((QUEUE/'stop_after_first_qwen.json').read_text())
    pid=request['training_pid'];folder=CAMPAIGN/'many8_mean/encoder'
    def live():
        p=Path(f'/proc/{pid}/stat')
        if not p.exists():return False
        values=p.read_text().split()
        assert values[21]==request['training_start_ticks'],'PID reused; refusing to signal unrelated process'
        return values[2]!='Z'
    def report(status,**kw):
        r=dict(status=status,utc=dt.datetime.now(dt.timezone.utc).isoformat(),watcher_pid=os.getpid(),training_pid=pid,**kw)
        save(REPORT,r);print(json.dumps(r),flush=True)
        return r
    report('waiting_first_training_completion')
    try:
        while not (folder/'complete.json').exists():
            if not live():raise RuntimeError('First Qwen exited before completion; checkpoints preserved, do not resume automatically')
            time.sleep(.1)
        # Freeze before reading large checkpoint files so the next arm cannot start training.
        if live():os.kill(pid,signal.SIGSTOP)
        import torch
        record=json.loads((folder/'complete.json').read_text())
        assert record['status']=='complete'
        assert sha(folder/'selected.pt')==record['checkpoint_sha256']
        assert sha(folder.parent/'protocol.json')==record['protocol_sha256']
        protocol=json.loads((folder.parent/'protocol.json').read_text())
        assert sha(ROOT/'research/20261115/screening/qwen_combo.py')==protocol['code_sha256']
        resume=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False)
        required=['adapter','head','optimizer','python_rng','numpy_rng','torch_rng','cuda_rng','observed','protocol_sha256']
        assert all(k in resume for k in required)
        assert resume['optimizer']['state'] and resume['cuda_rng']
        assert resume['protocol_sha256']==record['protocol_sha256']
        assert resume['step']==record['optimizer_steps']
        resume_sha=sha(folder/'resume.pt')
        parent=json.loads((CAMPAIGN/'protocol.json').read_text())
        import pandas as pd
        frame=pd.read_csv(ROOT/'data/train.csv',dtype=str)
        lookup={v:i for i,v in enumerate(frame.id)}
        reserved=[lookup[v] for k in ['dev','holdout'] for v in parent['partitions'][k]]
        assert not resume['observed'][reserved].any()
        del resume
        model_plan=json.loads((QUEUE/'plan.json').read_text())
        job=next(j for j in model_plan['jobs'] if j['id']=='qwen_combo')
        assert sha(ROOT/job['notebook'])==job['notebook_sha256']
        verification=dict(first_training_complete=True,training_steps=record['optimizer_steps'],
            selected_step=record['selected_step'],best_development_ba=record['best_development_ba'],
            stop_reason=record['stop_reason'],selected_sha256=record['checkpoint_sha256'],resume_sha256=resume_sha,
            optimizer_rng_verified=True,zero_dev_holdout_training_exposure=True,source_and_notebook_unchanged=True,
            heldout_evaluated=False,second_training_checkpoint_exists=(CAMPAIGN/'many8_pool/encoder/resume.pt').exists())
        assert not verification['second_training_checkpoint_exists'],'Second arm unexpectedly started; preserve it and investigate'
        if live():
            os.kill(pid,signal.SIGTERM);os.kill(pid,signal.SIGCONT)
        for _ in range(300):
            if not live():break
            time.sleep(.1)
        assert not live(),'Training process did not exit'
        free=[]
        for p in [CAMPAIGN/'gpu.lock',ROOT/'outputs/ideas_convergence_v1/training.lock']:
            with p.open('a') as h:
                deadline=time.monotonic()+30
                while True:
                    try:
                        fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB)
                        break
                    except BlockingIOError:
                        if time.monotonic()>=deadline:raise
                        time.sleep(.25)
                free.append(str(p.relative_to(ROOT)))
        final=report('paused_after_first_qwen',**verification,released_locks=free,
            pending=['many8_pool training','seal both selections then holdout comparison','local reference extraction/classification'],
            resume_requires_explicit_user_instruction=True)
        for p in [QUEUE/'USER_PAUSED.json',CAMPAIGN/'USER_PAUSED.json']:save(p,final)
        save(QUEUE/'state.json',dict(final,job='qwen_combo'))
        save(QUEUE/'qwen_combo_state.json',dict(final,status='paused_partial_campaign'))
        save(CAMPAIGN/'gpu_state.json',dict(final,phase='user_paused',arm='many8_mean_complete'))
    except BaseException as exc:
        # User asked to stop; never let a failed audit advance the next arm.
        if live():
            os.kill(pid,signal.SIGTERM)
            try:os.kill(pid,signal.SIGCONT)
            except ProcessLookupError:pass
        final=report('stopped_audit_requires_review',error=repr(exc),traceback=traceback.format_exc(),resume_requires_explicit_user_instruction=True)
        save(QUEUE/'state.json',final)
        raise


if __name__=='__main__':main()
