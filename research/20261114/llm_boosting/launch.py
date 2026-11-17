"""Start one durable worker; it waits for the predecessor and the shared GPU lock."""
import fcntl, hashlib, json, os, subprocess, time
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/llm_boosting_v1'
assert not (OUT/'USER_PAUSED.json').exists(), 'Paused by user; explicit resume authorization required'
with (OUT/'launch.lock').open('a') as launch_lock:
    fcntl.flock(launch_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    if (OUT/'launch.json').exists():
        prior=json.loads((OUT/'launch.json').read_text())
        try: os.kill(prior['pid'],0)
        except ProcessLookupError: pass
        else: raise RuntimeError('Existing worker is alive; do not duplicate it')
    with (OUT/'execution.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        assert not (OUT/'results.json').exists(), 'Already completed'
        plan=json.loads((OUT/'plan.json').read_text())
        source=ROOT/'research/20261114/llm_boosting/core.py'
        assert hashlib.sha256(source.read_bytes()).hexdigest()==plan['core_sha256']
    command=['/home/sheng/venvs/ml/bin/python','-u',str(ROOT/'research/20261114/llm_boosting/execute.py'),'--after-solar']
    with (OUT/'execution.log').open('a') as log:
        child=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    record=dict(pid=child.pid,command=command,launched_unix=time.time(),status='queued_after_solar',plan_sha256=hashlib.sha256((OUT/'plan.json').read_bytes()).hexdigest())
    (OUT/'launch.json').write_text(json.dumps(record,indent=2)+'\n')
    time.sleep(5)
    assert child.poll() is None, 'Worker exited; inspect execution.log'
    state=json.loads((OUT/'state.json').read_text()) if (OUT/'state.json').exists() else {'phase':'initializing_cpu_checks'}
    report=dict(status='queued',launch=record,state=state,plan=plan,cpu_checks=json.loads((OUT/'cpu_checks.json').read_text()),gpu_preflight='pending_until_GPU_free',results='pending',kaggle_submission='not submitted')
    (ROOT/'reports/llm_boosting_execution_20261114.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(launch=record,state=state),indent=2))
