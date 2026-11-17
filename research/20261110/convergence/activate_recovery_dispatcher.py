"""Reload dispatcher after the current notebook, never interrupting GPU training."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/ideas_convergence_v1'
log=OUT/'queue_resume_20261111.log'
state=OUT/'recovery_dispatcher_activation.json'

def save(**data):
    data.update(updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),activation_pid=os.getpid())
    tmp=state.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2)+'\n');tmp.replace(state)

guard=(OUT/'recovery_activation.lock').open('a')
fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
old=json.loads((OUT/'queue_state.json').read_text())['pid']
save(status='waiting_for_notebook_completion',old_pid=old)
while True:
    q=json.loads((OUT/'queue_state.json').read_text())
    if q.get('pid')!=old:
        save(status='dispatcher_changed_no_action',old_pid=old,current_pid=q.get('pid'));raise SystemExit
    with log.open('rb') as f:
        f.seek(max(0,log.stat().st_size-4096));lines=f.read().decode(errors='replace').splitlines()
    marker=f"FINISHED {q.get('number')}"
    if lines and lines[-1]==marker:
        os.kill(old,signal.SIGSTOP)
        stopped=True
        try:
            again=json.loads((OUT/'queue_state.json').read_text())
            if again==q:
                with (OUT/'training.lock').open('a') as training:
                    fcntl.flock(training,fcntl.LOCK_EX|fcntl.LOCK_NB)
                    os.kill(old,signal.SIGTERM);os.kill(old,signal.SIGCONT);stopped=False
                    break
        except BlockingIOError:
            pass
        finally:
            if stopped:os.kill(old,signal.SIGCONT)
    time.sleep(.25)

for _ in range(100):
    try:
        with (OUT/'queue.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        break
    except BlockingIOError:time.sleep(.1)
else:
    save(status='old_dispatcher_did_not_release_lock',old_pid=old);raise SystemExit(1)
with log.open('ab',buffering=0) as stream:
    p=subprocess.Popen(['/home/sheng/venvs/ml/bin/python','-u',str(ROOT/'research/20261110/convergence/execute_queue.py')],
                       cwd=ROOT,stdin=subprocess.DEVNULL,stdout=stream,stderr=subprocess.STDOUT,start_new_session=True)
save(status='activated_between_notebooks',old_pid=old,new_pid=p.pid,completed_job=q['job'])
with (OUT/'seed_policy.lock').open('a') as lock:
    fcntl.flock(lock,fcntl.LOCK_EX)
    path=ROOT/'reports/convergence_execution_20261110.json';plan=json.loads(path.read_text());plan['local_queue_pid']=p.pid
    tmp=path.with_suffix('.activation.tmp');tmp.write_text(json.dumps(plan,indent=2)+'\n');tmp.replace(path)
