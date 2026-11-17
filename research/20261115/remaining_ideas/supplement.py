"""Run the newly implemented GPU jobs after the existing notebook queue releases its lock."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/remaining_ideas_20261115'


def main():
    if (OUT/'superseded_by_screening.json').exists():
        print('Superseded by outputs/screening_v1; expanded variants are deferred.',flush=True)
        return
    lock=(OUT/'supplement.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    with (OUT/'queue.lock').open('a') as first:
        while True:
            if (OUT/'USER_PAUSED.json').exists():return
            try:fcntl.flock(first,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                (OUT/'supplement_state.json').write_text(json.dumps(dict(status='waiting_existing_queue',pid=os.getpid()))+'\n');time.sleep(30)
    plan=json.loads((OUT/'plan.json').read_text())
    for i,job in enumerate(plan['jobs']):
        if i<3:continue
        if (OUT/'USER_PAUSED.json').exists():return
        p=OUT/(job['id']+'_state.json')
        if p.exists() and json.loads(p.read_text()).get('status')=='complete':continue
        with (OUT/(job['id']+'.log')).open('a') as log:
            child=subprocess.Popen([job['python'],'-u','-B',str(ROOT/'research/20261115/remaining_ideas/run_notebook.py'),str(i)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',MPLBACKEND='Agg'))
            (OUT/'supplement_state.json').write_text(json.dumps(dict(status='running',job=job['id'],pid=os.getpid(),child_pid=child.pid))+'\n')
            code=child.wait();print(job['id'],'exit',code,flush=True)
    (OUT/'supplement_state.json').write_text(json.dumps(dict(status='assigned_jobs_finished',pid=os.getpid(),all_ideas_complete=False))+'\n')


if __name__=='__main__':main()
