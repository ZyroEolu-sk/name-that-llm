"""Sequential GPU queue. Completed jobs are never repeated; failures stay visible."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import time

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/remaining_ideas_20261115'


def main():
    if (OUT/'superseded_by_screening.json').exists():
        print('Superseded by outputs/screening_v1; do not restart the expanded queue.',flush=True)
        return
    with (OUT/'queue.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        plan=json.loads((OUT/'plan.json').read_text())
        for i,job in enumerate(plan['jobs']):
            if (OUT/'USER_PAUSED.json').exists():return
            p=OUT/(job['id']+'_state.json')
            if p.exists() and json.loads(p.read_text())['status']=='complete':continue
            with (OUT/(job['id']+'.log')).open('a') as log:
                child=subprocess.Popen([job['python'],'-u','-B',str(ROOT/'research/20261115/remaining_ideas/run_notebook.py'),str(i)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',MPLBACKEND='Agg'))
                (OUT/'queue_state.json').write_text(json.dumps(dict(status='running',job=job['id'],pid=os.getpid(),child_pid=child.pid,utc=dt.datetime.now(dt.timezone.utc).isoformat()),indent=2)+'\n')
                code=child.wait()
                if code!=0:
                    print('Job failed, preserving outputs:',job['id'],code,flush=True)
        statuses={j['id']:json.loads((OUT/(j['id']+'_state.json')).read_text()).get('status') if (OUT/(j['id']+'_state.json')).exists() else 'unknown' for j in plan['jobs']}
        (OUT/'queue_state.json').write_text(json.dumps(dict(status='queue_finished',jobs=statuses,pid=os.getpid(),all_ideas_complete=False),indent=2)+'\n')


if __name__=='__main__':main()
