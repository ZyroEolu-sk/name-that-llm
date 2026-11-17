"""Run reduced pilots and record development-based expansion eligibility."""
import datetime as dt
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/screening_v1'


def read(p):return json.loads(p.read_text()) if p.exists() else {}


def save(p,value):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)


def main():
    lock=(OUT/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    plan=read(OUT/'plan.json')
    def state(status,**kw):save(OUT/'state.json',dict(status=status,pid=os.getpid(),utc=dt.datetime.now(dt.timezone.utc).isoformat(),**kw))
    while not (ROOT/'outputs/remaining_ideas_20261115/active_narrowing.json').exists():
        if (OUT/'USER_PAUSED.json').exists():state('user_paused');return
        state('waiting_active_arm_to_finish');time.sleep(5)
    for i,job in enumerate(plan['jobs']):
        if (OUT/'USER_PAUSED.json').exists():state('user_paused');return
        if read(OUT/(job['id']+'_state.json')).get('status')=='complete':continue
        if job.get('gate')=='cnn_development_plus_1pp':
            a=read(ROOT/'outputs/syntax_cnn_v1/hybrid_head/syntax_seed44/complete.json')
            b=read(ROOT/'outputs/syntax_deep_v2/deep_head/syntax_seed44/complete.json')
            delta=100*(a['best_development_ba']-b['best_development_ba'])
            save(OUT/'scope_gate.json',dict(metric='development_BA',delta_pp=delta,threshold_pp=1.,eligible=delta>=1.))
            if delta<1.:
                save(OUT/(job['id']+'_state.json'),dict(status='deferred_by_development_gate',delta_pp=delta));continue
        with (OUT/(job['id']+'.log')).open('a') as log:
            child=subprocess.Popen([job['python'],'-u','-B',str(ROOT/'research/20261115/screening/run_notebook.py'),str(i)],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,USE_TF='0',USE_FLAX='0',TOKENIZERS_PARALLELISM='false',MPLBACKEND='Agg'))
            state('running',job=job['id'],child_pid=child.pid)
            code=child.wait();print(job['id'],code,flush=True)
    eligibility=[]
    fg=ROOT/'outputs/screening_focal_gram_v1'
    if (fg/'selections.json').exists():
        s=read(fg/'selections.json')
        for arm,controls in [('focal2',['ce']),('gram32',['ce_smooth','capacity32'])]:
            delta=min(100*(s[arm]['best_development_ba']-s[c]['best_development_ba']) for c in controls)
            eligibility.append(dict(idea=arm,controls=controls,development_delta_pp=delta,eligible=delta>=1.))
    q=ROOT/'outputs/screening_qwen_combo_v1'
    if (q/'selections.json').exists():
        s=read(q/'selections.json');delta=100*(s['many8_pool']['best_development_ba']-s['many8_mean']['best_development_ba'])
        eligibility.append(dict(idea='many8_pool',development_delta_pp=delta,eligible=delta>=1.))
    ref=ROOT/'outputs/screening_local_reference_v1'
    if (ref/'selections.json').exists():
        s=read(ref/'selections.json');delta=100*(s['qwen_pca_surprise']['development']['balanced_accuracy']-s['qwen_pca']['development']['balanced_accuracy'])
        eligibility.append(dict(idea='local_surprise',development_delta_pp=delta,eligible=delta>=1.))
    save(OUT/'expansion_eligibility.json',dict(metric='development_BA',threshold_pp=1.,ideas=eligibility,automatic_expansion=False,warning='Exploratory selection; no independent confirmation and no definitive rejection from short-budget negatives'))
    states={j['id']:read(OUT/(j['id']+'_state.json')).get('status','unknown') for j in plan['jobs']}
    state('screening_finished',jobs=states,all_assigned_succeeded=all(v in ['complete','deferred_by_development_gate'] for v in states.values()))


if __name__=='__main__':main()
