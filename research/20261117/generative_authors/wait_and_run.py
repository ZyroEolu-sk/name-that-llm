"""Wait for the current ablation's successful independent audit, then run the authorized generative pilot."""
from pathlib import Path
from datetime import datetime,timezone
import json,hashlib,fcntl,os,subprocess,time
ROOT=Path(__file__).resolve().parents[3];OUT=ROOT/'outputs/generative_authors_v1';PRE=ROOT/'outputs/augmentation_no_glm_v1';SOURCE=Path(__file__).parent
PY='/home/sheng/venvs/ml/bin/python'
def save(p,r):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(r,indent=2)+'\n');t.replace(p)
def main():
 with (OUT/'queue.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   if (OUT/'USER_PAUSED.json').exists():return
   if (PRE/'independent_audit.json').exists() and not (PRE/'error.json').exists():
    audit=json.loads((PRE/'independent_audit.json').read_text())
    if audit.get('passed'):
     assert hashlib.sha256((PRE/'results.json').read_bytes()).hexdigest()==audit['results_sha256'];break
   status='waiting_no_glm_review' if (PRE/'error.json').exists() else 'waiting_no_glm_completion'
   save(OUT/'queue_state.json',dict(status=status,pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat()));time.sleep(30)
  assert json.loads((OUT/'cpu_checks.json').read_text())['passed']
  assert not (OUT/'launch.json').exists(),'Already launched: inspect instead of duplicating'
  for name,h in json.loads((SOURCE/'build_manifest.json').read_text())['files_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
  command=[PY,'-u','-B',str(SOURCE/'execute.py')]
  with (OUT/'execution.log').open('a') as log:
   child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
   save(OUT/'launch.json',dict(pid=child.pid,command=command,utc=datetime.now(timezone.utc).isoformat(),preceding_audit_sha256=hashlib.sha256((PRE/'independent_audit.json').read_bytes()).hexdigest()))
   save(OUT/'queue_state.json',dict(status='running',pid=os.getpid(),child_pid=child.pid,utc=datetime.now(timezone.utc).isoformat()))
   code=child.wait()
  save(OUT/'queue_state.json',dict(status='complete' if code==0 else 'failed',exit_code=code,pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat()))
if __name__=='__main__':main()
