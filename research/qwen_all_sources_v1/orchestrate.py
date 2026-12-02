"""One controller, global GPU lock, separate CUDA processes, no blind retries."""
from pathlib import Path
import fcntl,json,os,subprocess,sys,time,traceback
from datetime import datetime,timezone
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
SOURCE=Path(__file__).parent;OUT=ROOT/'outputs/qwen_all_sources_v1'
PYTHON='/home/sheng/venvs/ml/bin/python'
def save(phase,**kw):
 d=dict(phase=phase,pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat(),**kw)
 p=OUT/'orchestrator_state.json';q=p.with_suffix('.tmp');q.write_text(json.dumps(d,indent=2)+'\n');q.replace(p)
def child(stage,script='run.py'):
 with (OUT/'execution.log').open('a') as log:
  process=subprocess.Popen([PYTHON,'-u','-B',str(SOURCE/script),stage],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
  save(stage,child_pid=process.pid,child_script=script)
  while process.poll() is None:time.sleep(10)
  if process.returncode:raise RuntimeError(f'{script} {stage} failed with exit {process.returncode}; no automatic retry')
def solar_ready():
 solar=Path('/home/sheng/proyectos/filament-segmentation-2026')
 required={'mitb2-20261114':'comparison_complete','augmentation43':'complete'}
 if (solar/'runs/gpu_priority46/status.json').exists():required['gpu_priority46']='complete'
 for name,wanted in required.items():
  p=solar/'runs'/name/'status.json'
  if not p.exists() or json.loads(p.read_text()).get('phase')!=wanted:return False
 return not (solar/'runs/GPU_LOCK').exists()
def main():
 with (OUT/'controller.lock').open('a') as own:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
  assert json.loads((OUT/'cpu_checks.json').read_text())['passed']
  if (OUT/'error.json').exists():raise RuntimeError('Unresolved execution error: review before launch')
  with (ROOT/'outputs/ideas_convergence_v1/training.lock').open('a') as global_lock:
   while True:
    if not solar_ready():save('waiting_solar');time.sleep(30);continue
    try:fcntl.flock(global_lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:save('waiting_project_gpu_lock');time.sleep(30);continue
    if not solar_ready():fcntl.flock(global_lock,fcntl.LOCK_UN);time.sleep(30);continue
    free=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True).splitlines()[0])
    if free<6144:fcntl.flock(global_lock,fcntl.LOCK_UN);save('waiting_gpu_memory',free_mib=free);time.sleep(30);continue
    break
   if not (OUT/'lora_preflight.json').exists():child('preflight')
   if not (OUT/'empty_preflight.json').exists():child('preflight_empty')
   child('train')
   child('evaluate')
  child('final','check.py')
  save('complete_independently_audited')
if __name__=='__main__':
 try:main()
 except BaseException as e:
  save('failed',error=repr(e),traceback=traceback.format_exc());raise
