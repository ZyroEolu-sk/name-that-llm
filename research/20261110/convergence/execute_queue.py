"""Execute the user's per-idea notebooks; training is entirely inside their cells."""
from pathlib import Path
import os,json,time,datetime,fcntl,subprocess,traceback,threading,shutil,hashlib,re
import nbformat
from nbclient import NotebookClient
from seed_policy import apply_policy
ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/ideas_convergence_v1';OUT.mkdir(parents=True,exist_ok=True)
PLAN=apply_policy()
LOCAL_COUNT=PLAN['local_fits']
REMOTE_COUNT=PLAN['remote_fits']
assert all(j['condition'] not in PLAN.get('excluded_conditions',[]) for j in PLAN['jobs'])
KAGGLE='/home/sheng/venvs/ml/bin/kaggle'
def save(p,x):
 p=Path(p);x=dict(x,updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat())
 t=p.with_suffix('.tmp');t.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def refresh_report():
 result=subprocess.run(['/home/sheng/venvs/ml/bin/python',str(ROOT/'research/20261110/comparison_all/refresh.py')],cwd=ROOT,capture_output=True,text=True,timeout=900)
 if result.returncode:
  save(OUT/'comparison_refresh_error.json',dict(error=(result.stdout+result.stderr)[-3000:]))
def retry_corrected_seed42():
 path=ROOT/'reports/convergence_execution_20261110.json';plan=json.loads(path.read_text());run=plan['remote_runs']['42']
 if run.get('version',1)>=2 or run.get('retry_state')=='uncertain':return
 if time.time()-run.get('last_retry_unix',0)<600:return
 run.update(retry_state='requested',last_retry_unix=time.time());save(path,plan)
 try:
  r=subprocess.run([KAGGLE,'kernels','push','-p',str(ROOT/'notebooks/kaggle/convergence_originals_seed42'),'--accelerator','NvidiaTeslaT4','-t','43200'],capture_output=True,text=True,timeout=120)
  message=r.stdout+r.stderr;match=re.search(r'Kernel version (\d+) successfully pushed',message)
  run['retry_response']=message[-1800:]
  if match:run.update(version=int(match.group(1)),retry_state='accepted',push='accepted')
  elif 'Maximum batch GPU session count' in message:run['retry_state']='waiting_for_free_gpu_session'
  else:run['retry_state']='uncertain'
 except subprocess.TimeoutExpired:run['retry_state']='uncertain'
 save(path,plan)
def remote_watch():
 from remote_recovery import watch
 watch(save, refresh_report)
def wait_gpu():
 while True:
  busy=False
  old=ROOT/'outputs/experiments/splice_originals_v001/execution.lock'
  if old.exists():
   with old.open('a') as f:
    try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:busy=True
  r=subprocess.run(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],capture_output=True,text=True,check=True)
  gpu_pids=[line.strip() for line in r.stdout.splitlines() if line.strip().isdigit()]
  if not busy and not gpu_pids:return
  save(OUT/'queue_state.json',dict(status='waiting_for_existing_training',pid=os.getpid(),gpu_pids=gpu_pids,local_jobs=LOCAL_COUNT))
  time.sleep(30)
def execute(job):
 path=ROOT/job['notebook'];book=nbformat.read(path,as_version=4)
 assert book.metadata['name_that_llm']['engine_sha256']==PLAN['engine_sha256']
 os.environ['NTL_JOB_JSON']=json.dumps([{k:job[k] for k in ['condition','arm','seed']}])
 specroot=Path('/tmp/ntl-common-kernels');spec=specroot/'kernels/ntl-modernbert-common';spec.mkdir(parents=True,exist_ok=True)
 (spec/'kernel.json').write_text(json.dumps({'argv':[str(ROOT/'.venv-qwen-augmentation/bin/python'),'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'NTL ModernBERT','language':'python','env':{'USE_TF':'0','USE_FLAX':'0'}}))
 os.environ['JUPYTER_PATH']=str(specroot)+os.pathsep+os.environ.get('JUPYTER_PATH','')
 def persist(**kw):
  temp=path.with_suffix('.execution.ipynb');nbformat.write(book,temp);temp.replace(path)
 try:
  NotebookClient(book,timeout=None,kernel_name='ntl-modernbert-common',resources={'metadata':{'path':str(ROOT)}},on_cell_executed=persist).execute()
 finally:persist()
lock=(OUT/'queue.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
thread=threading.Thread(target=remote_watch,daemon=True);thread.start()
while True:
 PLAN=apply_policy();LOCAL_COUNT=PLAN['local_fits'];REMOTE_COUNT=PLAN['remote_fits']
 priority_pending=any(not (ROOT/p).exists() for p in PLAN.get('priority_comparisons_required',[]))
 if PLAN.get('local_paused_by_user') or priority_pending:
  save(OUT/'queue_state.json',dict(status='paused_for_priority_experiment',pid=os.getpid(),local_jobs=LOCAL_COUNT,reason=PLAN.get('local_pause_reason')))
  time.sleep(15)
  continue
 local=[j for j in PLAN['jobs'] if j['host']=='local'];assert len(local)==LOCAL_COUNT
 pending=[(number,j) for number,j in enumerate(local,1) if not (OUT/j['condition']/f"{j['arm']}_seed{j['seed']}"/'complete.json').exists()]
 if not pending:break
 number,job=pending[0]
 wait_gpu()
 save(OUT/'queue_state.json',dict(status='executing_notebook',job=job,number=number,local_jobs=LOCAL_COUNT,pid=os.getpid()))
 print('START',number,json.dumps(job),flush=True)
 try:execute(job)
 except Exception as e:
  save(OUT/'queue_state.json',dict(status='error',job=job,error=repr(e),pid=os.getpid()));traceback.print_exc();raise
 print('FINISHED',number,flush=True)
 try:refresh_report()
 except Exception as e:save(OUT/'comparison_refresh_error.json',dict(error=repr(e)))
save(OUT/'queue_state.json',dict(status='local_jobs_complete',local_jobs=LOCAL_COUNT,pid=os.getpid()))
# Keep importing remote results after local jobs complete; this does not launch duplicate work.
while thread.is_alive():thread.join(30)
save(OUT/'queue_state.json',dict(status='all_assigned_jobs_complete',local_jobs=LOCAL_COUNT,remote_jobs=REMOTE_COUNT,pid=os.getpid()))
