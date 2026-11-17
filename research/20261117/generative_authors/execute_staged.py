"""Run the frozen experiment with a fresh CUDA process per author; no recipe changes."""
from pathlib import Path
from datetime import datetime,timezone
import argparse,fcntl,hashlib,importlib.util,json,os,subprocess,sys,time,traceback
ROOT=Path(__file__).resolve().parents[3];os.chdir(ROOT);SOURCE=Path(__file__).parent;OUT=ROOT/'outputs/generative_authors_v1'
def save(path,data):
 temp=path.with_suffix('.tmp');temp.write_text(json.dumps(data,indent=2)+'\n');temp.replace(path)
def check_sources():
 for name,h in json.loads((SOURCE/'build_manifest.json').read_text())['files_sha256'].items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
 assert ''.join(next(c for c in json.loads((ROOT/'notebooks/convergencia/qwen_generativo_por_autor.ipynb').read_text())['cells'] if c['id']=='definitions')['source'])==(SOURCE/'core.py').read_text()
def load_core():
 check_sources();spec=importlib.util.spec_from_file_location('frozen_author_core',SOURCE/'core.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m
class OneModelComplete(Exception):pass

def worker(stage,index):
 m=load_core();ctx=m.context()
 assert not (OUT/'USER_PAUSED.json').exists(),'User paused'
 if stage=='finish':
  assert (OUT/'dev_scores.npz').exists() and (OUT/'holdout_scores.npz').exists()
  result=m.finish(ctx);m.independent_audit();m.state('complete',holdout_accuracy=result['holdout']['accuracy']);return
 with m.gpu_lock():
  if stage=='train':
   author=ctx['labels'][index];m.state('loading_author',author=author,author_number=index+1,authors=18)
   m.train_author(ctx,index)
  elif stage in ['dev','holdout']:
   # Leave score_split itself unchanged. Once it persists one author's scores,
   # stop before loading a second model; the next worker reuses the verified cache.
   original_factory=m.new_model;loads=0
   def single_model(context,training=True):
    nonlocal loads
    if loads:raise OneModelComplete()
    loads+=1;return original_factory(context,training)
   m.new_model=single_model
   before=len(list((OUT/'scores'/stage).glob('*/complete.npz')))
   try:m.score_split(ctx,stage)
   except OneModelComplete:pass
   after=len(list((OUT/'scores'/stage).glob('*/complete.npz')))
   assert after==min(before+1,18),(before,after)
  else:raise ValueError(stage)

def call(stage,index=0):
 assert not (OUT/'USER_PAUSED.json').exists(),'User paused'
 command=[sys.executable,'-u','-B',str(Path(__file__).resolve()),'--worker',stage,'--index',str(index)]
 child=subprocess.Popen(command,cwd=ROOT,stdin=subprocess.DEVNULL)
 save(OUT/'orchestrator_state.json',dict(pid=os.getpid(),child_pid=child.pid,stage=stage,index=index,utc=datetime.now(timezone.utc).isoformat()))
 code=child.wait()
 if code:raise RuntimeError(f'{stage} worker {index} failed, exit code {code}')

def main():
 parser=argparse.ArgumentParser();parser.add_argument('--worker',choices=['train','dev','holdout','finish']);parser.add_argument('--index',type=int,default=0);args=parser.parse_args()
 if args.worker:return worker(args.worker,args.index)
 with (OUT/'orchestrator.lock').open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);check_sources()
  protocol=json.loads((OUT/'protocol.json').read_text());preflight=json.loads((OUT/'preflight.json').read_text())
  assert preflight['passed'] and preflight['protocol_sha256']==hashlib.sha256((OUT/'protocol.json').read_bytes()).hexdigest()
  for name,h in protocol['base']['files_sha256'].items():assert hashlib.sha256((ROOT/protocol['base']['local_path']/name).read_bytes()).hexdigest()==h,name
  selected={}
  for index,author in enumerate(protocol['labels']):
   call('train',index);selected[author]=json.loads((OUT/'authors'/author/'complete.json').read_text())
  p=OUT/'selections.json'
  if p.exists():assert json.loads(p.read_text())==selected
  else:save(p,selected)
  for split in ['dev','holdout']:
   while not (OUT/f'{split}_scores.npz').exists():call(split)
   if split=='dev':
    m=load_core();ctx=m.context()
    with m.np.load(OUT/'dev_scores.npz') as data:metrics=m.classification_metrics(data['targets'],data['scores'],ctx['labels'])
    save(OUT/'development_metrics.json',metrics)
  call('finish')
  save(OUT/'orchestrator_state.json',dict(status='complete',pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat()))
if __name__=='__main__':
 try:main()
 except BaseException as e:
  # A worker failure is retained even if its parent subsequently reports an exit code.
  record=dict(error=repr(e),traceback=traceback.format_exc(),pid=os.getpid(),utc=datetime.now(timezone.utc).isoformat())
  save(OUT/f'error_{os.getpid()}.json',record)
  if not (OUT/'error.json').exists():save(OUT/'error.json',record)
  raise
