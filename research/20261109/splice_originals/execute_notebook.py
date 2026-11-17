"""Execute the self-contained authorized notebook; no training implementation lives here."""
from pathlib import Path
import os,json,datetime,fcntl,traceback,hashlib
import nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[3]
PATH=ROOT/'notebooks/experimento_mezclas_originales.ipynb'
OUT=ROOT/'outputs/experiments/splice_originals_v001';OUT.mkdir(parents=True,exist_ok=True)
REPORT=ROOT/'reports/splice_originals_execution_20261109.json'
lock=(OUT/'execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
specroot=Path('/tmp/ntl-common-kernels');spec=specroot/'kernels'/'ntl-modernbert-common';spec.mkdir(parents=True,exist_ok=True)
if not (spec/'kernel.json').exists():
 (spec/'kernel.json').write_text(json.dumps({'argv':[str(ROOT/'.venv-qwen-augmentation/bin/python'),'-m','ipykernel_launcher','-f','{connection_file}'],'display_name':'NTL ModernBERT','language':'python','env':{'USE_TF':'0','USE_FLAX':'0'}}))
os.environ['JUPYTER_PATH']=str(specroot)+os.pathsep+os.environ.get('JUPYTER_PATH','')
notebook=nbformat.read(PATH,as_version=4)
actual=hashlib.sha256((notebook.cells[4].source+'\n'+notebook.cells[2].source+'\n'+notebook.cells[6].source).encode()).hexdigest()
assert actual==notebook.metadata['name_that_llm']['implementation_sha256']
state=dict(status='running',experimental=True,pid=os.getpid(),notebook=str(PATH.relative_to(ROOT)),
    output=str(OUT.relative_to(ROOT)),dataset='data/experiments/splice_originals_v001',training_runs=2,
    seed=42,conditions=['all_splices','repeated_originals'],implementation_sha256=actual,
    authorization='User explicitly requested all 163970 original-only splices, isolated experimental storage and training; accepted pre-generation size estimate and said genial, adelante.',
    remote_upload=False,progress='outputs/experiments/splice_originals_v001/state.json')
def save():
 state['updated_utc']=datetime.datetime.now(datetime.timezone.utc).isoformat()
 tmp=REPORT.with_suffix('.tmp');tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(REPORT)
 notebook.metadata['name_that_llm']['execution_status']=state['status']
 temp=PATH.with_suffix('.execution.ipynb');nbformat.write(notebook,temp);temp.replace(PATH)
def on_start(cell,cell_index,**kwargs):
 state.update(active_cell=cell_index,active_code=cell.source.splitlines()[0][:180]);save()
 print(state['updated_utc'],'START',cell_index,state['active_code'],flush=True)
def on_done(cell,cell_index,**kwargs):
 state['last_completed_cell']=cell_index;save();print('FINISHED',cell_index,flush=True)
save()
try:
 NotebookClient(notebook,timeout=None,kernel_name='ntl-modernbert-common',resources={'metadata':{'path':str(ROOT)}},on_cell_start=on_start,on_cell_executed=on_done).execute()
 run=json.loads((OUT/'state.json').read_text());assert run['status']=='complete',run
 state['status']='complete';save();print('COMPLETE',flush=True)
except BaseException as e:
 state.update(status='error',error=type(e).__name__+': '+str(e)[:1800]);save();traceback.print_exc();raise
