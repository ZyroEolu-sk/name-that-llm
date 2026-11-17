"""Run only the shared GPU parser cells, independently of cancelled old fits."""
import datetime
import fcntl
import json
import os
from pathlib import Path
import traceback
import nbformat
from nbclient import NotebookClient

ROOT=Path(__file__).resolve().parents[3]
OUT=ROOT/'outputs/syntax_labels_v1'
lock=(OUT/'feature_execution.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
source=ROOT/'notebooks/convergencia/sintaxis_jerarquica.ipynb'
original=nbformat.read(source,as_version=4)
book=nbformat.v4.new_notebook(cells=[c for c in original.cells if c.metadata.get('ntl_layout', {}).get('original_cell_id', c.id) in ['design','syntax-features','extract']],metadata=original.metadata)
specroot=OUT/'jupyter';spec=specroot/'kernels/ntl-syntax-features';spec.mkdir(parents=True,exist_ok=True)
(spec/'kernel.json').write_text(json.dumps(dict(argv=[str(ROOT/'.venv-syntax-parser/bin/python'),'-m','ipykernel_launcher','-f','{connection_file}'],display_name='NTL Syntax Features',language='python',env=dict(USE_TF='0',USE_FLAX='0',NTL_SYNTAX_PHASE='features'))))
os.environ['JUPYTER_PATH']=str(specroot)+os.pathsep+os.environ.get('JUPYTER_PATH','')
os.environ['NTL_SYNTAX_PHASE']='features'
def state(status,**extra):
    p=OUT/'feature_execution_state.json';p.write_text(json.dumps(dict(status=status,pid=os.getpid(),updated_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**extra),indent=2)+'\n')
state('executing')
try:
    NotebookClient(book,timeout=None,kernel_name='ntl-syntax-features',resources={'metadata':{'path':str(ROOT)}}).execute()
    state('complete')
except Exception as e:
    state('error',error=repr(e));traceback.print_exc();raise
finally:
    nbformat.write(book,OUT/'features_executed.ipynb')
