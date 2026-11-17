from pathlib import Path
import json
import sys
import traceback
import nbformat
from nbclient import NotebookClient
from jupyter_client import KernelManager
from jupyter_client.kernelspec import KernelSpecManager

root=Path(__file__).resolve().parents[2]
mode=sys.argv[1]
assert mode in ['stability','distortion','fusion']
path=root/'notebooks/research_20261108'/f'{mode}.ipynb'
kernels=root/'outputs/research_20261108/kernels'
folder=kernels/'ntl-research';folder.mkdir(parents=True,exist_ok=True)
(folder/'kernel.json').write_text(json.dumps({'argv':['/home/sheng/venvs/ml/bin/python','-B','-m','ipykernel_launcher','-f','{connection_file}'],
 'display_name':'Name That LLM research','language':'python'}))
manager=KernelManager(kernel_name='ntl-research',kernel_spec_manager=KernelSpecManager(kernel_dirs=[str(kernels)]))
nb=nbformat.read(path,as_version=4)
client=NotebookClient(nb,km=manager,timeout=7200,allow_errors=False,resources={'metadata':{'path':str(root)}})
def cell_done(cell,cell_index,execute_reply):
 nbformat.write(nb,path)
 print(mode,'executed cell',cell_index,flush=True)
client.on_cell_executed=cell_done
try:
 client.execute()
 nbformat.write(nb,path)
 print(mode,'COMPLETE',flush=True)
except Exception:
 nbformat.write(nb,path)
 traceback.print_exc()
 raise
finally:
 if manager.has_kernel: manager.shutdown_kernel(now=True)
