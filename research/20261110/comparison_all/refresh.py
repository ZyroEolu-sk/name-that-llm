"""Execute the read-only results notebook and persist its outputs."""
from pathlib import Path
import fcntl,nbformat
from nbclient import NotebookClient
ROOT=Path(__file__).resolve().parents[3]
lock=(ROOT/'reports/comparison_all_20261110/refresh.lock').open('a')
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
path=ROOT/'notebooks/comparacion_todos_los_experimentos.ipynb'
book=nbformat.read(path,as_version=4)
try:
 NotebookClient(book,timeout=600,kernel_name='ml',resources={'metadata':{'path':str(ROOT)}}).execute()
finally:
 temp=path.with_suffix('.refresh.ipynb');nbformat.write(book,temp);temp.replace(path)
