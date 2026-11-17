"""Actual offline inference from the two fully fine-tuned encoders and SVC."""
import os
os.environ['HF_HUB_OFFLINE']='1';os.environ['TRANSFORMERS_OFFLINE']='1'
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0'
from pathlib import Path
import hashlib
import json
import shutil
import subprocess
import sys

matches=list(Path('/kaggle/input').rglob('ensemble.json'))
matches=[p for p in matches if (p.parent/'full_core.py').is_file()]
assert len(matches)==1,matches
bundle=matches[0].parent
manifest=json.loads((bundle/'manifest.json').read_text())
for rel,expected in manifest.items():
    p=bundle/rel
    with p.open('rb') as f:actual=hashlib.file_digest(f,'sha256').hexdigest()
    assert actual==expected,rel
subprocess.run([sys.executable,'-m','pip','install','--no-index','--no-deps','--find-links',str(bundle/'wheels'),
                'transformers==4.57.6','tokenizers==0.22.2','huggingface-hub==0.36.2','nltk==3.9.2','scikit-learn==1.6.1','joblib==1.5.3'],check=True)
code=Path('/kaggle/working/full_ensemble_code');code.mkdir(exist_ok=True)
for name in ['full_core.py','linguistic_library.py']:shutil.copy2(bundle/name,code/name)
sys.path.insert(0,str(code))
import pandas as pd
import torch
import full_core as core
torch.set_num_threads(2)
paths=[p for p in Path('/kaggle/input').rglob('test.csv') if 'name-that-llm' in str(p)]
assert len(paths)==1,paths
test=pd.read_csv(paths[0],dtype=str)
assert test.id.is_unique and test[['id','text']].notna().all().all()
core.infer(bundle,test,Path('/kaggle/working'))
sub=pd.read_parquet('/kaggle/working/submission.parquet')
assert sub.id.tolist()==test.id.tolist() and sub.columns.tolist()==['id','model']
assert set(sub.model)<=set(json.loads((bundle/'ensemble.json').read_text())['labels'])
print('Offline full-finetuning ensemble inference complete:',len(sub),flush=True)
