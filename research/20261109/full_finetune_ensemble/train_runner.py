"""Run two independent fully trainable members, then select score weights."""
import os
os.environ['USE_TF']='0';os.environ['USE_FLAX']='0';os.environ['TOKENIZERS_PARALLELISM']='false'
from pathlib import Path
import hashlib
import importlib.metadata
import json
import shutil
import subprocess
import sys
import time

import joblib
import numpy as np
import pandas as pd
import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer
import nltk

import full_core as core

ROOT=Path('/kaggle/working/full_ensemble_bundle')
ROOT.mkdir(parents=True,exist_ok=True)
DATA=next(p.parent for p in Path('/kaggle/input').rglob('train.csv') if (p.parent/'test.csv').is_file() and 'name-that-llm' in str(p))
train=pd.read_csv(DATA/'train.csv',dtype=str)
assert len(train)==2699 and train.id.is_unique and train.model.nunique()==18
assert train[['text','model','prompt_id']].notna().all().all()
labels=sorted(train.model.unique());y=train.model.map(dict(zip(labels,range(18)))).to_numpy()
splits=core.split_indices(train)
core.save_json(ROOT/'splits.json',{k:v.tolist() for k,v in splits.items()})
train.to_csv(ROOT/'train.csv',index=False)
shutil.copy2(core.__file__,ROOT/'full_core.py')
shutil.copy2(core.ling.__file__,ROOT/'linguistic_library.py')
base=snapshot_download(core.CFG['model'],revision=core.CFG['revision'],allow_patterns=['*.json','*.safetensors','*.txt','*.model'])
tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True);tokenizer.save_pretrained(ROOT/'tokenizer')
lengths=[len(x) for x in tokenizer(train.text.tolist(),truncation=False)['input_ids']]
core.save_json(ROOT/'token_audit.json',dict(max_length=core.CFG['max_length'],truncated_rows=int(sum(x>core.CFG['max_length'] for x in lengths)),max_observed=max(lengths)))
nltk.download('averaged_perceptron_tagger_eng',download_dir=str(ROOT/'nltk_data'),quiet=True,raise_on_error=True)
numeric,seq,names=core.ling.linguistic_features(train.text.tolist(),ROOT/'nltk_data')
np.savez_compressed(ROOT/'features.npz',numeric=numeric,seq=seq)
core.save_json(ROOT/'feature_names.json',names)

# Freeze runtime Python packages used by offline inference, not model weights.
wheels=ROOT/'wheels';wheels.mkdir(exist_ok=True)
packages=['transformers==4.57.6','tokenizers==0.22.2','huggingface-hub==0.36.2','nltk==3.9.2','scikit-learn==1.6.1','joblib==1.5.3']
subprocess.run([sys.executable,'-m','pip','download','--no-deps','--only-binary=:all:','-d',str(wheels),*packages],check=True)

processes=[];available=torch.cuda.device_count();assert available>=1
for i,arm in enumerate(core.MEMBERS[:2]):
    if i>=available:
        for _,p,handle in processes:
            if p.poll() is None:
                if p.wait()!=0:raise RuntimeError('Neural worker failed')
    log=(ROOT/f'{arm}.log').open('w')
    env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(i%available),OMP_NUM_THREADS='2',MKL_NUM_THREADS='2')
    p=subprocess.Popen([sys.executable,'-u',str(ROOT/'full_core.py'),'--root',str(ROOT),'--base',base,'--arm',arm],env=env,stdout=log,stderr=subprocess.STDOUT)
    processes.append((arm,p,log))
    print('Started fully trainable member',arm,'GPU',i%available,flush=True)

tfidf={}
for stage,fit_key,valid_key in [('selection','inner_fit','inner_dev'),('confirmation','outer_fit','outer_valid')]:
    model=core.make_tfidf();model.fit(train.text.iloc[splits[fit_key]],y[splits[fit_key]])
    assert model.classes_.tolist()==list(range(18))
    tfidf[stage]=model.decision_function(train.text.iloc[splits[valid_key]])
    np.save(ROOT/f'tfidf_{stage}_logits.npy',tfidf[stage])
model=core.make_tfidf();model.fit(train.text,y);joblib.dump(model,ROOT/'tfidf.joblib',compress=3)
while any(p.poll() is None for _,p,_ in processes):
    for arm,p,_ in processes:
        if p.poll() not in [None,0]:
            print((ROOT/f'{arm}.log').read_text()[-12000:],flush=True)
            raise RuntimeError(f'{arm} failed: {p.returncode}')
    time.sleep(20)
for arm,p,handle in processes:
    handle.close()
    if p.returncode:raise RuntimeError(f'{arm} failed')

selection=[np.load(ROOT/'members'/arm/'selection_logits.npy') for arm in core.MEMBERS[:2]]+[tfidf['selection']]
weights,grid=core.choose_weights(selection,y[splits['inner_dev']])
confirmation=[np.load(ROOT/'members'/arm/'confirmation_logits.npy') for arm in core.MEMBERS[:2]]+[tfidf['confirmation']]
valid=splits['outer_valid'];mixed=core.weighted_scores(confirmation,weights)
scores={arm:float(core.balanced_accuracy_score(y[valid],s.argmax(-1))) for arm,s in zip(core.MEMBERS,confirmation)}
scores['weighted_ensemble']=float(core.balanced_accuracy_score(y[valid],mixed.argmax(-1)))
interval=core.paired_interval(y[valid],confirmation[0].argmax(-1),mixed.argmax(-1),train.prompt_id.iloc[valid].to_numpy())
audit={arm:{stage:json.loads((ROOT/'members'/arm/f'{stage}_gradient_audit.json').read_text()) for stage in ['selection','confirmation','final']} for arm in core.MEMBERS[:2]}
meta=dict(status='complete',labels=labels,members=core.MEMBERS,weights=weights,config=core.CFG,
          core_sha256=core.sha(ROOT/'full_core.py'),linguistic_library_sha256=core.sha(ROOT/'linguistic_library.py'),
          train_sha256=core.sha(DATA/'train.csv'),gradient_audits=audit,
          scope='One outer prompt-group holdout, one seed per neural architecture. Epochs and ensemble weights chosen on disjoint inner prompts. All trainable backbones start from public pretraining for each fit. Originals only; no augmentation.',
          limitation='Changed backbone from frozen Qwen to fully trainable ModernBERT; not a controlled isolation of unfreezing. No full historical-ensemble comparison.',
          versions={k:importlib.metadata.version(k) for k in ['torch','transformers','tokenizers','scikit-learn','nltk','joblib']},
          selected_epochs={arm:json.loads((ROOT/'members'/arm/'selection.json').read_text())['epoch'] for arm in core.MEMBERS[:2]})
core.save_json(ROOT/'ensemble.json',meta)
comparison=dict(scores=scores,weights=weights,weight_grid=grid,
                delta_vs_plain=scores['weighted_ensemble']-scores['plain'],paired_prompt_95_interval=interval,
                outer_valid_ids=train.id.iloc[valid].tolist(),outer_fit_ids=train.id.iloc[splits['outer_fit']].tolist(),
                inner_fit_ids=train.id.iloc[splits['inner_fit']].tolist(),inner_dev_ids=train.id.iloc[splits['inner_dev']].tolist(),
                scope=meta['scope'],limitation=meta['limitation'])
core.save_json(ROOT/'comparison.json',comparison)
np.savez_compressed(ROOT/'heldout_scores.npz',ids=train.id.iloc[valid].to_numpy(dtype=str),groups=train.prompt_id.iloc[valid].to_numpy(dtype=str),
                    labels=np.array(labels),targets=y[valid],mixed=mixed,**dict(zip(core.MEMBERS,confirmation)))
np.savez_compressed(ROOT/'selection_scores.npz',ids=train.id.iloc[splits['inner_dev']].to_numpy(dtype=str),targets=y[splits['inner_dev']],**dict(zip(core.MEMBERS,selection)))
# Training input copies are removed from the output bundle after provenance is saved.
(ROOT/'train.csv').unlink();(ROOT/'features.npz').unlink()
manifest={str(p.relative_to(ROOT)):core.sha(p) for p in ROOT.rglob('*') if p.is_file()}
core.save_json(ROOT/'manifest.json',manifest)
print(json.dumps(comparison,indent=2),flush=True)
