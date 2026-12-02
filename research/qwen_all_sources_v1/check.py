"""Independent CPU checks of source fidelity, split isolation and saved results."""
from pathlib import Path
import argparse,hashlib,json,os
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
OUT=ROOT/'outputs/qwen_all_sources_v1';REPORT=ROOT/'reports/experimentos/qwen_all_sources_v1';SOURCE=Path(__file__).parent

def sha(p):
 with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(name,x):(OUT/name).write_text(json.dumps(x,indent=2)+'\n')
def verify_files():
 f=json.loads((OUT/'frozen.json').read_text())
 for name,h in f['files_sha256'].items():assert sha(OUT/name)==h,name
 manifest=json.loads((SOURCE/'manifest.json').read_text())
 for name,h in manifest['files_sha256'].items():assert sha(ROOT/name)==h,name
 return f

def prepare_check():
 import prepare
 f=verify_files();original=pd.read_csv(OUT/'original.csv',dtype=str,keep_default_na=False)
 extra=pd.read_parquet(OUT/'additional_sources.parquet')
 inv=pd.read_csv(prepare.INVENTORY,keep_default_na=False).set_index('archivo',drop=False)
 verified=0
 for name,rows in extra.groupby('source_file'):
  record=next(inv.loc[[name]].itertuples(index=False));raw=prepare.read(record,f['labels']).astype('string').fillna('')
  raw=raw.set_index('source_row');assert raw.index.is_unique
  expected=raw.loc[rows.source_row]
  assert expected.text.tolist()==rows.text.tolist(),name
  assert expected.model.tolist()==rows.model.tolist(),name
  verified+=len(rows)
 assert verified==len(extra)==f['additional_rows']
 assert not extra.source_file.str.contains('balanced_20k_sentences').any()
 allids=original.id.tolist()+extra.id.tolist();assert len(set(allids))==len(allids)
 lookup={s:i for i,s in enumerate(allids)}
 reserved=set(f['partitions']['dev']+f['partitions']['holdout'])
 groups=set(original.loc[original.id.isin(reserved),'prompt_id'])
 for col in ['source_id','source_id_a','source_id_b','article_id','source_record_id']:
  if col in extra:assert not extra[col].isin(reserved).any(),col
 for col in ['source_prompt_group','source_prompt_group_a','source_prompt_group_b','source_prompt_id']:
  if col in extra:assert not extra[col].isin(groups).any(),col
 protected=set(prepare.normal(original.loc[original.id.isin(reserved),'text']))
 assert not prepare.normal(extra.text).isin(protected).any()
 fit=np.r_[[lookup[v] for v in f['partitions']['fit']],np.arange(len(original),len(allids))]
 held=np.array([lookup[v] for v in reserved]);schedule=np.load(OUT/'schedule.npy')
 assert schedule.shape==(f['steps'],16) and not np.isin(schedule,held).any()
 for epoch in range(3):
  part=schedule[epoch*f['steps_per_epoch']:(epoch+1)*f['steps_per_epoch']].ravel()
  assert np.array_equal(np.sort(np.unique(part)),np.sort(fit))
  expected=np.random.default_rng(44+epoch).permutation(fit)
  assert np.array_equal(part[:len(fit)],expected)
 counts=np.bincount(schedule.ravel(),minlength=len(allids));assert counts[fit].min()>=3
 offsets=np.load(OUT/'token_offsets.npy');tokens=np.memmap(OUT/'tokens.bin',mode='r',dtype=np.int32)
 assert len(offsets)==len(allids)+1 and offsets[-1]==len(tokens) and np.diff(offsets).min()>=1 and np.diff(offsets).max()<=384
 # Verify cached inputs independently against the tokenizer, including every empty row.
 from transformers import AutoTokenizer
 tokenizer=AutoTokenizer.from_pretrained(prepare.BASE,local_files_only=True)
 frame=pd.concat([original,extra[['id','text','model']]],ignore_index=True)
 sample=np.unique(np.r_[np.random.default_rng(44).choice(len(frame),200,replace=False),np.flatnonzero(frame.text.fillna('').eq(''))])
 for i in sample:
  expected=tokenizer(str(frame.text.iloc[i]),add_special_tokens=False,truncation=True,max_length=384)['input_ids'] or [tokenizer.eos_token_id]
  assert tokens[offsets[i]:offsets[i+1]].tolist()==expected
 report=dict(passed=True,source_text_and_label_rows_verified=verified,source_files_verified=extra.source_file.nunique(),three_full_epoch_schedule=True,
  zero_reserved_exposure=True,exact_source_text_preserved=True,token_cache_rows_checked=len(sample),
  empty_rows_preserved=int(extra.text.eq('').sum()),source_hashes_verified=True)
 save('cpu_checks.json',report);print(json.dumps(report),flush=True)

def final_check():
 import torch
 from sklearn.metrics import balanced_accuracy_score,f1_score,log_loss
 f=verify_files();result=json.loads((OUT/'results.json').read_text());sel=json.loads((OUT/'selections.json').read_text())
 assert sha(OUT/'selections.json')==result['selection_sha256']
 assert sha(OUT/'encoder/selected.pt')==sel['selected_sha256'] and sha(OUT/'encoder/resume.pt')==sel['resume_sha256']
 original=pd.read_csv(OUT/'original.csv',dtype=str);extra=pd.read_parquet(OUT/'additional_sources.parquet',columns=['id','model'])
 frame=pd.concat([original,extra],ignore_index=True);lookup={s:i for i,s in enumerate(frame.id)}
 y=frame.model.map(dict(zip(f['labels'],range(18)))).to_numpy()
 reserved=np.array([lookup[v] for v in f['partitions']['dev']+f['partitions']['holdout']])
 schedule=np.load(OUT/'schedule.npy');expected=np.bincount(schedule.ravel(),minlength=len(frame))
 resume=torch.load(OUT/'encoder/resume.pt',map_location='cpu',weights_only=False)
 assert resume['step']==f['steps'] and np.array_equal(resume['observed'],expected) and not expected[reserved].any()
 assert all(k in resume for k in ['optimizer','python_rng','numpy_rng','torch_rng','cuda_rng'])
 for key in ['adapter','head']:assert all(torch.isfinite(v).all() for v in resume[key].values())
 with np.load(OUT/'encoder/training_exposure.npz') as a:assert a['ids'].tolist()==frame.id.tolist() and np.array_equal(a['counts'],expected)
 correct={}
 for name in ['control','candidate']:
  folder=OUT/'control' if name=='control' else OUT
  for split,filename,key in [('holdout','holdout_predictions.npz','control' if name=='control' else 'holdout'),('dev','encoder/development.npz','control_development' if name=='control' else 'development')]:
   with np.load(folder/filename) as a:
    assert a['ids'].tolist()==f['partitions'][split]
    target=y[[lookup[v] for v in a['ids']]];p=a['probabilities'].astype(np.float64);p/=p.sum(1,keepdims=True)
    assert np.isfinite(p).all() and np.array_equal(a['targets'],target)
    assert abs(balanced_accuracy_score(target,p.argmax(1))-result[key]['balanced_accuracy'])<1e-10
    assert abs(f1_score(target,p.argmax(1),average='macro')-result[key]['macro_f1'])<1e-10
    assert abs(log_loss(target,p,labels=np.arange(18))-result[key]['cross_entropy'])<1e-10
    if split=='holdout':correct[name]=p.argmax(1)==target
 prompts=original.set_index('id').loc[f['partitions']['holdout'],'prompt_id'].to_numpy()
 delta=correct['candidate'].astype(float)-correct['control']
 grouped=np.array([delta[prompts==g].mean() for g in sorted(set(prompts))])
 rng=np.random.default_rng(20261114);boot=grouped[rng.integers(len(grouped),size=(3000,len(grouped)))].mean(1)*100
 assert np.allclose(np.quantile(boot,[.025,.975]),result['comparison']['paired_prompt_ci95_pp'])
 report=dict(passed=True,three_complete_epochs=True,zero_reserved_training_exposure=True,checkpoint_optimizer_rng_verified=True,metrics_and_bootstrap_recomputed=True,
  results_sha256=sha(OUT/'results.json'),selection_sha256=sha(OUT/'selections.json'))
 save('independent_audit.json',report);(REPORT/'independent_audit.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report),flush=True)

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['prepare','final']);args=parser.parse_args()
 if args.stage=='prepare':prepare_check()
 else:final_check()
