"""Fresh classifier, three full epochs over the frozen uncleaned pool.
Reuses the proven Qwen factories/training math; no historical run is modified.
"""
from pathlib import Path
import argparse,importlib.util,json,os,sys,time,traceback,hashlib
ROOT=Path(__file__).resolve().parents[2];os.chdir(ROOT)
SOURCE=Path(__file__).parent;OUT=ROOT/'outputs/qwen_all_sources_v1';REPORT=ROOT/'reports/experimentos/qwen_all_sources_v1'
import base as B
import numpy as np
import pandas as pd
import torch

def verify():
 manifest=json.loads((SOURCE/'manifest.json').read_text())
 for name,h in manifest['files_sha256'].items():assert B.digest(ROOT/name)==h,name
 frozen=json.loads((OUT/'frozen.json').read_text())
 for name,h in frozen['files_sha256'].items():assert B.digest(OUT/name)==h,name
 for r in frozen['base_provenance']['files']:assert B.digest(B.BASE_PATH/r['local_shard'])==r['sha256']
 assert B.digest(ROOT/frozen['control_dir']/'encoder/selected.pt')==frozen['control_checkpoint_sha256']
 return frozen

class TokenRows:
 def __init__(self):
  self.offsets=np.load(OUT/'token_offsets.npy',mmap_mode='r')
  self.tokens=np.memmap(OUT/'tokens.bin',mode='r',dtype=np.int32)
 def __len__(self):return len(self.offsets)-1
 def __getitem__(self,i):return self.tokens[self.offsets[i]:self.offsets[i+1]].tolist()

def token_rows(ctx,tokenizer):
 result=TokenRows();assert len(result)==len(ctx['frame']);return result

def qwen_batch(tokens,indices,tokenizer):
 batch=tokenizer.pad({'input_ids':[tokens[int(i)] for i in indices]},return_tensors='pt',padding=True).to('cuda')
 valid=batch['attention_mask'].bool()
 for special in tokenizer.all_special_ids:valid&=batch['input_ids']!=special
 # Empty responses get a single EOS embedding, without inventing text or dropping the row.
 empty=~valid.any(1)
 valid[empty,0]=True
 assert valid.sum(1).min()>=1
 return batch,valid

def sampler(ctx,step):return ctx['schedule'][step]

def status(phase,**kw):
 elapsed=kw.get('session_seconds');step=kw.get('step')
 if elapsed and step:
  completed=step-RESUME_START
  if completed>0:
   kw['seconds_per_step']=elapsed/completed
   kw['estimated_remaining_hours']=(FROZEN['steps']-step)*elapsed/completed/3600
  kw['epoch']=step/FROZEN['steps_per_epoch']
 record=dict(phase=phase,pid=os.getpid(),utc=pd.Timestamp.now(tz='UTC').isoformat(),**kw)
 B.save_json(OUT/'state.json',record)
 with (OUT/'progress.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
 print(json.dumps(record),flush=True)

FROZEN={};RESUME_START=0

def context():
 global FROZEN,RESUME_START
 FROZEN=verify();f=FROZEN
 B.OUT=OUT;B.FOLLOWUP=OUT;B.CAMPAIGN=OUT;B.EXPERIMENT_SOURCE=SOURCE;B.ENCODER_PATH=OUT/'encoder';B.CURRENT_ARM='many8_mean'
 B.ENCODER_PATH.mkdir(exist_ok=True)
 original=pd.read_csv(OUT/'original.csv',dtype=str,keep_default_na=False)
 extra=pd.read_parquet(OUT/'additional_sources.parquet',columns=['id','text','model'])
 frame=pd.concat([original,extra],ignore_index=True).fillna('')
 labels=f['labels'];y=frame.model.map(dict(zip(labels,range(18)))).to_numpy(dtype=np.int64)
 lookup={v:i for i,v in enumerate(frame.id)}
 splits={k:np.array([lookup[v] for v in ids],dtype=np.int64) for k,ids in f['partitions'].items()}
 original_fit=splits['fit'].copy();splits['fit']=np.r_[original_fit,np.arange(len(original),len(frame))]
 schedule=np.load(OUT/'schedule.npy',mmap_mode='r')
 assert schedule.shape==(f['steps'],16) and len(splits['fit'])==f['training_rows']
 B.LORA_SPEC=dict(B.LORA_SPEC,max_steps=f['steps'],minimum_steps=f['steps']+1,
    patience_evaluations=f['steps']+1,evaluation_steps=1000,checkpoint_steps=25,
    steps_per_epoch=f['steps_per_epoch'],training_ids='Existing FIT plus frozen uncleaned additional sources, three epochs')
 B.tokenize_qwen=token_rows;B.qwen_batch=qwen_batch;B.sampler_indices=sampler;B.status=status
 protocol=dict(frozen_sha256=B.digest(OUT/'frozen.json'),source_manifest_sha256=B.digest(SOURCE/'manifest.json'),lora=B.LORA_SPEC,
    labels=labels,partitions=f['partitions'],selection=f['selection'],reference=f['reference'],
    empty_text_handling='Retain empty row; EOS-only input with a valid pooling position. No invented response text.',
    input_format='Disk-backed int32 token cache; max384tokens; identical tokenizer and normal-text pooling to historical control.')
 B.immutable_json(OUT/'protocol.json',protocol)
 if (B.ENCODER_PATH/'resume.pt').exists():
  ck=torch.load(B.ENCODER_PATH/'resume.pt',map_location='cpu',weights_only=False);RESUME_START=ck['step'];del ck
 return dict(frame=frame,splits=splits,y=y,labels=labels,original_fit=original_fit,
    original_counts=np.bincount(y[original_fit],minlength=18),schedule=schedule,
    protocol_sha256=B.digest(OUT/'protocol.json'))

def selection_audit(ctx):
 complete=json.loads((OUT/'encoder/complete.json').read_text())
 assert complete['optimizer_steps']==FROZEN['steps'] and complete['protocol_sha256']==ctx['protocol_sha256']
 assert B.digest(OUT/'encoder/selected.pt')==complete['checkpoint_sha256']
 resume=torch.load(OUT/'encoder/resume.pt',map_location='cpu',weights_only=False)
 expected=np.bincount(ctx['schedule'].ravel(),minlength=len(ctx['frame']))
 assert resume['step']==FROZEN['steps'] and resume['protocol_sha256']==ctx['protocol_sha256']
 assert all(k in resume for k in ['optimizer','python_rng','numpy_rng','torch_rng','cuda_rng'])
 assert np.array_equal(expected,resume['observed'])
 assert not expected[np.r_[ctx['splits']['dev'],ctx['splits']['holdout']]].any()
 assert (expected[ctx['splits']['fit']]>=3).all()
 with np.load(OUT/'encoder/training_exposure.npz') as a:
  assert a['ids'].tolist()==ctx['frame'].id.tolist() and np.array_equal(a['counts'],expected)
 for weights in [resume['head'],resume['adapter']]:assert all(torch.isfinite(v).all() for v in weights.values())
 del resume
 report=dict(passed=True,selected_sha256=complete['checkpoint_sha256'],resume_sha256=B.digest(OUT/'encoder/resume.pt'),
    three_complete_epochs=True,zero_reserved_exposure=True,optimizer_rng_present=True,complete=complete)
 B.immutable_json(OUT/'selection_audit.json',report)
 B.immutable_json(OUT/'selections.json',report)
 return report

def evaluate(ctx):
 selected=selection_audit(ctx);sealed=B.digest(OUT/'selections.json')
 # No held-out predictions are read until selection has been fixed and audited.
 p=B.evaluate_augmentation(ctx)
 with np.load(OUT/'control/holdout_predictions.npz') as a:
  assert a['ids'].tolist()==ctx['frame'].id.iloc[ctx['splits']['holdout']].tolist()
  assert a['labels'].tolist()==ctx['labels']
  control=a['probabilities']
 y=ctx['y'][ctx['splits']['holdout']]
 comparison=B.paired_comparison(ctx,control,p);comparison.pop('next_seed_eligible',None)
 with np.load(OUT/'encoder/development.npz') as a:
  assert a['ids'].tolist()==FROZEN['partitions']['dev'];dev=B.probability_metrics(a['targets'],a['probabilities'],ctx['labels'])
 with np.load(OUT/'control/encoder/development.npz') as a:control_dev=B.probability_metrics(a['targets'],a['probabilities'],ctx['labels'])
 result=dict(status='complete_pending_independent_audit',development=dev,control_development=control_dev,
    development_delta_pp=100*(dev['balanced_accuracy']-control_dev['balanced_accuracy']),
    holdout=B.probability_metrics(y,p,ctx['labels']),control=B.probability_metrics(y,control,ctx['labels']),comparison=comparison,
    selection_sha256=sealed,selected_step=selected['complete']['selected_step'],steps=FROZEN['steps'],epochs=3,
    limitations=[FROZEN['reference'],'Exploratory historical split and single seed. No proof of isolated data effect or Kaggle improvement.'],automatic_expansion=False)
 assert B.digest(OUT/'selections.json')==sealed
 B.save_json(OUT/'results.json',result);B.save_json(REPORT/'results.json',result)
 status('complete_pending_independent_audit',selected_step=result['selected_step'])

if __name__=='__main__':
 parser=argparse.ArgumentParser();parser.add_argument('stage',choices=['preflight','preflight_empty','train','evaluate']);args=parser.parse_args()
 try:
  ctx=context();status(args.stage)
  if args.stage=='preflight':
   result=B.lora_preflight(ctx);status('preflight_passed',**result)
  elif args.stage=='preflight_empty':
   # Fresh CUDA process: test an empty response paired with ordinary text.
   model,head,tokenizer=B.new_lora(training=True)
   tokens=TokenRows();fit=ctx['splits']['fit']
   empty=next(int(i) for i in fit if ctx['frame'].text.iloc[i]=='')
   ordinary=next(int(i) for i in fit if len(tokens[int(i)])>=8)
   indices=np.array([empty,ordinary]);model.train();head.train()
   loss=B.training_objective(model,head,tokens,indices,tokenizer,torch.tensor(ctx['y'][indices],device='cuda'))
   assert torch.isfinite(loss);loss.backward()
   grads=[p.grad for p in model.parameters() if p.requires_grad and p.grad is not None]
   assert grads and all(torch.isfinite(g).all() for g in grads)
   report=dict(passed=True,protocol_sha256=ctx['protocol_sha256'],empty_response_retained=True,finite_loss_and_gradients=True,loss=float(loss.detach()),sample_ids=ctx['frame'].id.iloc[indices].tolist())
   B.save_json(OUT/'empty_preflight.json',report);status('empty_preflight_passed',**report)
  elif args.stage=='train':
   pre=json.loads((OUT/'lora_preflight.json').read_text());assert pre['passed'] and pre['protocol_sha256']==ctx['protocol_sha256']
   assert json.loads((OUT/'empty_preflight.json').read_text())['passed']
   record=B.train_encoder(ctx);selection_audit(ctx);status('training_complete',**record)
  else:evaluate(ctx)
 except BaseException as error:
  B.save_json(OUT/'error.json',dict(stage=args.stage,error=repr(error),traceback=traceback.format_exc(),pid=os.getpid()));raise
