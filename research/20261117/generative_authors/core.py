"""Eighteen independent causal-LM LoRA author models; classify by observed-text likelihood."""
import os
os.environ.setdefault('USE_TF','0');os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ['OMP_NUM_THREADS']='2';os.environ['OPENBLAS_NUM_THREADS']='2'
os.environ.setdefault('PYTORCH_ALLOC_CONF','expandable_segments:True')
import gc,hashlib,json,math,random,time,fcntl
from contextlib import contextmanager
from datetime import datetime,timezone
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
import bitsandbytes as bnb
from transformers import AutoModelForCausalLM,AutoTokenizer
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from sklearn.metrics import accuracy_score,balanced_accuracy_score,f1_score,precision_recall_fscore_support,confusion_matrix
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
OUT=ROOT/'outputs/generative_authors_v1'
SOURCE=ROOT/'research/20261117/generative_authors'
SPEC=dict(seed=44,epochs=3,effective_batch=4,microbatch=1,max_tokens=384,rank=8,alpha=16,dropout=.05,lr=2e-5,weight_decay=.01,warmup_steps=5,targets=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],checkpoint_steps=10,logit_chunk=32,authors=18)
torch.set_num_threads(2)
def sha(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False)+'\n');tmp.replace(p)
def save_pt(p,x):
 tmp=p.with_suffix('.tmp');torch.save(x,tmp);tmp.replace(p)
def save_npz(p,**x):
 tmp=p.with_suffix('.tmp')
 with tmp.open('wb') as f:np.savez_compressed(f,**x)
 tmp.replace(p)
def state(phase,**kw):
 r=dict(phase=phase,utc=datetime.now(timezone.utc).isoformat(),pid=os.getpid(),**kw);save(OUT/'state.json',r);print(json.dumps(r),flush=True)
def seed():
 random.seed(SPEC['seed']);np.random.seed(SPEC['seed']);torch.manual_seed(SPEC['seed']);torch.cuda.manual_seed_all(SPEC['seed'])
def context():
 p=json.loads((OUT/'protocol.json').read_text())
 assert p['spec']==SPEC
 for name,h in p['input_hashes'].items():assert sha(ROOT/name)==h,name
 for name,h in json.loads((SOURCE/'build_manifest.json').read_text())['files_sha256'].items():assert sha(ROOT/name)==h,name
 frame=pd.read_csv(OUT/'original.csv',dtype=str,keep_default_na=False);labels=p['labels'];lookup={v:i for i,v in enumerate(frame.id)}
 splits={k:np.array([lookup[v] for v in values],dtype=np.int64) for k,values in p['partitions'].items()}
 y=frame.model.map(dict(zip(labels,range(18)))).to_numpy(dtype=np.int64)
 assert len(labels)==18 and [len(splits[k]) for k in ['fit','dev','holdout']]==[1727,432,540]
 assert all(set(frame.prompt_id.iloc[splits[a]]).isdisjoint(frame.prompt_id.iloc[splits[b]]) for a,b in [('fit','dev'),('fit','holdout'),('dev','holdout')])
 return dict(frame=frame,labels=labels,splits=splits,y=y,protocol=p,protocol_sha256=sha(OUT/'protocol.json'))
@contextmanager
def gpu_lock():
 with (OUT/'execution.lock').open('a') as own:
  fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
  with (ROOT/'outputs/ideas_convergence_v1/training.lock').open('a') as shared:
   while True:
    solar=Path('/home/sheng/proyectos/filament-segmentation-2026/runs');ready=not (solar/'GPU_LOCK').exists()
    for name,wanted in [('mitb2-20261114','comparison_complete'),('augmentation43','complete'),('gpu_priority46','complete')]:
     p=solar/name/'status.json'
     if p.exists():ready=ready and json.loads(p.read_text()).get('phase')==wanted
    if ready:
     try:fcntl.flock(shared,fcntl.LOCK_EX|fcntl.LOCK_NB);break
     except BlockingIOError:pass
    state('waiting_gpu');time.sleep(30)
   assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=6*1024**3
   yield
class FrozenCPUEmbedding(nn.Embedding):
 def forward(self,ids):return nn.functional.embedding(ids.cpu(),self.weight,self.padding_idx).to(ids.device)
def new_model(ctx,training=True):
 seed();entry=ctx['protocol']['base'];path=ROOT/entry['local_path']
 base,info=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},attn_implementation='sdpa',output_loading_info=True)
 assert not any(info.get(k) for k in ['missing_keys','unexpected_keys','mismatched_keys','error_msgs']),info
 assert base.config.num_hidden_layers==36 and base.config.hidden_size==4096
 emb=base.model.embed_tokens;base.model.embed_tokens=FrozenCPUEmbedding(emb.num_embeddings,emb.embedding_dim,padding_idx=emb.padding_idx,_weight=emb.weight.detach().cpu(),_freeze=True)
 del emb;torch.cuda.empty_cache();base.requires_grad_(False);base.config.use_cache=False
 if training:
  base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False});base.enable_input_require_grads()
 model=get_peft_model(base,LoraConfig(r=SPEC['rank'],lora_alpha=SPEC['alpha'],lora_dropout=SPEC['dropout'],target_modules=SPEC['targets'],bias='none',task_type='CAUSAL_LM'))
 for name,p in model.named_parameters():
  if p.requires_grad:assert 'lora_' in name,name;p.data=p.data.float()
 assert not model.get_base_model().lm_head.weight.requires_grad
 tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
 if not training:model.requires_grad_(False).eval()
 return model,tokenizer
def encode(ctx,tokenizer):
 tokens=tokenizer(ctx['frame'].text.tolist(),add_special_tokens=False,truncation=True,max_length=SPEC['max_tokens'])['input_ids']
 assert min(map(len,tokens))>=2
 return tokens
def token_nll(model,ids,chunk=None):
 """Predict token t+1 from tokens <=t; exact full vocabulary softmax, chunked for memory."""
 body=model.get_base_model();chunk=chunk or SPEC['logit_chunk']
 with torch.autocast('cuda',dtype=torch.bfloat16):
  h=body.model(input_ids=ids,use_cache=False).last_hidden_state[0,:-1]
  targets=ids[0,1:];loss=h.new_zeros((),dtype=torch.float32)
  def part(hidden,target):return nn.functional.cross_entropy(body.lm_head(hidden).float(),target,reduction='sum')
  for start in range(0,len(targets),chunk):
   x=h[start:start+chunk];y=targets[start:start+chunk]
   loss=loss+(checkpoint(part,x,y,use_reentrant=False) if torch.is_grad_enabled() else part(x,y))
 return loss/len(targets)
def get_adapter(model):return {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}
def optimizer(model):return bnb.optim.PagedAdamW8bit([p for p in model.parameters() if p.requires_grad],lr=SPEC['lr'],weight_decay=SPEC['weight_decay'])
def author_schedule(ctx,label):
 rows=ctx['splits']['fit'][ctx['y'][ctx['splits']['fit']]==label];schedule=[]
 for epoch in range(SPEC['epochs']):
  ordered=np.random.default_rng(SPEC['seed']+epoch).permutation(rows)
  for start in range(0,len(ordered),SPEC['effective_batch']):schedule.append((epoch,ordered[start:start+SPEC['effective_batch']]))
 return schedule
@torch.inference_mode()
def mean_nll(model,tokens,indices):
 model.eval();values=[]
 for i in indices:
  ids=torch.tensor([tokens[int(i)]],device='cuda');values.append(float(token_nll(model,ids)))
 values=np.asarray(values);assert np.isfinite(values).all();return values

def preflight(ctx):
 model,tokenizer=new_model(ctx);tokens=encode(ctx,tokenizer);fit=ctx['splits']['fit'];longest=max(fit,key=lambda i:len(tokens[i]));opt=optimizer(model)
 model.eval();ids=torch.tensor([tokens[longest]],device='cuda')
 with torch.no_grad():a=float(token_nll(model,ids,32));b=float(token_nll(model,ids,384))
 assert abs(a-b)<1e-4,(a,b)
 model.train();before=get_adapter(model);loss=token_nll(model,ids);assert torch.isfinite(loss);loss.backward()
 trainable=[p for p in model.parameters() if p.requires_grad];assert any(p.grad is not None and p.grad.abs().sum()>0 for p in trainable)
 nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
 after=get_adapter(model);assert any(not torch.equal(before[k],after[k]) for k in before)
 report=dict(passed=True,protocol_sha256=ctx['protocol_sha256'],chunked_loss_matches_full=True,next_token_loss=a,backward_and_optimizer_step=True,sample_id=ctx['frame'].id.iloc[longest],tokens=len(tokens[longest]),peak_gib=torch.cuda.max_memory_allocated()/1024**3,optimizer_update_discarded=True)
 save(OUT/'preflight.json',report);del model,opt,tokenizer,tokens,before,after;gc.collect();torch.cuda.empty_cache();return report

def train_author(ctx,label):
 author=ctx['labels'][label];folder=OUT/'authors'/author;folder.mkdir(parents=True,exist_ok=True)
 if (folder/'complete.json').exists():
  complete=json.loads((folder/'complete.json').read_text());assert complete['protocol_sha256']==ctx['protocol_sha256'] and sha(folder/'selected.pt')==complete['selected_sha256'];return complete
 model,tokenizer=new_model(ctx);tokens=encode(ctx,tokenizer);opt=optimizer(model);schedule=author_schedule(ctx,label)
 dev=ctx['splits']['dev'][ctx['y'][ctx['splits']['dev']]==label]
 assert len(dev)==24 and all(ctx['y'][ix].tolist()==[label]*len(ix) for _,ix in schedule)
 first=0;history=[];best=math.inf;best_epoch=None;observed=np.zeros(len(ctx['frame']),dtype=np.int64)
 if (folder/'resume.pt').exists():
  r=torch.load(folder/'resume.pt',map_location='cpu',weights_only=False);assert r['protocol_sha256']==ctx['protocol_sha256']
  set_peft_model_state_dict(model,r['adapter']);opt.load_state_dict(r['optimizer']);first=r['step'];history=r['history'];best=r['best'];best_epoch=r['best_epoch'];observed=r['observed']
  random.setstate(r['python_rng']);np.random.set_state(r['numpy_rng']);torch.set_rng_state(r['torch_rng']);torch.cuda.set_rng_state_all(r['cuda_rng']);del r
 def checkpoint_save(step):
  save_pt(folder/'resume.pt',dict(protocol_sha256=ctx['protocol_sha256'],adapter=get_adapter(model),optimizer=opt.state_dict(),step=step,history=history,best=best,best_epoch=best_epoch,observed=observed,python_rng=random.getstate(),numpy_rng=np.random.get_state(),torch_rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all()))
 for step in range(first,len(schedule)):
  epoch,indices=schedule[step];model.train();opt.zero_grad(set_to_none=True)
  opt.param_groups[0]['lr']=SPEC['lr']*min((step+1)/SPEC['warmup_steps'],1.)
  loss_value=0.
  for i in indices:
   loss=token_nll(model,torch.tensor([tokens[int(i)]],device='cuda'));assert torch.isfinite(loss)
   (loss/len(indices)).backward();loss_value+=float(loss)/len(indices);observed[i]+=1
  nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad],1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
  if step==first or (step+1)%5==0:state('training_author',author=author,author_number=label+1,authors=18,step=step+1,total_steps=len(schedule),epoch=epoch+1,loss=loss_value)
  end_epoch=step+1==len(schedule) or schedule[step+1][0]!=epoch
  if end_epoch:
   dev_nll=float(mean_nll(model,tokens,dev).mean());history.append(dict(epoch=epoch+1,step=step+1,development_nll=dev_nll))
   if dev_nll<best:
    best=dev_nll;best_epoch=epoch+1;save_pt(folder/'selected.pt',dict(adapter=get_adapter(model),protocol_sha256=ctx['protocol_sha256'],author=author,epoch=best_epoch,development_nll=best))
   save(folder/'history.json',history);state('author_development',author=author,epoch=epoch+1,development_nll=dev_nll,best_development_nll=best)
  if end_epoch or (step+1)%SPEC['checkpoint_steps']==0:checkpoint_save(step+1)
 expected=np.zeros(len(observed),dtype=np.int64)
 for _,ix in schedule:np.add.at(expected,ix,1)
 assert np.array_equal(expected,observed) and not observed[np.r_[ctx['splits']['dev'],ctx['splits']['holdout']]].any()
 assert not observed[ctx['y']!=label].any()
 save_npz(folder/'exposure.npz',ids=ctx['frame'].id.to_numpy(dtype=str),counts=observed)
 complete=dict(protocol_sha256=ctx['protocol_sha256'],author=author,steps=len(schedule),epochs=SPEC['epochs'],selected_epoch=best_epoch,best_development_nll=best,selected_sha256=sha(folder/'selected.pt'),resume_sha256=sha(folder/'resume.pt'),fit_rows=int((observed>0).sum()),exposures=int(observed.sum()),zero_reserved_exposure=True)
 save(folder/'complete.json',complete);del model,opt,tokenizer,tokens;gc.collect();torch.cuda.empty_cache();return complete

def score_split(ctx,split):
 assert split in ['dev','holdout']
 selections=json.loads((OUT/'selections.json').read_text());sealed=sha(OUT/'selections.json')
 rows=ctx['splits'][split];all_scores=[]
 for label,author in enumerate(ctx['labels']):
  dest=OUT/'scores'/split/author;dest.mkdir(parents=True,exist_ok=True)
  folder=OUT/'authors'/author;assert sha(folder/'selected.pt')==selections[author]['selected_sha256']
  complete_file=dest/'complete.npz'
  if complete_file.exists():
   with np.load(complete_file) as a:
    assert a['ids'].tolist()==ctx['frame'].id.iloc[rows].tolist() and str(a['selection_sha256'])==sealed
    scores=a['mean_log_probability'];assert np.isfinite(scores).all()
   all_scores.append(scores);continue
  model,tokenizer=new_model(ctx,training=False);selected=torch.load(folder/'selected.pt',map_location='cpu',weights_only=False)
  assert selected['author']==author and selected['protocol_sha256']==ctx['protocol_sha256']
  set_peft_model_state_dict(model,selected['adapter']);model.eval();tokens=encode(ctx,tokenizer);scores=[]
  for n,i in enumerate(rows):
   saved=dest/f'row_{n:04d}.json'
   if saved.exists():
    r=json.loads(saved.read_text());assert r['id']==ctx['frame'].id.iloc[i] and r['selection_sha256']==sealed
    value=r['mean_log_probability']
   else:
    value=-float(mean_nll(model,tokens,[i])[0]);save(saved,dict(id=ctx['frame'].id.iloc[i],author=author,mean_log_probability=value,predicted_tokens=len(tokens[i])-1,selection_sha256=sealed))
   assert math.isfinite(value);scores.append(value)
   if n%25==0:state('scoring',split=split,author=author,author_number=label+1,authors=18,rows=n+1,total_rows=len(rows))
  scores=np.asarray(scores);save_npz(complete_file,ids=ctx['frame'].id.iloc[rows].to_numpy(dtype=str),mean_log_probability=scores,selection_sha256=np.asarray(sealed));all_scores.append(scores)
  del model,tokenizer,tokens,selected;gc.collect();torch.cuda.empty_cache()
 matrix=np.stack(all_scores,axis=1);assert matrix.shape==(len(rows),18) and np.isfinite(matrix).all()
 assert sha(OUT/'selections.json')==sealed
 save_npz(OUT/f'{split}_scores.npz',scores=matrix,ids=ctx['frame'].id.iloc[rows].to_numpy(dtype=str),targets=ctx['y'][rows],labels=np.asarray(ctx['labels']),selection_sha256=np.asarray(sealed))
 return matrix

def classification_metrics(y,scores,labels):
 prediction=scores.argmax(1);precision,recall,f1,support=precision_recall_fscore_support(y,prediction,labels=np.arange(18),zero_division=0)
 return dict(accuracy=float(accuracy_score(y,prediction)),balanced_accuracy=float(balanced_accuracy_score(y,prediction)),macro_f1=float(f1_score(y,prediction,average='macro',zero_division=0)),macro_precision=float(precision.mean()),correct=int((prediction==y).sum()),rows=len(y),per_class={name:dict(precision=float(precision[i]),recall=float(recall[i]),f1=float(f1[i]),support=int(support[i])) for i,name in enumerate(labels)},confusion_matrix=confusion_matrix(y,prediction,labels=np.arange(18)).tolist())

def finish(ctx):
 results={}
 for split in ['dev','holdout']:
  with np.load(OUT/f'{split}_scores.npz') as a:
   assert a['ids'].tolist()==ctx['frame'].id.iloc[ctx['splits'][split]].tolist()
   results[split]=classification_metrics(a['targets'],a['scores'],ctx['labels'])
 held=ctx['splits']['holdout'];groups=ctx['frame'].prompt_id.iloc[held].to_numpy()
 with np.load(OUT/'holdout_scores.npz') as a:correct=a['scores'].argmax(1)==a['targets']
 unique=sorted(set(groups));by_prompt=np.array([correct[groups==g].mean() for g in unique]);rng=np.random.default_rng(20261117)
 boot=by_prompt[rng.integers(len(unique),size=(3000,len(unique)))].mean(1)
 results['holdout']['accuracy_prompt_bootstrap_ci95']=np.quantile(boot,[.025,.975]).tolist()
 results.update(status='complete',selection_sha256=sha(OUT/'selections.json'),protocol_sha256=ctx['protocol_sha256'],scope='18 causal-LM author adapters, original-fit only, per-author development NLL selection, historical holdout; three-epoch pilot',decision='argmax mean next-token log probability with equal author priors; no generated continuations or fitted class biases')
 save(OUT/'results.json',results);return results

def independent_audit():
 protocol=json.loads((OUT/'protocol.json').read_text());frame=pd.read_csv(OUT/'original.csv',dtype=str);labels=protocol['labels'];lookup={v:i for i,v in enumerate(frame.id)}
 y=frame.model.map(dict(zip(labels,range(18)))).to_numpy();splits={k:np.array([lookup[v] for v in ids]) for k,ids in protocol['partitions'].items()}
 selections=json.loads((OUT/'selections.json').read_text());assert set(selections)==set(labels)
 for label,author in enumerate(labels):
  folder=OUT/'authors'/author;selected=selections[author]
  assert sha(folder/'selected.pt')==selected['selected_sha256'] and sha(folder/'resume.pt')==selected['resume_sha256']
  with np.load(folder/'exposure.npz') as a:
   assert a['ids'].tolist()==frame.id.tolist();expected=np.zeros(len(frame),dtype=np.int64);expected[splits['fit'][y[splits['fit']]==label]]=SPEC['epochs']
   assert np.array_equal(a['counts'],expected)
 results=json.loads((OUT/'results.json').read_text());assert results['selection_sha256']==sha(OUT/'selections.json')
 for split in ['dev','holdout']:
  with np.load(OUT/f'{split}_scores.npz') as a:
   assert a['ids'].tolist()==protocol['partitions'][split] and a['labels'].tolist()==labels and np.array_equal(a['targets'],y[splits[split]])
   assert str(a['selection_sha256'])==results['selection_sha256']
   scored=classification_metrics(a['targets'],a['scores'],labels)
   for key in ['accuracy','balanced_accuracy','macro_f1','macro_precision','correct']:assert scored[key]==results[split][key]
 for name,h in protocol['input_hashes'].items():assert sha(ROOT/name)==h
 for name,h in json.loads((SOURCE/'build_manifest.json').read_text())['files_sha256'].items():assert sha(ROOT/name)==h
 audit=dict(passed=True,utc=datetime.now(timezone.utc).isoformat(),all18_authors=True,zero_reserved_training_exposure=True,own_author_training_only=True,selection_and_prediction_hashes_verified=True,metrics_recomputed=True,results_sha256=sha(OUT/'results.json'))
 save(OUT/'independent_audit.json',audit);save(ROOT/'reports/generative_authors_results_20261117.json',dict(results=results,audit=audit));return audit

def run(preflight_only=False):
 ctx=context()
 with gpu_lock():
  if (OUT/'USER_PAUSED.json').exists():raise RuntimeError('User paused this campaign')
  if (OUT/'independent_audit.json').exists():return independent_audit()
  for name,h in ctx['protocol']['base']['files_sha256'].items():assert sha(ROOT/ctx['protocol']['base']['local_path']/name)==h,name
  if not (OUT/'preflight.json').exists():state('preflight');preflight(ctx)
  else:
   r=json.loads((OUT/'preflight.json').read_text());assert r['passed'] and r['protocol_sha256']==ctx['protocol_sha256']
  if preflight_only:return
  selections={}
  for label,author in enumerate(ctx['labels']):
   if (OUT/'USER_PAUSED.json').exists():raise RuntimeError('User paused this campaign')
   selections[author]=train_author(ctx,label)
  if (OUT/'selections.json').exists():assert json.loads((OUT/'selections.json').read_text())==selections
  else:save(OUT/'selections.json',selections)
  score_split(ctx,'dev');save(OUT/'development_metrics.json',classification_metrics(ctx['y'][ctx['splits']['dev']],np.load(OUT/'dev_scores.npz')['scores'],ctx['labels']))
  score_split(ctx,'holdout');result=finish(ctx)
 independent_audit();state('complete',holdout_accuracy=result['holdout']['accuracy']);return result
