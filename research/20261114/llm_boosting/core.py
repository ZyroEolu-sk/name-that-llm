"""Boost two full decoder backbones with task-specific QLoRA, then compare independent controls."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
os.environ["OMP_NUM_THREADS"]="2"
os.environ["OPENBLAS_NUM_THREADS"]="2"
os.environ["MKL_NUM_THREADS"]="2"
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("USE_TF", "0")
import copy, fcntl, gc, hashlib, json, math, random, time, traceback
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import balanced_accuracy_score, log_loss
from transformers import AutoModel, AutoTokenizer, AutoConfig
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
import bitsandbytes as bnb
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
HERE=ROOT/'research/20261114/llm_boosting'
OUT=ROOT/'outputs/llm_boosting_v1'
UPSTREAM=ROOT/'outputs/pca_qwen_lora_v1'
ORDER=['qwen3_8b','qwen25_7b']
SPEC=dict(seed=44,models=ORDER,stages=2,shrinkage=0.25,rank=16,alpha=32,lora_dropout=0.05,
          targets=['q_proj','k_proj','v_proj','o_proj','gate_proj','up_proj','down_proj'],
          max_length=384,microbatch=2,accumulation=8,effective_batch=16,
          adapter_lr=5e-5,head_lr=5e-4,weight_decay=0.01,warmup=20,max_steps=480,min_steps=180,
          eval_steps=60,patience=4,min_delta=0.002,checkpoint_steps=15,bootstrap=5000,
          method='CE(previous frozen ensemble logits + shrinkage * fresh full-backbone QLoRA readout, label)',
          control='Same backbone, initialization and fit examples; independent CE and arithmetic mean with base',
          readout='Final-normalized last hidden state masked token mean -> FC128/64/18, dropout0.25',
          selection='development BA then CE, smallest prefix on exact tie',extra_replication_seeds=False,
          training_data='1727 original fit rows only, no external generation',
          evaluation='540 historical local holdout, not Kaggle hidden test')
torch.set_num_threads(2)
torch.use_deterministic_algorithms(True)


def sha(path):
    with open(path,"rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()

def save_json(path, value):
    path=Path(path); path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+".tmp")
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+"\n"); tmp.replace(path)

def save_pt(path, value):
    path=Path(path); tmp=path.with_suffix(".tmp"); torch.save(value,tmp); tmp.replace(path)

class Head(nn.Module):
    def __init__(self, size, zero=False):
        super().__init__()
        self.tail=nn.Sequential(nn.LayerNorm(128),nn.GELU(),nn.Dropout(.25),nn.Linear(128,64),
                                nn.LayerNorm(64),nn.GELU(),nn.Dropout(.25),nn.Linear(64,18))
        self.input=nn.Linear(size,128)
        if zero:
            nn.init.zeros_(self.tail[-1].weight); nn.init.zeros_(self.tail[-1].bias)
    def forward(self,x): return self.tail(self.input(x))

def probabilities(z): return torch.softmax(torch.as_tensor(z),dim=1).numpy()

def metrics(y,p):
    p=np.asarray(p,dtype=np.float64); p=p/p.sum(1,keepdims=True)
    return dict(accuracy=float(np.mean(p.argmax(1)==y)),balanced_accuracy=float(balanced_accuracy_score(y,p.argmax(1))),
                cross_entropy=float(log_loss(y,p,labels=np.arange(18))))

def rank(score): return (score["balanced_accuracy"],-score["cross_entropy"])

def paired(y,base,candidate,groups):
    correct0=base.argmax(1)==y; correct1=candidate.argmax(1)==y
    unique=np.unique(groups); rng=np.random.default_rng(44)
    # Prompt bootstrap recomputes macro recall, retaining per-class denominators.
    counts=np.stack([np.bincount(y[groups==g],minlength=18) for g in unique])
    delta=np.stack([np.bincount(y[groups==g],weights=(correct1[groups==g].astype(float)-correct0[groups==g]),minlength=18) for g in unique])
    samples=rng.integers(len(unique),size=(SPEC["bootstrap"],len(unique)))
    den=counts[samples].sum(1); num=delta[samples].sum(1)
    values=np.nanmean(np.divide(num,den,out=np.full(num.shape,np.nan),where=den>0),axis=1)*100
    return dict(delta_balanced_accuracy_pp=100*(balanced_accuracy_score(y,candidate.argmax(1))-balanced_accuracy_score(y,base.argmax(1))),
                ci95_prompt_bootstrap_pp=np.quantile(values,[.025,.975]).tolist(),corrected=int((~correct0&correct1).sum()),
                broken=int((correct0&~correct1).sum()),disagreement=int((base.argmax(1)!=candidate.argmax(1)).sum()),prompts=len(unique))


def status(phase,**kw):
    row=dict(phase=phase,pid=os.getpid(),utc=pd.Timestamp.now(tz='UTC').isoformat(),**kw)
    save_json(OUT/'state.json',row);print(json.dumps(row,ensure_ascii=False),flush=True)


def free_gpu():
    if not torch.cuda.is_available():return 0.
    return torch.cuda.mem_get_info()[0]/1024**3


def wait_and_lock():
    """Hold own execution lock; wait for whole upstream and global resource lock."""
    while True:
        s=json.loads((UPSTREAM/'state.json').read_text())
        if s.get('phase') in ['failed','error']:
            raise RuntimeError('Predecessor failed; preserve its checkpoint, do not bypass dependency')
        if s.get('phase')=='complete' and (OUT/'model_manifest.json').exists():
            handle=(ROOT/'outputs/ideas_convergence_v1/training.lock').open('a')
            try: fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
            except BlockingIOError:handle.close()
            else:
                if free_gpu()>=6.0:
                    status('global_lock_acquired',free_gpu_gib=free_gpu());return handle
                handle.close()
        status('waiting_for_gpu_and_clean_qwen',predecessor_phase=s.get('phase'),predecessor_step=s.get('step'),
               predecessor_pid=s.get('pid'),models=ORDER,model_downloads_ready=(OUT/'model_manifest.json').exists())
        time.sleep(30)


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)


def adapter_state(model):
    return {k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()}


def restore_adapter(model,state):
    current=adapter_state(model)
    assert current.keys()==state.keys()
    assert all(current[k].shape==state[k].shape for k in state)
    set_peft_model_state_dict(model,state)
    actual=adapter_state(model)
    assert all(torch.equal(actual[k],state[k]) for k in actual)


class FrozenCPUEmbedding(nn.Embedding):
    def forward(self,ids):
        return nn.functional.embedding(ids.cpu(),self.weight,self.padding_idx).to(ids.device)


def new_model(ctx,name,training=True):
    seed_all(SPEC['seed'])
    entry=ctx['models'][name];path=ROOT/entry['local_path']
    cfg=AutoConfig.from_pretrained(path,local_files_only=True)
    assert cfg.num_hidden_layers==entry['num_hidden_layers'] and cfg.hidden_size==entry['hidden_size']
    assert cfg.model_type in ['qwen3','qwen2'];cfg.use_cache=False
    cfg.quantization_config['bnb_4bit_compute_dtype']='bfloat16'
    base,info=AutoModel.from_pretrained(path,config=cfg,local_files_only=True,dtype=torch.bfloat16,
                device_map={'':0},attn_implementation='sdpa',output_loading_info=True)
    assert not info.get('missing_keys') and not info.get('mismatched_keys') and not info.get('error_msgs'),info
    assert all(k.startswith('lm_head.') for k in info.get('unexpected_keys',[])),info
    assert len(base.layers)==entry['num_hidden_layers']
    emb=base.embed_tokens
    base.embed_tokens=FrozenCPUEmbedding(emb.num_embeddings,emb.embedding_dim,padding_idx=emb.padding_idx,
                                        _weight=emb.weight.detach().cpu(),_freeze=True)
    del emb;torch.cuda.empty_cache();base.requires_grad_(False)
    if training:
        base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        base.enable_input_require_grads()
    model=get_peft_model(base,LoraConfig(r=SPEC['rank'],lora_alpha=SPEC['alpha'],lora_dropout=SPEC['lora_dropout'],
                                      bias='none',target_modules=SPEC['targets']))
    for n,p in model.named_parameters():
        if p.requires_grad:
            assert 'lora_' in n,n;p.data=p.data.float()
    assert sum('lora_A.' in n for n,_ in model.named_parameters())==len(base.layers)*len(SPEC['targets'])
    if not training:model.requires_grad_(False).eval()
    head=Head(entry['hidden_size'],zero=True).cuda()
    tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True);tokenizer.padding_side='right'
    if tokenizer.pad_token is None:tokenizer.pad_token=tokenizer.eos_token
    return model,head,tokenizer


def tokenize(ctx,tokenizer):
    tokens=tokenizer(ctx['frame'].text.tolist(),add_special_tokens=False,truncation=True,max_length=SPEC['max_length'])['input_ids']
    assert min(map(len,tokens))>=8;return tokens


def forward(model,head,tokenizer,tokens,indices):
    batch=tokenizer.pad({'input_ids':[tokens[int(i)] for i in indices]},padding=True,return_tensors='pt').to('cuda')
    valid=batch['attention_mask'].bool()
    for special in tokenizer.all_special_ids:valid &= batch['input_ids']!=special
    assert valid.sum(1).min()>0
    with torch.autocast('cuda',dtype=torch.bfloat16):
        hidden=model(**batch,use_cache=False,output_hidden_states=False).last_hidden_state
    mean=(hidden.float()*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
    return head(mean)


def infer(model,head,tokenizer,tokens,indices):
    model.eval();head.eval();pred=[]
    with torch.inference_mode():
        for start in range(0,len(indices),SPEC['microbatch']):
            pred.append(forward(model,head,tokenizer,tokens,indices[start:start+SPEC['microbatch']]).float().cpu())
    z=torch.cat(pred);assert torch.isfinite(z).all();return z


def optimizer(model,head):
    return bnb.optim.PagedAdamW8bit([
        dict(params=[p for p in model.parameters() if p.requires_grad],lr=SPEC['adapter_lr']),
        dict(params=head.parameters(),lr=SPEC['head_lr'])],weight_decay=SPEC['weight_decay'])


def read_context():
    old=json.loads((UPSTREAM/'protocol.json').read_text())
    plan=json.loads((OUT/'plan.json').read_text())
    assert sha(HERE/'core.py')==plan['core_sha256'] and sha(UPSTREAM/'protocol.json')==plan['upstream_protocol_sha256']
    assert sha(UPSTREAM/'protocol.json')==json.loads((UPSTREAM/'encoder/complete.json').read_text())['protocol_sha256']
    assert sha(ROOT/'data/train.csv')==old['data_sha256']
    model_manifest=json.loads((OUT/'model_manifest.json').read_text())
    assert set(model_manifest)==set(ORDER)
    for name,expected in zip(ORDER,plan['correctors']):
        assert model_manifest[name]['repo']==expected['repo'] and model_manifest[name]['revision']==expected['revision']
        assert model_manifest[name]['num_hidden_layers']==expected['blocks']
    for name,record in model_manifest.items():
        for filename,digest in record['files_sha256'].items():assert sha(ROOT/record['local_path']/filename)==digest
    frame=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False);lookup={v:i for i,v in enumerate(frame.id)}
    splits={k:np.array([lookup[v] for v in ids]) for k,ids in old['partitions'].items()}
    assert [len(splits[k]) for k in ['fit','dev','holdout']]==[1727,432,540]
    groups=[set(frame.prompt_id.iloc[splits[k]]) for k in ['fit','dev','holdout']]
    assert all(not (groups[i]&groups[j]) for i in range(3) for j in range(i))
    exposure=np.load(UPSTREAM/'encoder/training_exposure.npz',allow_pickle=False)
    assert np.array_equal(exposure['ids'],frame.id.to_numpy(dtype=str))
    assert not exposure['counts'][splits['dev']].any() and not exposure['counts'][splits['holdout']].any()
    completed=json.loads((UPSTREAM/'encoder/complete.json').read_text())
    assert sha(UPSTREAM/'encoder/selected.pt')==completed['checkpoint_sha256']
    labels=old['labels']; y=frame.model.map({v:i for i,v in enumerate(labels)}).to_numpy(dtype=np.int64)
    source=(HERE/'core.py').read_text();book=json.loads((ROOT/'notebooks/convergencia/boosting_llm_lora.ipynb').read_text())
    assert ''.join(''.join(c['source']) for c in book['cells'] if c['metadata'].get('llm_boost_definition'))==source
    protocol=dict(spec=SPEC,models=model_manifest,upstream_protocol_sha256=sha(UPSTREAM/'protocol.json'),
        base_checkpoint_sha256=completed['checkpoint_sha256'],base_selected_step=completed['selected_step'],
        base_description='Clean task LoRA of Qwen3-14B-Base, 27/40 blocks; not historical v005',
        partitions=old['partitions'],labels=labels,code_sha256=sha(HERE/'core.py'),data_sha256=old['data_sha256'],
        limitations=['Historical development/holdout; exploratory, one initialization per backbone.',
                    'Base14B truncated to27 blocks; both new backbones retain every block.',
                    'Quantized frozen pretrained weights plus trainable LoRA in attention and MLP; not full-weight fine-tuning.',
                    'Training residuals use fit examples previously seen by base; not cross-fitted boosting.',
                    'Same maximum steps/initialization/data in controls; early stopping can differ.',
                    'No new data, no refitting after holdout; no automatic extra seeds.'])
    if (OUT/'protocol.json').exists():assert json.loads((OUT/'protocol.json').read_text())==protocol
    else:save_json(OUT/'protocol.json',protocol)
    ctx=dict(frame=frame,splits=splits,labels=labels,y=y,models=model_manifest,protocol_sha256=sha(OUT/'protocol.json'))
    # Reuse raw means from the audited upstream encoder, no new adaptation or label use.
    cache_manifest=json.loads((UPSTREAM/'features/manifest.json').read_text())
    assert cache_manifest['protocol_sha256']==protocol['upstream_protocol_sha256']
    means=[]
    for i,identity in enumerate(frame.id):
        path=UPSTREAM/'features'/f'{i:04d}.npz';assert sha(path)==cache_manifest['files_sha256'][path.name]
        with np.load(path,allow_pickle=False) as a:
            assert str(a['id'])==identity and str(a['encoder_sha256'])==protocol['base_checkpoint_sha256']
            means.append(a['mean'][-1])
    ck=torch.load(UPSTREAM/'encoder/selected.pt',map_location='cpu',weights_only=False)
    assert ck['protocol_sha256']==protocol['upstream_protocol_sha256'] and ck['labels']==labels
    head=Head(5120);head.load_state_dict(ck['head']);head.eval()
    with torch.inference_mode():base=torch.cat([head(x) for x in torch.tensor(np.stack(means)).split(128)])
    with np.load(UPSTREAM/'clean_qwen_head_predictions.npz',allow_pickle=False) as reference:
        assert np.array_equal(reference['ids'],frame.id.iloc[splits['holdout']].to_numpy(dtype=str))
        assert list(reference['labels'])==labels
        parity=float(np.max(np.abs(probabilities(base[splits['holdout']])-reference['probabilities'])))
        assert parity<2e-6,parity
    ctx['base_logits']=base.clone();ctx['base_head']=ck['head']
    np.savez_compressed(OUT/'base_logits.npz',logits=base.numpy(),ids=frame.id.to_numpy(dtype=str),labels=np.array(labels))
    save_json(OUT/'input_audit.json',dict(rows=len(frame),prompt_disjoint=True,upstream_training_exposure_clean=True,
         frozen_checkpoint_sha256=protocol['base_checkpoint_sha256'],base_prediction_parity_max_abs=parity,cache_hashes_verified=len(frame),models=[{k:v for k,v in m.items() if k!='files_sha256'} for m in model_manifest.values()]))
    return ctx


def gpu_preflight(ctx,name,offset):
    path=OUT/f'{name}_gpu_preflight.json'
    if path.exists():
        assert json.loads(path.read_text())['protocol_sha256']==ctx['protocol_sha256'];return
    status('gpu_preflight',model=name)
    model,head,tok=new_model(ctx,name,True);tokens=tokenize(ctx,tok)
    fit=ctx['splits']['fit'];ix=np.array(sorted(fit,key=lambda i:len(tokens[i]),reverse=True)[:2])
    before=adapter_state(model);head_before=copy.deepcopy(head.state_dict());opt=optimizer(model,head)
    trainable=[p for p in model.parameters() if p.requires_grad]+list(head.parameters())
    frozen=offset[ix].clone();torch.cuda.reset_peak_memory_stats()
    def update():
        model.train();head.train();opt.zero_grad(set_to_none=True)
        correction=forward(model,head,tok,tokens,ix)
        loss=nn.functional.cross_entropy(frozen.cuda()+SPEC['shrinkage']*correction,torch.tensor(ctx['y'][ix],device='cuda'))
        loss.backward()
        grad=sum(float(p.grad.abs().sum()) for p in model.parameters() if p.requires_grad and p.grad is not None)
        assert all(torch.isfinite(p.grad).all() for p in trainable if p.grad is not None)
        nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
        return float(loss.detach()),grad
    first,firstgrad=update();second,secondgrad=update()
    after=adapter_state(model);assert secondgrad>0 and any(not torch.equal(before[k],after[k]) for k in before)
    assert torch.equal(offset[ix],frozen)
    resume=OUT/f'{name}_preflight_resume.pt'
    save_pt(resume,dict(adapter=after,head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
                       optimizer=opt.state_dict(),rng=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all()))
    expected_loss,_=update();expected=adapter_state(model)
    saved=torch.load(resume,map_location='cpu',weights_only=False);restore_adapter(model,saved['adapter']);head.load_state_dict(saved['head'])
    opt.load_state_dict(saved['optimizer']);torch.set_rng_state(saved['rng']);torch.cuda.set_rng_state_all(saved['cuda'])
    actual_loss,_=update();actual=adapter_state(model)
    diff=max(float((expected[k]-actual[k]).abs().max()) for k in expected)
    assert abs(expected_loss-actual_loss)<1e-5 and diff<1e-5,(expected_loss,actual_loss,diff)
    model.eval();head.eval()
    with torch.inference_mode():
        both=forward(model,head,tok,tokens,ix);one=torch.cat([forward(model,head,tok,tokens,[i]) for i in ix])
    assert torch.allclose(both,one,atol=.08,rtol=.03)
    report=dict(passed=True,protocol_sha256=ctx['protocol_sha256'],all_blocks=ctx['models'][name]['num_hidden_layers'],
                trainable_adapter_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                lora_changed=True,previous_ensemble_frozen=True,first_step_lora_gradient=firstgrad,second_step_lora_gradient=secondgrad,
                resume_max_abs_parameter_difference=diff,resume_loss_difference=abs(expected_loss-actual_loss),
                peak_allocated_gib=torch.cuda.max_memory_allocated()/1024**3,preflight_updates_discarded=True,
                sample_ids=ctx['frame'].id.iloc[ix].tolist(),frozen_embedding=not model.get_base_model().embed_tokens.weight.requires_grad)
    assert report['peak_allocated_gib']<7.3
    save_json(path,report);resume.unlink()
    del model,head,opt,trainable,before,after,saved,expected,actual,both,one;gc.collect();torch.cuda.empty_cache()
    status('gpu_preflight_passed',model=name,**report)


def sample_indices(fit,step):
    result=[]
    for pos in range(step*SPEC['effective_batch'],(step+1)*SPEC['effective_batch']):
        epoch,offset=divmod(pos,len(fit));order=np.random.default_rng(SPEC['seed']+epoch).permutation(fit);result.append(order[offset])
    return np.array(result)


def fit_member(ctx,name,mode,previous):
    folder=OUT/f'{mode}_{name}';folder.mkdir(exist_ok=True)
    complete=folder/'complete.json';selected=folder/'selected.pt';predpath=folder/'logits.npz'
    if complete.exists():
        record=json.loads(complete.read_text());assert record['protocol_sha256']==ctx['protocol_sha256']
        assert sha(selected)==record['checkpoint_sha256'] and sha(predpath)==record['predictions_sha256']
        with np.load(predpath,allow_pickle=False) as a:
            assert np.array_equal(a['ids'],ctx['frame'].id.to_numpy(dtype=str));return torch.tensor(a['logits']),record
    factor=SPEC['shrinkage'] if mode=='boost' else 1.
    offset=previous.detach().clone() if mode=='boost' else torch.zeros_like(previous)
    model,head,tok=new_model(ctx,name,True);tokens=tokenize(ctx,tok);opt=optimizer(model,head)
    trainable=[p for p in model.parameters() if p.requires_grad]+list(head.parameters())
    fit,dev=ctx['splits']['fit'],ctx['splits']['dev'];counts=np.bincount(ctx['y'][fit],minlength=18)
    weights=torch.tensor(len(fit)/(18*counts),dtype=torch.float32,device='cuda')
    observed=np.zeros(len(ctx['frame']),dtype=np.int64);history=[];best=(-math.inf,-math.inf);beststep=0;anchor=-math.inf;stale=0;first=0
    resume=folder/'resume.pt'
    if resume.exists():
        r=torch.load(resume,map_location='cpu',weights_only=False);assert r['protocol_sha256']==ctx['protocol_sha256']
        assert torch.equal(r['offset'],offset);restore_adapter(model,r['adapter']);head.load_state_dict(r['head']);opt.load_state_dict(r['optimizer'])
        observed=r['observed'];history=r['history'];best=tuple(r['best']);beststep=r['beststep'];anchor=r['anchor'];stale=r['stale'];first=r['step']
        random.setstate(r['python_rng']);np.random.set_state(r['numpy_rng']);torch.set_rng_state(r['rng']);torch.cuda.set_rng_state_all(r['cuda_rng']);del r
    def checkpoint(step):
        save_pt(resume,dict(adapter=adapter_state(model),head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
             optimizer=opt.state_dict(),step=step,offset=offset,observed=observed,history=history,best=best,beststep=beststep,anchor=anchor,stale=stale,
             python_rng=random.getstate(),numpy_rng=np.random.get_state(),rng=torch.get_rng_state(),cuda_rng=torch.cuda.get_rng_state_all(),protocol_sha256=ctx['protocol_sha256']))
    started=time.monotonic();current=first;stop='max_budget_not_converged';z=loss=None;torch.cuda.reset_peak_memory_stats()
    for step in range(first,SPEC['max_steps']):
        if step>=SPEC['min_steps'] and stale>=SPEC['patience']:stop='development_plateau';break
        model.train();head.train();opt.zero_grad(set_to_none=True)
        warm=min((step+1)/SPEC['warmup'],1.)
        for pg,lr in zip(opt.param_groups,[SPEC['adapter_lr'],SPEC['head_lr']]):pg['lr']=lr*warm
        ix=sample_indices(fit,step);assert set(ix)<=set(fit);loss_value=0.
        for start in range(0,len(ix),SPEC['microbatch']):
            rows=ix[start:start+SPEC['microbatch']]
            z=offset[rows].cuda()+factor*forward(model,head,tok,tokens,rows)
            loss=nn.functional.cross_entropy(z,torch.tensor(ctx['y'][rows],device='cuda'),weight=weights)
            assert torch.isfinite(loss);(loss/SPEC['accumulation']).backward();loss_value+=float(loss.detach())/SPEC['accumulation']
            np.add.at(observed,rows,1)
        nn.utils.clip_grad_norm_(trainable,1.,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);current=step+1
        if current%5==0 or current==1:
            status('training_lora',model=name,mode=mode,step=current,max_steps=SPEC['max_steps'],loss=loss_value,
                   seconds=time.monotonic()-started,peak_gib=torch.cuda.max_memory_allocated()/1024**3)
        if current%SPEC['eval_steps']==0:
            status('development',model=name,mode=mode,step=current)
            zdev=infer(model,head,tok,tokens,dev);score=metrics(ctx['y'][dev],probabilities(offset[dev]+factor*zdev));key=rank(score)
            if key>best:
                best=key;beststep=current
                save_pt(selected,dict(adapter=adapter_state(model),head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},
                  step=current,model=name,mode=mode,labels=ctx['labels'],protocol_sha256=ctx['protocol_sha256']))
            if score['balanced_accuracy']>anchor+SPEC['min_delta']:anchor=score['balanced_accuracy'];stale=0
            else:stale+=1
            history.append(dict(step=current,loss=loss_value,**score,stale=stale));save_json(folder/'history.json',history)
            status('evaluation',model=name,mode=mode,**history[-1])
        if current%SPEC['checkpoint_steps']==0:checkpoint(current)
    if current>=SPEC['min_steps'] and stale>=SPEC['patience']:stop='development_plateau'
    checkpoint(current)
    assert not observed[dev].any() and not observed[ctx['splits']['holdout']].any()
    np.savez_compressed(folder/'training_exposure.npz',ids=ctx['frame'].id.to_numpy(dtype=str),counts=observed)
    ck=torch.load(selected,map_location='cpu',weights_only=False);restore_adapter(model,ck['adapter']);head.load_state_dict(ck['head']);model.requires_grad_(False)
    status('predicting_selected',model=name,mode=mode,selected_step=beststep)
    zall=infer(model,head,tok,tokens,np.arange(len(ctx['frame'])))
    assert torch.equal(offset,previous.detach()) if mode=='boost' else not offset.any()
    np.savez_compressed(predpath,logits=zall.numpy(),ids=ctx['frame'].id.to_numpy(dtype=str),labels=np.array(ctx['labels']))
    report=dict(model=name,mode=mode,steps=current,selected_step=beststep,stop_reason=stop,
       trainable_adapter_parameters=sum(v.numel() for v in ck['adapter'].values()),all_blocks=ctx['models'][name]['num_hidden_layers'],
       dev=metrics(ctx['y'][dev],probabilities(offset[dev]+factor*zall[dev])),training_rows=1727,
       dev_training_exposures=0,holdout_training_exposures=0,protocol_sha256=ctx['protocol_sha256'],
       checkpoint_sha256=sha(selected),predictions_sha256=sha(predpath))
    save_json(complete,report)
    del model,head,opt,trainable,ck,z,loss,weights;gc.collect();torch.cuda.empty_cache()
    status('member_complete',**report);return zall,report


def evaluate_final(ctx,boost,ind,records):
    dev,held=ctx['splits']['dev'],ctx['splits']['holdout'];yd=ctx['y'][dev]
    bd=[metrics(yd,p[dev]) for p in boost];nd=[metrics(yd,p[dev]) for p in ind]
    nb=max(range(len(boost)),key=lambda i:(*rank(bd[i]),-i));ni=max(range(len(ind)),key=lambda i:(*rank(nd[i]),-i))
    selection=dict(boost_stages=nb,independent_stages=ni,boost_development=bd,independent_development=nd,
         selected_without_holdout=True,protocol_sha256=ctx['protocol_sha256'],member_checkpoints={f"{r['mode']}_{r['model']}":r['checkpoint_sha256'] for r in records})
    save_json(OUT/'selection.json',selection);selection_hash=sha(OUT/'selection.json')
    chosen={'base_qwen14':boost[0][held],'boost_selected':boost[nb][held],'independent_selected':ind[ni][held],'independent_same_count':ind[nb][held]}
    y=ctx['y'][held];groups=ctx['frame'].prompt_id.iloc[held].to_numpy()
    scores={k:metrics(y,p) for k,p in chosen.items()}
    comparisons={k:paired(y,chosen['base_qwen14'],p,groups) for k,p in chosen.items() if k!='base_qwen14'}
    comparisons['boost_vs_independent']=paired(y,chosen['independent_selected'],chosen['boost_selected'],groups)
    comparisons['boost_vs_same_count']=paired(y,chosen['independent_same_count'],chosen['boost_selected'],groups)
    np.savez_compressed(OUT/'holdout_predictions.npz',ids=ctx['frame'].id.iloc[held].to_numpy(dtype=str),labels=np.array(ctx['labels']),targets=y,**chosen)
    manifest=dict(base_checkpoint=str((UPSTREAM/'encoder/selected.pt').relative_to(ROOT)),
          base_checkpoint_sha256=json.loads((OUT/'protocol.json').read_text())['base_checkpoint_sha256'],
          stages=[dict(model=name,checkpoint=f'outputs/llm_boosting_v1/boost_{name}/selected.pt',coefficient=SPEC['shrinkage']) for name in ORDER[:nb]],
          models=ctx['models'],labels=ctx['labels'],max_length=SPEC['max_length'],selection_sha256=selection_hash)
    save_json(OUT/'inference_manifest.json',manifest)
    result=dict(status='complete',scope=SPEC['evaluation'],holdout=scores,comparisons=comparisons,selection=selection,records=records,
                protocol_sha256=ctx['protocol_sha256'],selection_sha256=selection_hash,predictions_sha256=sha(OUT/'holdout_predictions.npz'),
                kaggle_submission='not submitted',extra_seeds=False)
    assert sha(OUT/'selection.json')==selection_hash
    save_json(OUT/'results.json',result);pd.DataFrame([dict(model=k,**v) for k,v in scores.items()]).to_csv(OUT/'summary_all.csv',index=False)
    # Independent metric/hash/exposure audit before declaring completion.
    for record in records:
        path=OUT/f"{record['mode']}_{record['model']}"
        assert sha(path/'selected.pt')==record['checkpoint_sha256']
        ex=np.load(path/'training_exposure.npz',allow_pickle=False)
        assert np.array_equal(ex['ids'],ctx['frame'].id.to_numpy(dtype=str)) and not ex['counts'][dev].any() and not ex['counts'][held].any()
    with np.load(OUT/'holdout_predictions.npz',allow_pickle=False) as a:
        for key,score in scores.items():assert metrics(a['targets'],a[key])==score
    audit=dict(passed=True,selection_sha256=selection_hash,all_exposures_clean=True,metrics_recomputed=True,rows=len(held))
    save_json(OUT/'final_audit.json',audit)
    save_json(ROOT/'reports/llm_boosting_execution_20261114.json',dict(status='complete',results=result,audit=audit))
    bookpath=ROOT/'notebooks/convergencia/boosting_llm_lora.ipynb';book=json.loads(bookpath.read_text())
    summary='## Resultados finales de reserva local\n\n'+pd.DataFrame(scores).T.to_string()+'\n\nNo son puntuaciones del test oculto de Kaggle. Ver results.json e intervalos por prompt.\n'
    book['cells']=[c for c in book['cells'] if c['id']!='final-results']
    book['cells'].append(dict(cell_type='markdown',id='final-results',metadata={},source=summary.splitlines(True)))
    bookpath.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
    status('complete',holdout=scores,comparisons=comparisons,boost_stages=nb);return result


def cpu_checks():
    from transformers import Qwen3Config,Qwen3Model,Qwen2Config,Qwen2Model
    reports={}
    for name,Config,Model in [('qwen3',Qwen3Config,Qwen3Model),('qwen2',Qwen2Config,Qwen2Model)]:
        torch.manual_seed(44)
        config=Config(vocab_size=100,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,num_key_value_heads=2,head_dim=8)
        base=Model(config);base.requires_grad_(False)
        model=get_peft_model(base,LoraConfig(r=4,lora_alpha=8,lora_dropout=.05,target_modules=SPEC['targets'],bias='none'))
        head=Head(32,zero=True);ids=torch.arange(24).reshape(3,8)%100;y=torch.tensor([0,1,2]);offset=torch.randn(3,18)
        frozen={k:v.detach().clone() for k,v in model.named_parameters() if not v.requires_grad};initial=adapter_state(model)
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]+list(head.parameters()),lr=.01)
        def update():
            model.train();head.train();opt.zero_grad(set_to_none=True)
            z=offset+SPEC['shrinkage']*head(model(ids).last_hidden_state.mean(1))
            loss=nn.functional.cross_entropy(z,y);loss.backward()
            grad=sum(float(p.grad.abs().sum()) for p in model.parameters() if p.requires_grad and p.grad is not None)
            opt.step();return float(loss.detach()),grad
        first,g0=update();second,g1=update();after=adapter_state(model)
        assert g0==0 and g1>0 and any(not torch.equal(initial[k],after[k]) for k in after)
        saved=dict(adapter=after,head=copy.deepcopy(head.state_dict()),opt=copy.deepcopy(opt.state_dict()),rng=torch.get_rng_state())
        expected,_=update();exp_state=adapter_state(model)
        restore_adapter(model,saved['adapter']);head.load_state_dict(saved['head']);opt.load_state_dict(saved['opt']);torch.set_rng_state(saved['rng'])
        actual,_=update();act_state=adapter_state(model)
        assert expected==actual and all(torch.equal(exp_state[k],act_state[k]) for k in exp_state)
        assert all(torch.equal(dict(model.named_parameters())[k],v) for k,v in frozen.items())
        reports[name]=dict(lora_gradient_after_head_warmup=g1,base_weights_unchanged=True,resume_exact=True,
                           trainable_lora_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
    save_json(OUT/'cpu_checks.json',reports);print('CPU_CHECKS_PASSED',json.dumps(reports),flush=True);return reports


def run_campaign(checks_only=False):
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'execution.lock').open('a') as own:
        fcntl.flock(own,fcntl.LOCK_EX|fcntl.LOCK_NB)
        cpu_checks()
        if checks_only:return
        if (OUT/'results.json').exists():return json.loads((OUT/'results.json').read_text())
        global_handle=None
        try:
            global_handle=wait_and_lock()
            status('verifying_inputs');ctx=read_context();base=ctx['base_logits'].clone();previous=base.clone()
            boost=[probabilities(base)];ind=[boost[0].copy()];summed=ind[0].copy();records=[]
            for i,name in enumerate(ORDER,1):
                gpu_preflight(ctx,name,previous)
                z,record=fit_member(ctx,name,'boost',previous);previous=previous+SPEC['shrinkage']*z
                boost.append(probabilities(previous));records.append(record)
                z,record=fit_member(ctx,name,'independent',base);summed+=probabilities(z);ind.append(summed/(i+1));records.append(record)
            return evaluate_final(ctx,boost,ind,records)
        except BaseException as e:
            status('failed',error=repr(e),traceback=traceback.format_exc());raise
        finally:
            if global_handle is not None:global_handle.close()
