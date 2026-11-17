"""Two independent encoder pilots. Does not mutate earlier campaigns."""
import os
os.environ.setdefault('USE_TF','0')
os.environ.setdefault('TOKENIZERS_PARALLELISM','false')
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
os.environ.setdefault('PYTORCH_ALLOC_CONF','expandable_segments:True')
import json,hashlib,time,random,fcntl,gc,sys,traceback,datetime
from pathlib import Path
from contextlib import contextmanager
import numpy as np
import pandas as pd
import torch
from torch import nn
from transformers import AutoModel,AutoTokenizer
from peft import LoraConfig,get_peft_model,get_peft_model_state_dict,set_peft_model_state_dict
from sklearn.metrics import balanced_accuracy_score,f1_score,log_loss
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
OUT=ROOT/'outputs/encoder_alternatives_v1'
SOURCE=ROOT/'research/20261117/encoder_alternatives/run.py'
PYTHON='/home/sheng/venvs/ml/bin/python'
ARMS={'ettin_1b':'jhu-clsp/ettin-encoder-1b','deberta_v3_large':'microsoft/deberta-v3-large'}
SPEC=dict(seed=44,max_steps=300,min_steps=180,batch=16,micro=2,eval_every=60,save_every=15,
    patience=4,min_delta=.002,adapter_lr=5e-5,head_lr=5e-4,warmup=20,weight_decay=.01,
    max_length=384,rank=16,alpha=32,lora_dropout=.05,
    readout='Eight depth-spaced block outputs; masked token mean; nonaffine LN; concat; Linear18',
    selection='Development BA, then cross entropy; seal both arms before holdout',
    data='Original fit only: 1727 fit / 432 dev / 540 holdout, grouped by official prompt',
    training='BF16 pretrained encoder + FP32 LoRA; no pretrained authorship adapters; PagedAdamW8bit',
    limitations=['Short pilot, not convergence','Different tokenizers, widths, adapter targets and pretraining; not isolated architecture effect',
    'Qwen reference is NF4 truncated 27 blocks, reads through24; new encoders are full BF16',
    'Historical holdout already examined; one seed; no automatic expansion or Kaggle submission'])
torch.set_num_threads(2)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def read(p):return json.loads(Path(p).read_text())
def save(p,d):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp')
    t.write_text(json.dumps(d,indent=2,ensure_ascii=False)+'\n');t.replace(p)
def tsave(p,d):
    p=Path(p);t=p.with_suffix('.tmp');torch.save(d,t);t.replace(p)
def nsave(p,**d):
    p=Path(p);t=p.with_suffix('.tmp')
    with t.open('wb') as f:np.savez_compressed(f,**d)
    t.replace(p)
def state(phase,**kw):
    d=dict(phase=phase,pid=os.getpid(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),**kw)
    save(OUT/'state.json',d);print(json.dumps(d),flush=True)
def seed():
    random.seed(44);np.random.seed(44);torch.manual_seed(44);torch.cuda.manual_seed_all(44)
    torch.backends.cudnn.benchmark=False
def context():
    p=read(OUT/'protocol.json')
    assert p['source_sha256']==sha(SOURCE),'Source changed after protocol seal'
    assert p['data_sha256']==sha(ROOT/'data/train.csv')
    assert p['parent_sha256']==sha(ROOT/'outputs/screening_qwen_combo_v1/protocol.json')
    f=pd.read_csv(ROOT/'data/train.csv',dtype=str,keep_default_na=False);lookup={v:i for i,v in enumerate(f.id)}
    ix={k:np.array([lookup[v] for v in ids]) for k,ids in p['partitions'].items()}
    assert [len(ix[k]) for k in ['fit','dev','holdout']]==[1727,432,540]
    assert len(set(np.concatenate(list(ix.values()))))==2699
    g={k:set(f.prompt_id.iloc[v]) for k,v in ix.items()}
    assert not(g['fit']&g['dev'] or g['fit']&g['holdout'] or g['dev']&g['holdout'])
    y=f.model.map({s:i for i,s in enumerate(p['labels'])}).to_numpy(dtype=np.int64)
    return dict(protocol=p,frame=f,ix=ix,y=y,hash=sha(OUT/'protocol.json'))
def prepare():
    from huggingface_hub import HfApi,snapshot_download
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/'prepare.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        if (OUT/'protocol.json').exists():context();state('already_prepared');return
        parent=read(ROOT/'outputs/screening_qwen_combo_v1/protocol.json')
        models={}
        for arm,repo in ARMS.items():
            state('download',arm=arm)
            pin=OUT/arm/'download_pin.json'
            if pin.exists():rev=read(pin)['revision']
            else:
                rev=HfApi().model_info(repo).sha;save(pin,dict(repo=repo,revision=rev))
            files=HfApi().list_repo_files(repo,revision=rev)
            weight_patterns=['*.safetensors'] if any(f.endswith('.safetensors') for f in files) else ['pytorch_model*.bin']
            directory=snapshot_download(repo,revision=rev,allow_patterns=weight_patterns+['*.json','*.txt','*.model','*.spm'],max_workers=2)
            models[arm]=dict(repo=repo,revision=rev,path=directory,
                files={p.name:sha(p) for p in Path(directory).iterdir() if p.is_file()})
        save(OUT/'protocol.json',dict(spec=SPEC,models=models,partitions=parent['partitions'],labels=parent['labels'],
            parent_sha256=sha(ROOT/'outputs/screening_qwen_combo_v1/protocol.json'),data_sha256=sha(ROOT/'data/train.csv'),
            source_sha256=sha(SOURCE),qwen_reference='outputs/screening_qwen_combo_v1/many8_mean',
            theoretical_order=['ettin_1b','deberta_v3_large'],
            theoretical_order_note='Hypothesis before any new development evaluation; no predicted score'))
        context();state('prepared')
class Head(nn.Module):
    def __init__(self,width):super().__init__();self.linear=nn.Linear(8*width,18)
    def forward(self,states,mask):
        denom=mask.sum(1,keepdim=True).clamp_min(1)
        pooled=[nn.functional.layer_norm((h.float()*mask.unsqueeze(-1)).sum(1)/denom,(h.shape[-1],)) for h in states]
        return self.linear(torch.cat(pooled,-1))
def build(ctx,arm):
    seed();m=ctx['protocol']['models'][arm];path=Path(m['path'])
    for name,h in m['files'].items():assert sha(path/name)==h
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    kw=dict(local_files_only=True,torch_dtype=torch.bfloat16,attn_implementation='sdpa' if arm=='ettin_1b' else 'eager')
    if arm=='ettin_1b':kw['reference_compile']=False
    base=AutoModel.from_pretrained(path,**kw)
    depth=base.config.num_hidden_layers
    layers=[max(1,round(depth*k/24)) for k in [2,4,6,8,12,16,20,24]]
    assert len(set(layers))==8
    targets=[]
    for name,module in base.named_modules():
        if not isinstance(module,nn.Linear):continue
        if arm=='ettin_1b' and name.startswith('layers.') and name.split('.')[-1] in ['Wqkv','Wo','Wi']:targets.append(name)
        if arm=='deberta_v3_large' and name.startswith('encoder.layer.') and name.split('.')[-1] in ['query_proj','key_proj','value_proj','dense']:targets.append(name)
    assert len(targets)>=depth*3,(arm,targets)
    model=get_peft_model(base,LoraConfig(r=16,lora_alpha=32,lora_dropout=.05,target_modules=targets,bias='none')).to('cuda')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    head=Head(base.config.hidden_size).to('cuda')
    trainable=[p for p in model.parameters() if p.requires_grad]+list(head.parameters())
    assert all('lora_' in name for name,p in model.named_parameters() if p.requires_grad)
    save(OUT/arm/'architecture.json',dict(depth=depth,readout_layers=layers,width=base.config.hidden_size,targets=targets,
        trainable_parameters=sum(p.numel() for p in trainable),total_parameters=sum(p.numel() for p in model.parameters()),
        weights_precision='BF16; trainable adapter FP32',max_length=384))
    return model,head,tok,layers,trainable
def tokens_for(ctx,tok,split):
    indices=ctx['ix'][split];out={}
    for i in indices:
        out[int(i)]=tok(ctx['frame'].text.iloc[i],truncation=True,max_length=384,return_special_tokens_mask=True)
    return out
def forward(model,head,tok,layers,tokens,ix):
    items=[dict(tokens[int(i)]) for i in ix]
    masks=[x.pop('special_tokens_mask') for x in items]
    b=tok.pad(items,padding=True,return_tensors='pt')
    valid=b['attention_mask'].bool().clone()
    for j,m in enumerate(masks):valid[j,:len(m)] &= ~torch.tensor(m,dtype=torch.bool)
    assert valid.any(1).all()
    b={k:v.to('cuda') for k,v in b.items()};valid=valid.to('cuda')
    with torch.autocast('cuda',dtype=torch.bfloat16):
        h=model(**b,output_hidden_states=True,return_dict=True).hidden_states
    return head([h[k] for k in layers],valid)
def metrics(y,p):
    return dict(balanced_accuracy=float(balanced_accuracy_score(y,p.argmax(1))),
        accuracy=float((y==p.argmax(1)).mean()),macro_f1=float(f1_score(y,p.argmax(1),average='macro',zero_division=0)),
        cross_entropy=float(log_loss(y,p,labels=list(range(18)))))
@torch.no_grad()
def evaluate(ctx,model,head,tok,layers,tokens,split):
    model.eval();head.eval();ix=ctx['ix'][split]
    p=np.concatenate([forward(model,head,tok,layers,tokens,ix[j:j+2]).softmax(-1).cpu().numpy() for j in range(0,len(ix),2)])
    assert np.isfinite(p).all()
    return p,metrics(ctx['y'][ix],p)
def batch_indices(fit,step):
    result=[]
    for pos in range(step*16,(step+1)*16):
        epoch,offset=divmod(pos,len(fit));result.append(np.random.default_rng(44+epoch).permutation(fit)[offset])
    return np.array(result)
def rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),cuda=torch.cuda.get_rng_state_all())
def restore_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch']);torch.cuda.set_rng_state_all(r['cuda'])
def weights(ctx):
    counts=np.bincount(ctx['y'][ctx['ix']['fit']],minlength=18);w=len(ctx['ix']['fit'])/(18*counts)
    return torch.tensor(w,dtype=torch.float32,device='cuda')
def snapshot(model,head,ctx,step):
    return dict(adapter={k:v.detach().cpu().clone() for k,v in get_peft_model_state_dict(model).items()},
        head={k:v.detach().cpu().clone() for k,v in head.state_dict().items()},step=step,protocol_sha256=ctx['hash'])
def load(ck,model,head,ctx):
    assert ck['protocol_sha256']==ctx['hash']
    set_peft_model_state_dict(model,ck['adapter']);head.load_state_dict(ck['head'])
def optimizer(model,head):
    from bitsandbytes.optim import PagedAdamW8bit
    return PagedAdamW8bit([dict(params=[p for p in model.parameters() if p.requires_grad],lr=5e-5),
        dict(params=head.parameters(),lr=5e-4)],weight_decay=.01)
def preflight(ctx,arm):
    path=OUT/arm/'preflight.json'
    if path.exists():
        assert read(path)['protocol_sha256']==ctx['hash'] and read(path)['passed'];return
    model,head,tok,layers,trainable=build(ctx,arm);tokens=tokens_for(ctx,tok,'fit')
    # Longest original fit examples exercise the largest real activation shape.
    ix=sorted(ctx['ix']['fit'],key=lambda i:len(tokens[int(i)]['input_ids']),reverse=True)[:2]
    model.train();head.train();opt=optimizer(model,head);w=weights(ctx)
    before=snapshot(model,head,ctx,0);r=rng()
    frozen=next(p for p in model.parameters() if not p.requires_grad)
    frozen_copy=frozen.detach().cpu().clone()
    torch.cuda.reset_peak_memory_stats()
    loss=nn.functional.cross_entropy(forward(model,head,tok,layers,tokens,ix),torch.tensor(ctx['y'][ix],device='cuda'),weight=w)
    assert torch.isfinite(loss);loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in trainable)
    assert any(p.grad is not None and bool(p.grad.abs().sum()>0) for p in model.parameters() if p.requires_grad)
    assert head.linear.weight.grad.abs().sum()>0
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    nn.utils.clip_grad_norm_(trainable,1,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True)
    assert torch.equal(frozen_copy,frozen.detach().cpu())
    model.eval();head.eval()
    with torch.no_grad():a=forward(model,head,tok,layers,tokens,ix).cpu()
    ck=snapshot(model,head,ctx,1);tmp=OUT/arm/'preflight_resume.pt'
    tsave(tmp,dict(**ck,optimizer=opt.state_dict(),rng=rng()))
    disk=torch.load(tmp,map_location='cpu',weights_only=False);load(disk,model,head,ctx);opt.load_state_dict(disk['optimizer']);restore_rng(disk['rng'])
    with torch.no_grad():b=forward(model,head,tok,layers,tokens,ix).cpu()
    assert torch.equal(a,b),'Reload prediction mismatch'
    peak=torch.cuda.max_memory_allocated()/1024**3
    save(path,dict(passed=True,protocol_sha256=ctx['hash'],peak_allocated_gib=peak,loss=float(loss),
        fit_ids=ctx['frame'].id.iloc[ix].tolist(),finite_gradients=True,adapter_gradients=True,
        frozen_parameter_sample_unchanged=True,checkpoint_reload_exact=True,
        note='Discarded update; production rebuilds pretrained model from seed44. No holdout used.'))
    del model,head,opt,loss,trainable,before,ck,disk,tokens;gc.collect();torch.cuda.empty_cache()
def train(ctx,arm):
    directory=OUT/arm
    if (directory/'complete.json').exists():
        c=read(directory/'complete.json');assert c['protocol_sha256']==ctx['hash'];return
    preflight(ctx,arm)
    model,head,tok,layers,trainable=build(ctx,arm)
    tokens=tokens_for(ctx,tok,'fit');tokens.update(tokens_for(ctx,tok,'dev'))
    opt=optimizer(model,head);w=weights(ctx)
    obs=np.zeros(2699,dtype=np.int64);start=0;best=(-1,-float('inf'));beststep=0;anchor=-1.;stale=0;history=[]
    if (directory/'resume.pt').exists():
        ck=torch.load(directory/'resume.pt',map_location='cpu',weights_only=False);load(ck,model,head,ctx)
        opt.load_state_dict(ck['optimizer']);obs=ck['observed'];start=ck['step'];best=tuple(ck['best']);beststep=ck['beststep']
        anchor=ck['anchor'];stale=ck['stale'];history=ck['history'];restore_rng(ck['rng']);del ck
    stop='max_budget_not_converged';current=start
    for step in range(start,300):
        if (OUT/'STOP').exists():stop='user_stopped';break
        if step>=180 and stale>=4:stop='development_plateau';break
        model.train();head.train();opt.zero_grad(set_to_none=True)
        for group,lr in zip(opt.param_groups,[5e-5,5e-4]):group['lr']=lr*min((step+1)/20,1)
        indices=batch_indices(ctx['ix']['fit'],step);assert set(indices)<=set(ctx['ix']['fit']);lossval=0.
        for j in range(0,16,2):
            ix=indices[j:j+2]
            z=forward(model,head,tok,layers,tokens,ix)
            loss=nn.functional.cross_entropy(z,torch.tensor(ctx['y'][ix],device='cuda'),weight=w)/8
            assert torch.isfinite(loss);loss.backward();lossval+=float(loss);np.add.at(obs,ix,1)
        nn.utils.clip_grad_norm_(trainable,1,error_if_nonfinite=True);opt.step();opt.zero_grad(set_to_none=True);current=step+1
        if current==1 or current%5==0:state('training',arm=arm,step=current,loss=lossval)
        if current%60==0:
            p,m=evaluate(ctx,model,head,tok,layers,tokens,'dev');key=(m['balanced_accuracy'],-m['cross_entropy'])
            if key>best:
                best=key;beststep=current;tsave(directory/'selected.pt',snapshot(model,head,ctx,current))
                nsave(directory/'development.npz',ids=ctx['frame'].id.iloc[ctx['ix']['dev']].to_numpy(dtype=str),targets=ctx['y'][ctx['ix']['dev']],probabilities=p)
            if m['balanced_accuracy']>anchor+.002:anchor=m['balanced_accuracy'];stale=0
            else:stale+=1
            history.append(dict(step=current,**m));save(directory/'history.json',history);state('development',arm=arm,step=current,**m)
        if current%15==0:
            tsave(directory/'resume.pt',dict(**snapshot(model,head,ctx,current),optimizer=opt.state_dict(),rng=rng(),
                observed=obs,best=best,beststep=beststep,anchor=anchor,stale=stale,history=history))
    if stop=='user_stopped':raise RuntimeError('STOP requested; retained latest periodic checkpoint')
    assert beststep>0 and obs[ctx['ix']['dev']].sum()==obs[ctx['ix']['holdout']].sum()==0
    assert obs.sum()==current*16
    save(directory/'complete.json',dict(status='complete',protocol_sha256=ctx['hash'],optimizer_steps=current,
        selected_step=beststep,best_development_ba=best[0],stop_reason=stop,exposures=int(obs.sum()),
        dev_exposures=0,holdout_exposures=0,selected_sha256=sha(directory/'selected.pt'),
        resume_sha256=sha(directory/'resume.pt'),preflight_sha256=sha(directory/'preflight.json')))
    del model,head,opt,trainable,tokens;gc.collect();torch.cuda.empty_cache()
def solar_clear():
    root=Path('/home/sheng/proyectos/filament-segmentation-2026/runs')
    required={'mitb2-20261114':'comparison_complete','augmentation43':'complete'}
    if (root/'gpu_priority46/status.json').exists():required['gpu_priority46']='complete'
    return all((root/k/'status.json').exists() and read(root/k/'status.json').get('phase')==v for k,v in required.items()) and not (root/'GPU_LOCK').exists()
@contextmanager
def gpu_lock():
    with (ROOT/'outputs/ideas_convergence_v1/training.lock').open('a') as f:
        while True:
            if (OUT/'STOP').exists():raise RuntimeError('STOP requested while waiting')
            if solar_clear():
                try:fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB);break
                except BlockingIOError:pass
            state('waiting_gpu_priority');time.sleep(15)
        assert solar_clear()
        assert torch.cuda.is_available() and torch.cuda.mem_get_info()[0]>=6*1024**3,'GPU occupied'
        yield
def finish(ctx):
    selections={a:read(OUT/a/'complete.json') for a in ARMS}
    for a,c in selections.items():
        assert c['selected_sha256']==sha(OUT/a/'selected.pt') and c['protocol_sha256']==ctx['hash']
    path=OUT/'selections.json'
    if path.exists():assert read(path)==selections
    else:save(path,selections)
    # No holdout inference above this seal.
    results={}
    with np.load(ROOT/'outputs/screening_qwen_combo_v1/many8_mean/holdout_predictions.npz') as q:
        qids=q['ids'].astype(str);qp=q['probabilities']
    ids=ctx['frame'].id.iloc[ctx['ix']['holdout']].to_numpy(dtype=str)
    order={v:i for i,v in enumerate(qids)};assert set(qids)==set(ids);qp=qp[[order[v] for v in ids]]
    target=ctx['y'][ctx['ix']['holdout']];groups=ctx['frame'].prompt_id.iloc[ctx['ix']['holdout']].to_numpy()
    for arm in ARMS:
        path=OUT/arm/'results.json'
        if path.exists():
            results[arm]=read(path);continue
        model,head,tok,layers,trainable=build(ctx,arm)
        ck=torch.load(OUT/arm/'selected.pt',map_location='cpu',weights_only=False);load(ck,model,head,ctx)
        tokens=tokens_for(ctx,tok,'holdout');p,m=evaluate(ctx,model,head,tok,layers,tokens,'holdout')
        nsave(OUT/arm/'holdout_predictions.npz',ids=ids,targets=target,probabilities=p,classes=np.array(ctx['protocol']['labels']))
        differences=(p.argmax(1)==target).astype(float)-(qp.argmax(1)==target)
        block=np.array([differences[groups==g].mean() for g in np.unique(groups)])
        rr=np.random.default_rng(20261117);ci=np.quantile(block[rr.integers(len(block),size=(3000,len(block)))].mean(1)*100,[.025,.975]).tolist()
        results[arm]=dict(holdout=m,encoder=selections[arm],qwen_reference=metrics(target,qp),
            delta_ba_pp=100*(m['balanced_accuracy']-balanced_accuracy_score(target,qp.argmax(1))),paired_prompt_ci95_pp=ci,
            selection_sha256=sha(OUT/'selections.json'),predictions_sha256=sha(OUT/arm/'holdout_predictions.npz'),
            development_expansion_eligible=selections[arm]['best_development_ba']>=.3888888888888889+.01,
            automatic_expansion=False,scope='Single seed historical holdout; pilot; recipe comparison, not pure architecture attribution')
        save(path,results[arm]);del model,head,trainable,tokens,ck;gc.collect();torch.cuda.empty_cache()
    save(OUT/'results.json',dict(status='complete',arms=results));state('complete')
def run():
    ctx=context()
    with (OUT/'execution.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        with gpu_lock():
            for arm in ARMS:state('starting_arm',arm=arm);train(ctx,arm)
            finish(ctx)
if __name__=='__main__':
    try:
        if sys.argv[1]=='prepare':prepare()
        elif sys.argv[1]=='run':run()
        else:raise ValueError('Use prepare or run')
    except Exception as exc:
        save(OUT/'error.json',dict(error=repr(exc),traceback=traceback.format_exc(),utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
        raise

