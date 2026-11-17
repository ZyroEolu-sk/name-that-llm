# Embedded in each convergence notebook. Never imports another project module.
import fcntl, subprocess, contextlib, platform, shutil
from huggingface_hub import snapshot_download
CAMPAIGN_ID='ideas_convergence_v1'
IS_KAGGLE=Path('/kaggle/working').exists()
ROOT=Path('/kaggle/working') if IS_KAGGLE else next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
POLICY=dict(monitor='development_balanced_accuracy',min_delta=.002,every_steps=60,
            minimum_steps=600,minimum_splice_steps=5179,patience_checks=8,
            lr_reduction_factor=.5,lr_reductions_before_stop=3,warmup_steps=60,
            max_steps=12000,max_splice_steps=20716,checkpoint_every_steps=120,
            label_smoothing=.05,selection='maximum development BA, tie minimum development CE, then earliest step',
            stop_label='development_plateau',cap_label='max_budget_not_converged',
            target='best observed development BA for this recipe, not a guaranteed global maximum')
CONDITIONS=['originals','augmentation_2837','augmentation_5512','augmentation_5512_kimi2']
BASE_RUN=Path('outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1')
OLD_RUN=Path('outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1')
MORE_RUN=Path('outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1')
SPLICE_RUN=Path('outputs/experiments/splice_originals_v001')

def atomic_torch(path,value):
    path=Path(path);tmp=path.with_suffix('.tmp');torch.save(value,tmp);tmp.replace(path)

def state_rng():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])

def set_rng(r):
    random.setstate(r['python']);np.random.set_state(r['numpy']);torch.set_rng_state(r['torch'])
    if r['cuda']:torch.cuda.set_rng_state_all(r['cuda'])

def plateau_update(state,score,step,minimum,policy=POLICY):
    state=dict(state)
    if score>state['anchor']+policy['min_delta']:
        state.update(anchor=score,bad=0)
    else:state['bad']+=1
    action='continue'
    if step>=minimum and state['bad']>=policy['patience_checks']:
        if state['reductions']<policy['lr_reductions_before_stop']:
            state['reductions']+=1;state['bad']=0;action='reduce_lr'
        else:action='development_plateau'
    return state,action

def setup_context(condition):
    global FRAME,SPLITS,FIT_DATASET_INDICES,FIT_LOCAL_BY_GLOBAL,AUG_ROW_BY_KEY,AUG_PROMPTS_BY_MODEL
    global AUG_DOMAIN_BY_PROMPT,AUG_SUBTOPIC_BY_PROMPT,AUGMENTATION_FRACTION,OUT
    original=pd.read_csv(locate_data()/'train.csv',dtype=str,keep_default_na=False)
    assert len(original)==2699 and original.id.is_unique
    splits=split_rows(original);assert [len(splits[k]) for k in ['fit','dev','holdout']]==[1727,432,540]
    parts={k:original.id.iloc[v].tolist() for k,v in splits.items()}
    if not IS_KAGGLE:assert parts==json.loads((ROOT/BASE_RUN/'protocol.json').read_text())['partitions']
    splice=condition in ['all_splices','matched_repeated_originals']
    augmentation=condition.startswith('augmentation')
    source_hashes={'original_train':sha_file(locate_data()/'train.csv')}
    aug=pd.DataFrame(columns=['id','prompt_id','text','model','domain','subtopic'])
    if augmentation:
        assert not IS_KAGGLE,'Private generated data are not uploaded by these notebooks.'
        p=ROOT/(OLD_RUN if condition=='augmentation_2837' else MORE_RUN)/'accepted_augmentation.csv'
        aug=pd.read_csv(p,dtype=str,keep_default_na=False)
        assert len(aug)==(2837 if condition=='augmentation_2837' else 5512)
        forbidden=set(original.prompt_id.iloc[np.r_[splits['dev'],splits['holdout']]])
        assert not set(aug.source_prompt_group)&forbidden
        assert not set(aug.id)&set(original.id)
        source_hashes['accepted_augmentation']=sha_file(p)
    frame=pd.concat([original,aug[['id','prompt_id','text','model']]],ignore_index=True) if augmentation else original.copy()
    schedule_arrays=None;ids_cache=None;lengths=None
    if splice:
        assert not IS_KAGGLE
        data=ROOT/'data/experiments/splice_originals_v001'
        manifest=json.loads((data/'manifest.json').read_text());assert manifest['accepted']==163970
        for name,h in manifest['files_sha256'].items():assert sha_file(data/name)==h
        for k in splits:assert pd.read_parquet(data/f'{k}_originals.parquet').id.tolist()==parts[k]
        mixed=pd.read_parquet(data/'synthetic_splices.parquet');ix={x:i for i,x in enumerate(original.id)}
        a=np.array([ix[x] for x in mixed.source_id_a]);b=np.array([ix[x] for x in mixed.source_id_b])
        assert set(a)|set(b)==set(splits['fit'])
        frame=pd.concat([original,mixed[['id','text','model']].assign(prompt_id='experimental_splice')],ignore_index=True)
        schedule_arrays={'all_splices':np.r_[splits['fit'],np.arange(len(original),len(frame))],
                         'matched_repeated_originals':np.r_[splits['fit'],a]}
        assert len(schedule_arrays['all_splices'])==165697
        cache=ROOT/SPLICE_RUN/'token_cache';cm=json.loads((cache/'manifest.json').read_text())
        assert cm['identity']['data_manifest_sha256']==sha_file(data/'manifest.json')
        for name,h in cm['files_sha256'].items():assert sha_file(cache/name)==h
        ids_cache=np.load(cache/'input_ids.npy',mmap_mode='r');lengths=np.load(cache/'lengths.npy',mmap_mode='r')
        assert len(ids_cache)==len(frame)
        source_hashes['splice_manifest']=sha_file(data/'manifest.json')
    labels=sorted(original.model.unique());targets=frame.model.map(dict(zip(labels,range(18)))).to_numpy()
    if splice:assert np.array_equal(targets[schedule_arrays['all_splices']],targets[schedule_arrays['matched_repeated_originals']])
    base=snapshot_download(COMMON['model'],revision=COMMON['revision'],local_files_only=not IS_KAGGLE)
    tokenizer=AutoTokenizer.from_pretrained(base,local_files_only=True)
    config=AutoConfig.from_pretrained(base,local_files_only=True);config.reference_compile=False
    tokens=None if splice else tokenizer(frame.text.tolist(),truncation=True,max_length=COMMON['max_length'])
    numeric=np.zeros((len(frame),129),dtype=np.float32) if splice else style_matrix(frame.text.tolist())[0]
    mean,scale=scaler_fit(numeric,splits['fit'])
    # Identical fit-only basis across all arms; compute once per host, never from evaluation rows.
    basis_path=CAMPAIGN/'prompt_basis.npz'
    if (ROOT/BASE_RUN/'prompt_basis.npz').exists():basis_path=ROOT/BASE_RUN/'prompt_basis.npz'
    basis=center=None
    if basis_path.exists():
        arr=np.load(basis_path,allow_pickle=False);assert arr['fit_ids'].tolist()==parts['fit'];basis,center=arr['basis'],arr['center']
    FRAME=frame;SPLITS=splits;OUT=CAMPAIGN/condition;OUT.mkdir(parents=True,exist_ok=True)
    FIT_DATASET_INDICES=np.r_[splits['fit'],np.arange(len(original),len(frame))] if augmentation else splits['fit']
    FIT_LOCAL_BY_GLOBAL={int(g):i for i,g in enumerate(FIT_DATASET_INDICES)}
    AUG_ROW_BY_KEY={(r.model,r.prompt_id):len(original)+i for i,r in enumerate(aug.itertuples())}
    AUG_PROMPTS_BY_MODEL={m:set(d.prompt_id) for m,d in aug.groupby('model')}
    AUG_DOMAIN_BY_PROMPT=dict(zip(aug.prompt_id,aug.domain));AUG_SUBTOPIC_BY_PROMPT=dict(zip(aug.prompt_id,aug.subtopic))
    AUGMENTATION_FRACTION=.25 if condition=='augmentation_2837' else .5
    SCHEDULE_CACHE.clear()
    protocol=dict(campaign=CAMPAIGN_ID,policy=POLICY,common=COMMON,condition=condition,
                  source_hashes=source_hashes,partitions=parts,labels=labels,
                  code_sha256=ENGINE_SHA256,core_sha256=CORE_SHA256,
                  evaluation='540 historical original texts; no new independent confirmation; no leaderboard score',
                  exposure_fraction=AUGMENTATION_FRACTION if augmentation else 0,
                  kimi_multiplier=2 if condition.endswith('kimi2') else 1,
                  precision='BF16 when supported, otherwise FP32; recorded per run')
    p=OUT/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol,'Protocol changed: create a new campaign.'
    else:save_json(p,protocol)
    return dict(frame=frame,original=original,targets=targets,labels=labels,splits=splits,base=base,config=config,
                tokenizer=tokenizer,tokens=tokens,numeric=numeric,mean=mean,scale=scale,basis=basis,center=center,
                splice=splice,augmentation=augmentation,ids_cache=ids_cache,lengths=lengths,schedules=schedule_arrays,
                protocol_sha256=sha_file(p),groups=pd.factorize(frame.prompt_id,sort=True)[0],condition=condition)

def batches_for(ctx,seed,epoch):
    if ctx['splice']:
        # Each pass uses all entries; same class sequence for both paired conditions.
        order=np.random.RandomState(seed+1000*(epoch-1)).permutation(165697)
        ix=ctx['schedules'][ctx['condition']][order]
        return [ix[i:i+8] for i in range(0,len(ix),8)]
    local=paired_batches(FRAME,SPLITS['fit'],seed,epoch) if ctx['augmentation'] else ORIGINAL_PAIRED_BATCHES(FRAME,SPLITS['fit'],seed,epoch)
    indices=FIT_DATASET_INDICES if ctx['augmentation'] else SPLITS['fit']
    return [indices[np.asarray(b)] for b in local]

def inputs_for(ctx,ix,device):
    if ctx['splice']:
        size=min(COMMON['max_length'],math.ceil(int(ctx['lengths'][ix].max())/8)*8)
        ids=torch.as_tensor(np.array(ctx['ids_cache'][ix,:size]),dtype=torch.long,device=device)
        lens=torch.as_tensor(np.array(ctx['lengths'][ix]),device=device)
        batch=dict(input_ids=ids,attention_mask=(torch.arange(size,device=device)[None,:]<lens[:,None]).long())
    else:
        rows=[{k:ctx['tokens'][k][int(i)] for k in ['input_ids','attention_mask']} for i in ix]
        padded=ctx['tokenizer'].pad(rows,padding=True,pad_to_multiple_of=8,return_tensors='pt')
        batch={k:v.to(device) for k,v in padded.items() if k in ['input_ids','attention_mask']}
    batch['numeric']=torch.as_tensor((ctx['numeric'][ix]-ctx['mean'])/ctx['scale'],dtype=torch.float32,device=device)
    return batch

@torch.inference_mode()
def evaluate_rows(model,ctx,indices,device):
    model.eval();values=[]
    for start in range(0,len(indices),8):
        with precision_context(device):logits,_,_=model(**inputs_for(ctx,indices[start:start+8],device))
        values.append(logits.float().softmax(-1).cpu().numpy())
    result=np.concatenate(values);assert np.isfinite(result).all() and np.allclose(result.sum(1),1,atol=1e-5)
    return result

def train_to_plateau(ctx,arm,seed):
    folder=CAMPAIGN/ctx['condition']/f'{arm}_seed{seed}';folder.mkdir(parents=True,exist_ok=True)
    complete=folder/'complete.json'
    if complete.exists():
        record=json.loads(complete.read_text());assert record['protocol_sha256']==ctx['protocol_sha256']
        for key,name in [('checkpoint_sha256','selected.pt'),('heldout_sha256','heldout.npz')]:assert record[key]==sha_file(folder/name)
        return record
    device=torch.device('cuda:0');seed_all(seed)
    if arm=='subspace' and ctx['basis'] is None:
        ctx['basis'],ctx['center']=initial_prompt_basis(ctx['base'],ctx['config'],ctx['frame'],ctx['tokens'],ctx['tokenizer'],ctx['splits']['fit'],device)
        np.savez_compressed(CAMPAIGN/'prompt_basis.npz',basis=ctx['basis'],center=ctx['center'],fit_ids=ctx['frame'].id.iloc[ctx['splits']['fit']].to_numpy(dtype=str))
        seed_all(seed)
    model=CommonModel(copy.deepcopy(ctx['config']),arm,ctx['base'],ctx['basis'] if arm=='subspace' else None,ctx['center'] if arm=='subspace' else None).to(device)
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    assert any(p.requires_grad for p in model.parameters())
    initial=hashlib.sha256()
    for name,p in model.named_parameters():
        if name.startswith(('backbone.','project.','classifier.')):initial.update(p.detach().cpu().numpy().tobytes())
    reference=CAMPAIGN/f'initial_shared_seed{seed}.json'
    if reference.exists():
        assert initial.hexdigest()==json.loads(reference.read_text())['initial_shared_sha256']
    else:
        save_json(reference,dict(initial_shared_sha256=initial.hexdigest(),seed=seed,head=HEAD))
    optimizer_groups=[]
    for trunk in [True,False]:
        for decay in [True,False]:
            params=[p for name,p in model.named_parameters() if p.requires_grad and name.startswith('backbone.')==trunk and (p.ndim>1)==decay]
            if params:optimizer_groups.append(dict(params=params,lr=COMMON['backbone_lr'] if trunk else COMMON['head_lr'],weight_decay=COMMON['weight_decay'] if decay else 0))
    opt=torch.optim.AdamW(optimizer_groups);base_lrs=[g['lr'] for g in opt.param_groups]
    counts=np.bincount(ctx['targets'][ctx['splits']['fit']],minlength=18)
    weights=torch.as_tensor(len(ctx['splits']['fit'])/(18*counts),dtype=torch.float32,device=device)
    if ctx['condition'].endswith('kimi2'):weights[ctx['labels'].index('kimi-k3')]*=2
    minimum=POLICY['minimum_splice_steps'] if ctx['splice'] else POLICY['minimum_steps']
    cap=POLICY['max_splice_steps'] if ctx['splice'] else POLICY['max_steps']
    state=dict(step=0,epoch=1,next_microbatch=0,rows_seen=0,best_ba=-1.,best_ce=1e9,best_step=0,
               plateau=dict(anchor=-1.,bad=0,reductions=0),elapsed_seconds=0.,history=[],stop_reason=None,
               gradient_audited=False,loss_sum=0.,loss_rows=0)
    resume=folder/'resume.pt'
    if resume.exists():
        ck=torch.load(resume,map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==ctx['protocol_sha256'] and ck['initial_sha256']==initial.hexdigest()
        model.load_state_dict(ck['model']);opt.load_state_dict(ck['optimizer']);state=ck['progress'];set_rng(ck['rng']);del ck
    else:seed_all(seed)
    prior=state['elapsed_seconds'];started=time.monotonic()
    def save_resume():
        state['elapsed_seconds']=prior+time.monotonic()-started
        atomic_torch(resume,dict(model={k:v.detach().cpu() for k,v in model.state_dict().items()},optimizer=opt.state_dict(),
            progress=state,rng=state_rng(),protocol_sha256=ctx['protocol_sha256'],initial_sha256=initial.hexdigest()))
    def progress():
        save_json(CAMPAIGN/'state.json',dict(status='training',condition=ctx['condition'],arm=arm,seed=seed,
            step=state['step'],best_development_ba=state['best_ba'],plateau=state['plateau'],
            completed=len(list(CAMPAIGN.glob('*/*/complete.json'))),total=len(FT_ARMS),pid=os.getpid(),
            updated_utc=dt.datetime.now(dt.timezone.utc).isoformat(),maximum_steps=cap))
    environment=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,transformers=importlib.metadata.version('transformers'),
        python=platform.python_version(),precision='bf16' if torch.cuda.is_bf16_supported() else 'fp32',host='kaggle' if IS_KAGGLE else 'local')
    save_json(folder/'environment.json',environment)
    while state['step']<cap and state['stop_reason'] is None:
        batches=batches_for(ctx,seed,state['epoch'])
        start=state['next_microbatch'];assert start%4==0 or start==len(batches)
        for first in range(start,len(batches),4):
            if state['step']>=cap:break
            model.train();opt.zero_grad(set_to_none=True)
            block=batches[first:first+4];rows=sum(map(len,block));factor=min(1.,(state['step']+1)/POLICY['warmup_steps'])*POLICY['lr_reduction_factor']**state['plateau']['reductions']
            for group,lr in zip(opt.param_groups,base_lrs):group['lr']=lr*factor
            for ix in block:
                yy=torch.as_tensor(ctx['targets'][ix],device=device);gg=torch.as_tensor(ctx['groups'][ix],device=device)
                with precision_context(device):
                    logits,z,memory=model(**inputs_for(ctx,ix,device))
                    loss=F.cross_entropy(logits,yy,weight=weights,label_smoothing=COMMON['label_smoothing'])
                    if arm=='triplet':loss=loss+COMMON['triplet_weight']*triplet_loss(z,yy,gg)
                    if arm=='memory':loss=loss+COMMON['memory_weight']*F.cross_entropy(memory,yy,weight=weights)
                if not torch.isfinite(loss):raise FloatingPointError('Nonfinite loss')
                (loss*len(ix)/rows).backward();state['loss_sum']+=float(loss.detach())*len(ix);state['loss_rows']+=len(ix)
            norm=nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            watched=None
            if not state['gradient_audited']:
                assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
                matrices=[(n,p) for n,p in model.named_parameters() if p.requires_grad and n.startswith('backbone.') and p.ndim>1]
                if not matrices:matrices=[(n,p) for n,p in model.named_parameters() if p.requires_grad and p.ndim>1]
                watched=[matrices[0],matrices[len(matrices)//2],matrices[-1]]
                audit_indices={n:p.grad.detach().flatten().abs().topk(min(4096,p.numel())).indices for n,p in watched}
                assert all(p.grad.detach().flatten()[audit_indices[n]].abs().max()>0 for n,p in watched)
                before={n:p.detach().flatten()[audit_indices[n]].float().cpu().clone() for n,p in watched}
            opt.step();opt.zero_grad(set_to_none=True)
            if watched:
                changes={n:float((p.detach().flatten()[audit_indices[n]].float().cpu()-before[n]).abs().max()) for n,p in watched}
                assert all(v>0 for v in changes.values())
                save_json(folder/'gradient_audit.json',dict(trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                    initial_shared_sha256=initial.hexdigest(),gradient_norm=float(norm),watched_parameter_changes=changes));state['gradient_audited']=True
            state['step']+=1;state['rows_seen']+=rows;state['next_microbatch']=first+len(block)
            evaluate=state['step']%POLICY['every_steps']==0 or state['step']==cap
            if evaluate:
                p=evaluate_rows(model,ctx,ctx['splits']['dev'],device);y=ctx['targets'][ctx['splits']['dev']]
                ba=float(balanced_accuracy_score(y,p.argmax(1)));ce=float(-np.log(p[np.arange(len(y)),y].clip(1e-8)).mean())
                if ba>state['best_ba']+1e-12 or (abs(ba-state['best_ba'])<=1e-12 and ce<state['best_ce']):
                    state.update(best_ba=ba,best_ce=ce,best_step=state['step'])
                    atomic_torch(folder/'selected.pt',dict(state={k:v.detach().cpu() for k,v in model.state_dict().items()},arm=arm,seed=seed,
                        step=state['step'],labels=ctx['labels'],config=ctx['config'].to_dict(),mean=ctx['mean'],scale=ctx['scale'],
                        basis=model.basis.cpu().numpy(),center=model.center.cpu().numpy(),protocol_sha256=ctx['protocol_sha256']))
                    np.savez_compressed(folder/'development.npz',probabilities=p,ids=ctx['frame'].id.iloc[ctx['splits']['dev']].to_numpy(dtype=str),targets=y)
                state['plateau'],action=plateau_update(state['plateau'],ba,state['step'],minimum)
                if action=='development_plateau':state['stop_reason']=action
                row=dict(step=state['step'],epoch=state['epoch'],dev_ba=ba,dev_accuracy=float((p.argmax(1)==y).mean()),dev_ce=ce,
                    train_loss=state['loss_sum']/state['loss_rows'],lr=opt.param_groups[0]['lr'],action=action,
                    elapsed_seconds=prior+time.monotonic()-started)
                state['history'].append(row);state['loss_sum']=0.;state['loss_rows']=0
                save_json(folder/'history.json',state['history']);print(json.dumps(dict(condition=ctx['condition'],arm=arm,seed=seed,**row)),flush=True)
            if state['step']%20==0 or evaluate:progress()
            if evaluate or state['step']%POLICY['checkpoint_every_steps']==0:save_resume()
            if state['stop_reason']:break
        if state['next_microbatch']>=len(batches):state['epoch']+=1;state['next_microbatch']=0
    if state['stop_reason'] is None:state['stop_reason']='max_budget_not_converged'
    save_resume()
    chosen=torch.load(folder/'selected.pt',map_location='cpu',weights_only=False);model.load_state_dict(chosen['state'])
    held=evaluate_rows(model,ctx,ctx['splits']['holdout'],device);y=ctx['targets'][ctx['splits']['holdout']]
    np.savez_compressed(folder/'heldout.npz',probabilities=held,ids=ctx['frame'].id.iloc[ctx['splits']['holdout']].to_numpy(dtype=str),targets=y,labels=np.asarray(ctx['labels']))
    record=dict(condition=ctx['condition'],arm=arm,seed=seed,accuracy=float((held.argmax(1)==y).mean()),
        balanced_accuracy=float(balanced_accuracy_score(y,held.argmax(1))),correct=int((held.argmax(1)==y).sum()),rows=len(y),
        best_development_ba=state['best_ba'],selected_step=state['best_step'],optimizer_steps=state['step'],
        stop_reason=state['stop_reason'],rows_seen=state['rows_seen'],elapsed_seconds=prior+time.monotonic()-started,
        environment=environment,protocol_sha256=ctx['protocol_sha256'],checkpoint_sha256=sha_file(folder/'selected.pt'),
        heldout_sha256=sha_file(folder/'heldout.npz'),scope='Historical original holdout; exploratory; checkpoint selected only on development')
    save_json(complete,record)
    # Keep chosen weights for every fit; full optimizer state is retained for incomplete/capped runs.
    if state['stop_reason']=='development_plateau':resume.unlink()
    del model,opt,chosen;gc.collect();torch.cuda.empty_cache()
    print('COMPLETE',json.dumps(record),flush=True);return record

def notebook_run(jobs):
    CAMPAIGN.mkdir(parents=True,exist_ok=True)
    lock=(CAMPAIGN/'training.lock').open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    torch.set_num_threads(2)
    active=None;ctx=None
    for job in jobs:
        if active!=job['condition']:
            ctx=setup_context(job['condition']);active=job['condition']
        train_to_plateau(ctx,job['arm'],job['seed'])
    save_json(CAMPAIGN/'state.json',dict(status='assigned_jobs_complete',assigned_jobs=jobs,updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))

def show_convergence_results():
    rows=[json.loads(p.read_text()) for p in sorted(CAMPAIGN.glob('*/*/complete.json'))]
    if not rows:
        print('Todavía no hay ajustes completos. Consultar state.json para el progreso real.');return
    table=pd.DataFrame(rows)
    display(table[['condition','arm','seed','accuracy','balanced_accuracy','best_development_ba','selected_step','optimizer_steps','stop_reason']].style.format({'accuracy':'{:.2%}','balanced_accuracy':'{:.2%}','best_development_ba':'{:.2%}'}).hide(axis='index'))
    table.to_csv(CAMPAIGN/'scores_per_seed.csv',index=False)
    summary=table.groupby(['condition','arm']).agg(seeds=('seed','nunique'),accuracy=('accuracy','mean'),balanced_accuracy=('balanced_accuracy','mean'),steps=('optimizer_steps','mean')).reset_index()
    controls=summary[summary.arm.eq('control')][['condition','accuracy','balanced_accuracy']].rename(columns={'accuracy':'base_accuracy','balanced_accuracy':'base_ba'})
    summary=summary.merge(controls,on='condition',how='left');summary['delta_accuracy_pp']=100*(summary.accuracy-summary.base_accuracy)
    summary.to_csv(CAMPAIGN/'summary.csv',index=False)
    display(summary.style.format({'accuracy':'{:.2%}','balanced_accuracy':'{:.2%}','base_accuracy':'{:.2%}','base_ba':'{:.2%}','delta_accuracy_pp':'{:+.2f}'}).hide(axis='index'))
    print('Las medias parciales no son resultados finales de tres semillas; los modelos de presupuesto fijo se conservan aparte.')
