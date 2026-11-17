"""Hierarchical syntax on top of the identical POS model; notebook-embedded."""
CAMPAIGN_ID='syntax_labels_v1'
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True,exist_ok=True)
BASE_SETUP=setup_context
BASE_INPUTS=inputs_for
POS_BASELINE=ROOT/'outputs/pos_labels_v1/pos_labels/text_pos_seed44'
TEXT_BASELINE=ROOT/'outputs/ideas_convergence_v1/originals/control_seed44'


def setup_syntax_context():
    ctx=BASE_SETUP('originals')
    features=CAMPAIGN/'features'
    manifest=json.loads((features/'manifest.json').read_text())
    assert manifest['rows']==len(ctx['frame'])==2699
    assert manifest['identity']['source_sha256']==sha_file(ROOT/'data/train.csv')
    for name,digest in manifest['files_sha256'].items():assert sha_file(features/name)==digest
    pos_dir=ROOT/'outputs/pos_labels_v1/features'
    pos_manifest=json.loads((pos_dir/'manifest.json').read_text())
    assert sha_file(pos_dir/'pos_ids.npy')==pos_manifest['pos_ids_sha256']
    assert pos_manifest['original_train_sha256']==sha_file(ROOT/'data/train.csv')
    ctx['pos_ids']=np.load(pos_dir/'pos_ids.npy',allow_pickle=False)
    ctx['syntax_real']=np.load(features/'syntax_ids.npy',allow_pickle=False)
    ctx['syntax_shuffled']=np.load(features/'shuffled_ids.npy',allow_pickle=False)
    assert ctx['syntax_real'].shape==ctx['syntax_shuffled'].shape==(2699,384,4)
    global POS_VOCAB_SIZE,SYNTAX_VOCAB_SIZE
    POS_VOCAB_SIZE=len(pos_manifest['vocabulary']);SYNTAX_VOCAB_SIZE=manifest['vocabulary_size']
    baseline_protocol=json.loads((POS_BASELINE.parent/'protocol.json').read_text())
    protocol=json.loads((CAMPAIGN/'originals/protocol.json').read_text())
    for key in ['common','policy','partitions','labels','source_hashes']:
        assert protocol[key]==baseline_protocol[key],key
    protocol.update(condition='syntax_labels',syntax_feature_manifest_sha256=sha_file(features/'manifest.json'),
        pos_feature_manifest_sha256=sha_file(pos_dir/'manifest.json'),
        pos_control_complete_sha256=sha_file(POS_BASELINE/'complete.json'),
        extension_sha256=SYNTAX_EXTENSION_SHA256,pos_model_source_sha256=POS_MODEL_SHA256,
        levels=4,syntax_vocabulary_size=SYNTAX_VOCAB_SIZE,initial_alpha=.1,
        fusion='lexical + POS + alpha * mean of level-specific (constituent label, BIES boundary) embeddings',
        arms=['syntax','syntax_shuffled'],seed=44,automatic_extra_seeds=False,
        primary_comparison='syntax vs text_pos',capacity_control='syntax vs syntax_shuffled',
        additional_comparison='both syntax arms vs original text',
        limitations=['Four ancestors summarize but do not uniquely encode a tree.',
                    'Rule-based sentence splitting; parser predictions may be wrong.',
                    'Shuffling preserves complete path multiset per sentence at word level, not subtoken frequency.',
                    'Historical holdout, exploratory single seed, no multiple-comparison correction.'])
    ctx['condition']='syntax_labels';ctx['syntax_mode']='syntax'
    p=CAMPAIGN/'syntax_labels/protocol.json'
    if p.exists():assert json.loads(p.read_text())==protocol,'Changed protocol'
    else:save_json(p,protocol)
    ctx['protocol_sha256']=sha_file(p)
    return ctx


class SyntaxModel(PosModel):
    def __init__(self,config,arm,base_path=None,basis=None,center=None):
        # All shared weights including POS are initialized before new modules.
        super().__init__(config,'text_pos',base_path,basis,center)
        self.arm=arm
        assert arm in ['syntax','syntax_shuffled']
        self.syntax_embeddings=nn.ModuleList([nn.Embedding(SYNTAX_VOCAB_SIZE,config.hidden_size,padding_idx=0) for _ in range(4)])
        for embedding in self.syntax_embeddings:
            nn.init.normal_(embedding.weight,mean=0.,std=.02)
            with torch.no_grad():embedding.weight[0].zero_()
        self.syntax_alpha=nn.Parameter(torch.tensor(.1))

    def syntax_vector(self,syntax_ids):
        total=sum(embedding(syntax_ids[:,:,k]) for k,embedding in enumerate(self.syntax_embeddings))
        count=(syntax_ids>0).sum(-1,keepdim=True).clamp_min(1)
        return total/count

    def forward(self,input_ids,attention_mask,numeric,pos_ids,syntax_ids):
        embeddings=self.backbone.get_input_embeddings()(input_ids)+self.pos_embeddings(pos_ids)
        embeddings=embeddings+self.syntax_alpha*self.syntax_vector(syntax_ids)
        h=self.backbone(inputs_embeds=embeddings,attention_mask=attention_mask).last_hidden_state
        x=self.project(h);mask=attention_mask.bool()
        pooled=(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return self.classifier(pooled),F.normalize(pooled,dim=-1),None


CommonModel=SyntaxModel


def inputs_for(ctx,ix,device):
    batch=BASE_INPUTS(ctx,ix,device);length=batch['input_ids'].shape[1]
    batch['pos_ids']=torch.as_tensor(ctx['pos_ids'][ix,:length],dtype=torch.long,device=device)
    source=ctx['syntax_real'] if ctx['syntax_mode']=='syntax' else ctx['syntax_shuffled']
    batch['syntax_ids']=torch.as_tensor(source[ix,:length],dtype=torch.long,device=device)
    assert not batch['syntax_ids'][batch['attention_mask']==0].any()
    assert not batch['pos_ids'][batch['attention_mask']==0].any()
    return batch


def shared_hash(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if not name.startswith(('syntax_embeddings.','syntax_alpha')):h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def preflight_syntax(ctx):
    torch.set_num_threads(2);test_syntax_encoding()
    device=torch.device('cuda:0')
    environment=dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
        transformers=importlib.metadata.version('transformers'),python=platform.python_version(),
        precision='bf16' if torch.cuda.is_bf16_supported() else 'fp32',host='local')
    for folder in [POS_BASELINE,TEXT_BASELINE]:
        record=json.loads((folder/'complete.json').read_text())
        assert record['stop_reason']=='development_plateau','Baseline did not converge'
        assert environment==record['environment']
        assert sha_file(folder/'heldout.npz')==record['heldout_sha256']
        assert sha_file(folder/'selected.pt')==record['checkpoint_sha256']
    seed_all(44);reference=PosModel(copy.deepcopy(ctx['config']),'text_pos',ctx['base']).to(device).eval()
    reference_hash=shared_hash(reference)
    ix=np.asarray(ctx['splits']['fit'][:2]);batch=inputs_for(ctx,ix,device)
    no_syntax={k:v for k,v in batch.items() if k!='syntax_ids'}
    with torch.no_grad():expected=reference(**no_syntax)[0]
    del reference;gc.collect();torch.cuda.empty_cache()
    seed_all(44);model=SyntaxModel(copy.deepcopy(ctx['config']),'syntax',ctx['base']).to(device).eval()
    assert shared_hash(model)==reference_hash
    with torch.no_grad():
        null=dict(batch,syntax_ids=torch.zeros_like(batch['syntax_ids']))
        assert torch.allclose(model(**null)[0],expected,atol=1e-6,rtol=1e-5)
        actual=model(**batch)[0]
        assert not torch.allclose(actual,expected,atol=1e-7,rtol=1e-6)
        padded=dict(batch)
        for key in ['input_ids','attention_mask','pos_ids']:
            padded[key]=F.pad(batch[key],(0,8),value=ctx['tokenizer'].pad_token_id if key=='input_ids' else 0)
        padded['syntax_ids']=F.pad(batch['syntax_ids'],(0,0,0,8))
        assert torch.allclose(model(**padded)[0],actual,atol=2e-5,rtol=2e-4)
        # Swapping levels must change representations even for the same labels.
        probe=torch.zeros((1,1,4),dtype=torch.long,device=device);probe[:,:,0]=1
        other=probe.roll(1,-1)
        assert not torch.equal(model.syntax_vector(probe),model.syntax_vector(other))
    model.train();model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    audits={}
    for arm in ['syntax','syntax_shuffled']:
        ctx['syntax_mode']=arm;model.zero_grad(set_to_none=True)
        batch=inputs_for(ctx,ix,device)
        with precision_context(device):
            loss=F.cross_entropy(model(**batch)[0],torch.as_tensor(ctx['targets'][ix],device=device))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.syntax_alpha.grad.abs()>0
        assert all(e.weight.grad.abs().max()>0 for e in model.syntax_embeddings)
        audits[arm]=dict(loss=float(loss.detach()),alpha_gradient=float(model.syntax_alpha.grad))
    record=dict(status='passed',environment=environment,shared_pos_initial_sha256=reference_hash,
        null_syntax_matches_pos=True,padding_invariance=True,level_order_distinguished=True,
        gradients=audits,partitions={k:len(v) for k,v in ctx['splits'].items()},
        updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save_json(CAMPAIGN/'preflight.json',record);print('PREFLIGHT',json.dumps(record),flush=True)
    del model;gc.collect();torch.cuda.empty_cache()


def pair_comparison(ctx,variant_folder,control_folder,label):
    a=json.loads((control_folder/'complete.json').read_text());b=json.loads((variant_folder/'complete.json').read_text())
    assert a['environment']==b['environment']
    for f,r in [(control_folder,a),(variant_folder,b)]:
        assert sha_file(f/'heldout.npz')==r['heldout_sha256']
        assert sha_file(f/'selected.pt')==r['checkpoint_sha256']
    c=np.load(control_folder/'heldout.npz',allow_pickle=False);v=np.load(variant_folder/'heldout.npz',allow_pickle=False)
    for key in ['ids','targets','labels']:assert np.array_equal(c[key],v[key])
    groups=ctx['frame'].set_index('id').loc[c['ids'],'prompt_id'].to_numpy()
    assert all(np.array_equal(np.sort(c['targets'][groups==g]),np.arange(18)) for g in set(groups))
    c0=c['probabilities'].argmax(1)==c['targets'];c1=v['probabilities'].argmax(1)==v['targets']
    deltas=np.asarray([(c1[groups==g].astype(float)-c0[groups==g]).mean() for g in sorted(set(groups))])
    rng=np.random.RandomState(20261113);boot=deltas[rng.randint(len(deltas),size=(5000,len(deltas)))].mean(1)*100
    interval=np.quantile(boot,[.025,.975]).tolist();gain=100*(b['accuracy']-a['accuracy'])
    record=dict(comparison=label,seed=44,control_accuracy=a['accuracy'],variant_accuracy=b['accuracy'],
        control_balanced_accuracy=a['balanced_accuracy'],variant_balanced_accuracy=b['balanced_accuracy'],
        delta_accuracy_pp=gain,delta_balanced_accuracy_pp=100*(b['balanced_accuracy']-a['balanced_accuracy']),
        paired_prompt_95_interval_pp=interval,interval_includes_zero=interval[0]<=0<=interval[1],
        variant_stop_reason=b['stop_reason'],control_stop_reason=a['stop_reason'],
        corrected_errors=int((c1&~c0).sum()),introduced_errors=int((c0&~c1).sum()),
        next_seed_eligible=b['stop_reason']==a['stop_reason']=='development_plateau' and gain>=1.-1e-10,
        control_result=str((control_folder/'complete.json').relative_to(ROOT)),
        variant_result=str((variant_folder/'complete.json').relative_to(ROOT)),
        scope='Single seed, historical holdout, exploratory; no ensemble/leaderboard improvement claimed')
    return record


def refresh_syntax_results(ctx):
    results=[]
    for arm in ['syntax','syntax_shuffled']:
        folder=CAMPAIGN/'syntax_labels'/f'{arm}_seed44'
        if not (folder/'complete.json').exists():continue
        for name,control in [('pos',POS_BASELINE),('text',TEXT_BASELINE)]:
            r=pair_comparison(ctx,folder,control,f'{arm}_vs_{name}')
            save_json(folder/f'comparison_vs_{name}.json',r);results.append(r)
    true=CAMPAIGN/'syntax_labels/syntax_seed44';shuffled=CAMPAIGN/'syntax_labels/syntax_shuffled_seed44'
    if (true/'complete.json').exists() and (shuffled/'complete.json').exists():
        results.append(pair_comparison(ctx,true,shuffled,'syntax_vs_shuffled'))
    save_json(CAMPAIGN/'comparisons.json',results)
    if results:pd.DataFrame(results).to_csv(CAMPAIGN/'all_comparisons.csv',index=False)
    summary=[]
    for label,folder in [('Texto',TEXT_BASELINE),('Texto + POS',POS_BASELINE),
                         ('Texto + POS + sintaxis',true),('Texto + POS + sintaxis desordenada',shuffled)]:
        if not (folder/'complete.json').exists():continue
        x=json.loads((folder/'complete.json').read_text())
        summary.append(dict(variant=label,accuracy=x['accuracy'],balanced_accuracy=x['balanced_accuracy'],
            stop_reason=x['stop_reason'],optimizer_steps=x['optimizer_steps']))
    pd.DataFrame(summary).to_csv(CAMPAIGN/'summary_all.csv',index=False)
    base=summary[0]['accuracy'];pd.DataFrame([r for r in summary if r['accuracy']>=base-1e-10]).to_csv(CAMPAIGN/'sin_empeoramientos.csv',index=False)
    report=dict(status='complete' if len(results)==5 else 'running',results=results,summary=summary,
        new_fits=2,seed=44,automatic_extra_seeds=False,
        notebook='notebooks/convergencia/sintaxis_jerarquica.ipynb',
        updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save_json(ROOT/'reports/syntax_labels_execution_20261113.json',report)
    return report


def run_syntax(ctx):
    for arm in ['syntax','syntax_shuffled']:
        ctx['syntax_mode']=arm
        train_to_plateau(ctx,arm,44)
        selected=torch.load(CAMPAIGN/'syntax_labels'/f'{arm}_seed44/selected.pt',map_location='cpu',weights_only=False)
        save_json(CAMPAIGN/'syntax_labels'/f'{arm}_seed44/syntax_audit.json',
            dict(selected_alpha=float(selected['state']['syntax_alpha']),
                 embedding_norms=[float(selected['state'][f'syntax_embeddings.{k}.weight'].norm()) for k in range(4)]))
        del selected
        refresh_syntax_results(ctx)
    save_json(CAMPAIGN/'state.json',dict(status='complete',updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
