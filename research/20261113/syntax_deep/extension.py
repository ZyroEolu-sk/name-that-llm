"""New head requested by the user; all matched controls are retrained."""
CAMPAIGN_ID='syntax_deep_v2'
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True,exist_ok=True)
COMMON['dropout']=.25
BASE_SETUP=setup_context
BASE_INPUTS=inputs_for
ARMS=['syntax','pos_control','text_control','syntax_shuffled']
HEAD=dict(widths=[768,384,192,96,18],dropout=.25,
    order='per-token Linear768-384, LayerNorm, GELU, dropout; masked mean; Linear384-192, LayerNorm, GELU, dropout; Linear192-96, LayerNorm, GELU, dropout; Linear96-18')
TEXT_HISTORICAL=ROOT/'outputs/ideas_convergence_v1/originals/control_seed44'


def setup_deep_context():
    ctx=BASE_SETUP('originals')
    features=ROOT/'outputs/syntax_labels_v1/features'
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
    protocol=json.loads((CAMPAIGN/'originals/protocol.json').read_text())
    old=json.loads((TEXT_HISTORICAL.parent/'protocol.json').read_text())
    for key in ['policy','partitions','labels','source_hashes']:assert protocol[key]==old[key],key
    protocol.update(condition='deep_head',head=HEAD,arm_order=ARMS,seed=44,
        syntax_manifest_sha256=sha_file(features/'manifest.json'),pos_manifest_sha256=sha_file(pos_dir/'manifest.json'),
        extension_sha256=DEEP_EXTENSION_SHA256,initial_alpha=.1,levels=4,
        primary_comparison='syntax vs pos_control, both deep head',secondary_comparison='syntax vs text_control, both deep head',
        capacity_control='syntax vs syntax_shuffled, identical deep architecture',
        historical_comparison='Different heads: total recipe difference only, not isolated syntax effect',
        automatic_extra_seeds=False,minimum_repeat_gain_accuracy_pp=1.,
        reason='User stopped previous POS experiment, requested more decreasing FC layers, dropout increase and syntax first')
    ctx['condition']='deep_head';ctx['mode']='syntax'
    path=CAMPAIGN/'deep_head/protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol,'Protocol changed'
    else:save_json(path,protocol)
    ctx['protocol_sha256']=sha_file(path)
    return ctx


class DeepModel(nn.Module):
    def __init__(self,config,arm,base_path=None,basis=None,center=None):
        super().__init__();self.arm=arm;assert arm in ARMS
        config.reference_compile=False
        self.backbone=AutoModel.from_pretrained(base_path,config=config,attn_implementation='sdpa',local_files_only=True)
        self.project=nn.Sequential(nn.Linear(config.hidden_size,384),nn.LayerNorm(384),nn.GELU(),nn.Dropout(.25))
        self.classifier=nn.Sequential(nn.Linear(384,192),nn.LayerNorm(192),nn.GELU(),nn.Dropout(.25),
            nn.Linear(192,96),nn.LayerNorm(96),nn.GELU(),nn.Dropout(.25),nn.Linear(96,18))
        self.register_buffer('basis',torch.zeros(0,config.hidden_size))
        self.register_buffer('center',torch.zeros(config.hidden_size))
        # Shared trunk and head are initialized first, then POS, then syntax.
        if arm!='text_control':
            self.pos_embeddings=nn.Embedding(POS_VOCAB_SIZE,config.hidden_size,padding_idx=0)
            nn.init.normal_(self.pos_embeddings.weight,mean=0.,std=.02)
            with torch.no_grad():self.pos_embeddings.weight[0].zero_()
        if arm in ['syntax','syntax_shuffled']:
            self.syntax_embeddings=nn.ModuleList([nn.Embedding(SYNTAX_VOCAB_SIZE,config.hidden_size,padding_idx=0) for _ in range(4)])
            for e in self.syntax_embeddings:
                nn.init.normal_(e.weight,mean=0.,std=.02)
                with torch.no_grad():e.weight[0].zero_()
            self.syntax_alpha=nn.Parameter(torch.tensor(.1))

    def syntax_vector(self,ids):
        return sum(e(ids[:,:,k]) for k,e in enumerate(self.syntax_embeddings))/(ids>0).sum(-1,keepdim=True).clamp_min(1)

    def forward(self,input_ids,attention_mask,numeric,pos_ids,syntax_ids):
        embeddings=self.backbone.get_input_embeddings()(input_ids)
        if self.arm!='text_control':embeddings=embeddings+self.pos_embeddings(pos_ids)
        if self.arm in ['syntax','syntax_shuffled']:embeddings=embeddings+self.syntax_alpha*self.syntax_vector(syntax_ids)
        h=self.backbone(inputs_embeds=embeddings,attention_mask=attention_mask).last_hidden_state
        x=self.project(h);mask=attention_mask.bool()
        pooled=(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return self.classifier(pooled),F.normalize(pooled,dim=-1),None


CommonModel=DeepModel


def inputs_for(ctx,ix,device):
    batch=BASE_INPUTS(ctx,ix,device);length=batch['input_ids'].shape[1]
    batch['pos_ids']=torch.as_tensor(ctx['pos_ids'][ix,:length],dtype=torch.long,device=device)
    source=ctx['syntax_shuffled'] if ctx['mode']=='syntax_shuffled' else ctx['syntax_real']
    batch['syntax_ids']=torch.as_tensor(source[ix,:length],dtype=torch.long,device=device)
    assert not batch['pos_ids'][batch['attention_mask']==0].any()
    assert not batch['syntax_ids'][batch['attention_mask']==0].any()
    return batch


def initial_hash(model,include_pos=False):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if name.startswith(('backbone.','project.','classifier.')) or (include_pos and name.startswith('pos_embeddings.')):
            h.update(p.detach().cpu().numpy().tobytes())
    return h.hexdigest()


def preflight_deep(ctx):
    torch.set_num_threads(2);device=torch.device('cuda:0')
    ix=np.asarray(ctx['splits']['fit'][:2]);batch=inputs_for(ctx,ix,device)
    hashes={};pos_hashes={};audits={};null_output=None;pos_output=None
    for arm in ['text_control','pos_control','syntax','syntax_shuffled']:
        seed_all(44);model=DeepModel(copy.deepcopy(ctx['config']),arm,ctx['base']).to(device).eval()
        hashes[arm]=initial_hash(model)
        if arm!='text_control':pos_hashes[arm]=initial_hash(model,True)
        with torch.no_grad():
            all_zero=dict(batch,pos_ids=torch.zeros_like(batch['pos_ids']),syntax_ids=torch.zeros_like(batch['syntax_ids']))
            output=model(**all_zero)[0]
            if null_output is None:null_output=output.detach().clone()
            else:assert torch.allclose(output,null_output,atol=1e-6,rtol=1e-5)
            pos_only=dict(batch,syntax_ids=torch.zeros_like(batch['syntax_ids']))
            if arm=='pos_control':pos_output=model(**pos_only)[0].detach().clone()
            if arm in ['syntax','syntax_shuffled']:
                assert torch.allclose(model(**pos_only)[0],pos_output,atol=1e-6,rtol=1e-5)
                z=torch.zeros((1,1,4),dtype=torch.long,device=device);z[:,:,0]=1
                assert not torch.equal(model.syntax_vector(z),model.syntax_vector(z.roll(1,-1)))
            actual=model(**batch)[0]
            padded=dict(batch)
            for key in ['input_ids','attention_mask','pos_ids']:
                padded[key]=F.pad(batch[key],(0,8),value=ctx['tokenizer'].pad_token_id if key=='input_ids' else 0)
            padded['syntax_ids']=F.pad(batch['syntax_ids'],(0,0,0,8))
            assert torch.allclose(actual,model(**padded)[0],atol=2e-5,rtol=2e-4)
        assert [m.p for m in model.modules() if isinstance(m,nn.Dropout) and m.p==.25].count(.25)>=3
        model.train();model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
        ctx['mode']=arm;train_batch=inputs_for(ctx,ix,device)
        with precision_context(device):loss=F.cross_entropy(model(**train_batch)[0],torch.as_tensor(ctx['targets'][ix],device=device))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if arm in ['syntax','syntax_shuffled']:
            assert model.syntax_alpha.grad.abs()>0
            assert all(e.weight.grad.abs().max()>0 for e in model.syntax_embeddings)
        audits[arm]=dict(loss=float(loss.detach()),trainable_parameters=sum(p.numel() for p in model.parameters()))
        del model;gc.collect();torch.cuda.empty_cache()
    assert len(set(hashes.values()))==1 and len(set(pos_hashes.values()))==1
    record=dict(status='passed',head=HEAD,initial_shared_sha256=hashes,initial_with_pos_sha256=pos_hashes,
        null_features_match_controls=True,padding_invariance=True,level_order_distinguished=True,
        gradients=audits,partitions={k:len(v) for k,v in ctx['splits'].items()},
        gpu=torch.cuda.get_device_name(0),updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save_json(CAMPAIGN/'preflight.json',record);print('PREFLIGHT',json.dumps(record),flush=True)


def refresh_deep_results(ctx):
    folders={a:CAMPAIGN/'deep_head'/f'{a}_seed44' for a in ARMS}
    summary=[]
    for arm,folder in folders.items():
        if not (folder/'complete.json').exists():continue
        x=json.loads((folder/'complete.json').read_text())
        summary.append(dict(arm=arm,accuracy=x['accuracy'],balanced_accuracy=x['balanced_accuracy'],
            stop_reason=x['stop_reason'],optimizer_steps=x['optimizer_steps'],selected_step=x['selected_step']))
    comparisons=[]
    for variant,control in [('syntax','pos_control'),('syntax','text_control'),('pos_control','text_control'),
                             ('syntax_shuffled','text_control'),('syntax','syntax_shuffled')]:
        if all((folders[a]/'complete.json').exists() for a in [variant,control]):
            comparisons.append(pair_comparison(ctx,folders[variant],folders[control],f'{variant}_vs_{control}'))
    # The historical comparison changes the head as well: explicitly separate it.
    historical=[]
    for row in summary:
        value=pair_comparison(ctx,folders[row['arm']],TEXT_HISTORICAL,f"{row['arm']}_vs_historical_text")
        value['scope']='Different classifier heads; total recipe difference, not an isolated POS or syntax effect'
        historical.append(value)
    report=dict(status='complete' if len(summary)==4 else 'running',head=HEAD,summary=summary,
        matched_comparisons=comparisons,historical_comparisons=historical,seed=44,new_fits=4,
        automatic_extra_seeds=False,updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save_json(CAMPAIGN/'results.json',report);save_json(ROOT/'reports/syntax_deep_execution_20261113.json',report)
    pd.DataFrame(summary).to_csv(CAMPAIGN/'summary_all.csv',index=False)
    if comparisons:pd.DataFrame(comparisons).to_csv(CAMPAIGN/'matched_comparisons.csv',index=False)
    controls=[x for x in summary if x['arm']=='text_control']
    if controls:
        pd.DataFrame([x for x in summary if x['accuracy']>=controls[0]['accuracy']-1e-10]).to_csv(CAMPAIGN/'sin_empeoramientos.csv',index=False)
    return report


def run_deep(ctx):
    for arm in ARMS:
        ctx['mode']=arm;train_to_plateau(ctx,arm,44)
        refresh_deep_results(ctx)
    save_json(CAMPAIGN/'state.json',dict(status='complete',updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
