"""Matched ModernBERT loss and learned channel-moment ablations."""
CAMPAIGN_ID='remaining_focal_gram_v1'
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True,exist_ok=True)
ARMS=['ce_smooth','ce','focal1','focal2','capacity32','diagonal32','gram32','covariance32',
      'capacity64','diagonal64','gram64','covariance64']
SUITE_SPEC=dict(seed=44,arms=ARMS,projection_widths=[32,64],branch_scale=.25,
    mean_control='Historical per-token projection then masked mean and linear head',
    mask='attention mask including tokenizer specials, same for every arm',
    capacity_control='Outer product of the projected token MEAN; exact same parameters as full Gram, no token covariance',
    diagonal_control='Only diagonal token second moments; zero off-diagonals, same branch width and parameters',
    focal='hard-label categorical focal; alpha uses same fit-only class weights as CE; gamma 1 or 2',
    gram_loss='CE smoothing .05, matching ce_smooth',
    holdout='Evaluate all arms only after checkpoint selections sealed; exploratory reused historical reserve')
HEAD=dict(common=[768,128,18],moment_hidden=128,branch_scale=.25)
ORIGINAL_COMMON_MODEL=CommonModel


def focal_loss(logits,y,weights,gamma):
    ce=F.cross_entropy(logits.float(),y,reduction='none')
    w=weights[y] if weights is not None else torch.ones_like(ce)
    return (w*(1-torch.exp(-ce)).pow(gamma)*ce).sum()/w.sum()


def suite_loss(model,logits,y,weights):
    if model.variant.startswith('focal'):
        return focal_loss(logits,y,weights,int(model.variant[-1]))
    return F.cross_entropy(logits,y,weight=weights,label_smoothing=0. if model.variant=='ce' else .05)


def moment_features(z,mask,kind):
    z=z.float();m=mask.to(z.dtype).unsqueeze(-1);n=m.sum(1).clamp_min(1)
    mean=(z*m).sum(1)/n
    if kind=='capacity':g=mean[:,:,None]*mean[:,None,:]
    else:
        centered=z-mean[:,None,:] if kind=='covariance' else z
        g=torch.bmm((centered*m).transpose(1,2),centered)/n.unsqueeze(-1)
        if kind=='diagonal':g=torch.diag_embed(g.diagonal(dim1=-2,dim2=-1))
    indices=torch.triu_indices(z.shape[-1],z.shape[-1],device=z.device)
    return g[:,indices[0],indices[1]]


class MomentModel(ORIGINAL_COMMON_MODEL):
    def __init__(self,config,arm,base_path=None,basis=None,center=None):
        super().__init__(config,'control',base_path,basis,center)
        self.variant=arm;self.arm=arm
        self.width=32 if arm.endswith('32') else 64 if arm.endswith('64') else 0
        if self.width:
            self.moment_project=nn.Linear(config.hidden_size,self.width,bias=False)
            size=self.width*(self.width+1)//2
            self.moment_head=nn.Sequential(nn.LayerNorm(size),nn.Linear(size+128,128),nn.GELU(),nn.Dropout(COMMON['dropout']),nn.Linear(128,18))

    def forward(self,input_ids,attention_mask,numeric):
        h=self.backbone(input_ids=input_ids,attention_mask=attention_mask).last_hidden_state
        x=self.project(h);mask=attention_mask.bool()
        pooled=(x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        logits=self.classifier(pooled)
        if self.width:
            z=self.moment_project(h)
            kind=self.variant[:-2]
            moments=moment_features(z,mask,kind)
            # Normalize moments separately, then concatenate the common mean representation.
            combined=torch.cat([pooled,self.moment_head[0](moments)],-1)
            extra=combined
            for module in list(self.moment_head)[1:]:extra=module(extra)
            logits=logits+.25*extra
        return logits,F.normalize(pooled,dim=-1),None


CommonModel=MomentModel
BASE_SETUP_CONTEXT=setup_context


def setup_suite():
    ctx=BASE_SETUP_CONTEXT('originals')
    base=json.loads((CAMPAIGN/'originals/protocol.json').read_text())
    base.update(condition='focal_gram',suite=SUITE_SPEC,extension_sha256=SUITE_EXTENSION_SHA256)
    out=CAMPAIGN/'focal_gram';out.mkdir(exist_ok=True)
    p=out/'protocol.json'
    if p.exists():assert json.loads(p.read_text())==base
    else:save_json(p,base)
    ctx.update(condition='focal_gram',protocol_sha256=sha_file(p))
    return ctx


def preflight_suite(ctx):
    assert torch.cuda.is_available()
    torch.set_num_threads(2);device=torch.device('cuda:0')
    lengths=np.array([len(v) for v in ctx['tokens']['input_ids']])
    ix=ctx['splits']['fit'][np.argsort(lengths[ctx['splits']['fit']])[-2:]]
    batch=inputs_for(ctx,ix,device);y=torch.as_tensor(ctx['targets'][ix],device=device)
    audits={};common_hash=None
    for arm in ARMS:
        seed_all(44);model=CommonModel(copy.deepcopy(ctx['config']),arm,ctx['base']).to(device)
        initial=hashlib.sha256()
        for name,p in model.named_parameters():
            if name.startswith(('backbone.','project.','classifier.')):initial.update(p.detach().cpu().numpy().tobytes())
        if common_hash is None:common_hash=initial.hexdigest()
        assert common_hash==initial.hexdigest()
        opt=torch.optim.AdamW(model.parameters(),lr=1e-4)
        model.train();torch.cuda.reset_peak_memory_stats()
        before=None if not model.width else model.moment_project.weight.detach().clone()
        for _ in range(2):
            opt.zero_grad(set_to_none=True)
            with precision_context(device):logits,_,_=model(**batch);loss=suite_loss(model,logits,y,None)
            loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            opt.step()
        if before is not None:assert not torch.equal(before,model.moment_project.weight)
        audits[arm]=dict(loss=float(loss),parameters=sum(p.numel() for p in model.parameters()),peak_allocated=torch.cuda.max_memory_allocated(),shared_initial_sha256=common_hash)
        del model,opt,logits,loss,before;gc.collect();torch.cuda.empty_cache()
    save_json(CAMPAIGN/'preflight.json',dict(passed=True,arms=audits,updates_discarded=True,fit_ids=ctx['frame'].id.iloc[ix].tolist()))


def run_suite(ctx):
    selections={}
    for arm in ARMS:
        train_to_plateau(ctx,arm,44)
        selections[arm]=json.loads((CAMPAIGN/'focal_gram'/f'{arm}_seed44'/'selection.json').read_text())
    save_json(CAMPAIGN/'selections.json',selections)
    sealed=sha_file(CAMPAIGN/'selections.json')
    device=torch.device('cuda:0');summary=[];probabilities={}
    for arm in ARMS:
        folder=CAMPAIGN/'focal_gram'/f'{arm}_seed44'
        ck=torch.load(folder/'selected.pt',map_location='cpu',weights_only=False)
        assert ck['protocol_sha256']==ctx['protocol_sha256']
        seed_all(44);model=CommonModel(copy.deepcopy(ctx['config']),arm,ctx['base']).to(device);model.load_state_dict(ck['state'])
        p=evaluate_rows(model,ctx,ctx['splits']['holdout'],device);y=ctx['targets'][ctx['splits']['holdout']]
        np.savez_compressed(folder/'heldout.npz',probabilities=p,ids=ctx['frame'].id.iloc[ctx['splits']['holdout']].to_numpy(dtype=str),targets=y,labels=np.array(ctx['labels']))
        r=dict(arm=arm,balanced_accuracy=float(balanced_accuracy_score(y,p.argmax(1))),accuracy=float((y==p.argmax(1)).mean()),correct=int((y==p.argmax(1)).sum()),selected_step=ck['step'],selection_sha256=sealed,heldout_sha256=sha_file(folder/'heldout.npz'),checkpoint_sha256=sha_file(folder/'selected.pt'),protocol_sha256=ctx['protocol_sha256'])
        save_json(folder/'complete.json',r);summary.append(r);probabilities[arm]=p
        del model,ck;gc.collect();torch.cuda.empty_cache()
    assert sha_file(CAMPAIGN/'selections.json')==sealed
    # Independently resample complete prompts, pairing each candidate with its proper loss control.
    prompts=ctx['frame'].prompt_id.iloc[ctx['splits']['holdout']].to_numpy();unique=np.unique(prompts)
    rng=np.random.default_rng(20261115);draws=rng.integers(len(unique),size=(3000,len(unique)))
    comparisons=[]
    for arm in ARMS:
        control='ce' if arm.startswith('focal') else 'ce_smooth'
        delta=(probabilities[arm].argmax(1)==y).astype(float)-(probabilities[control].argmax(1)==y)
        grouped=np.array([delta[prompts==g].mean() for g in unique]);assert all(sum(prompts==g)==18 for g in unique)
        ci=100*np.quantile(grouped[draws].mean(1),[.025,.975])
        comparisons.append(dict(arm=arm,control=control,delta_ba_pp=100*delta.mean(),ci95_pp=ci.tolist()))
    save_json(CAMPAIGN/'results.json',dict(status='complete',summary=summary,comparisons=comparisons,selection_sha256=sealed))
    pd.DataFrame(summary).to_csv(CAMPAIGN/'summary.csv',index=False)
