CAMPAIGN_ID='syntax_cnn_v1'
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True,exist_ok=True)
COMMON['dropout']=.25
BASE_SETUP=setup_context
BASE_INPUTS=inputs_for
ARMS=['syntax','pos_control','text_control','syntax_only']
ARM_LABELS={'syntax':'Texto + POS + sintaxis + CNN/atención',
 'pos_control':'Texto + POS + CNN/atención',
 'text_control':'Texto + CNN/atención',
 'syntax_only':'Texto + POS + sintaxis, sin CNN/atención'}
HEAD=dict(widths=[768,384,192,96,18],dropout=.25,
 cnn=dict(input_width=384,kernels=[2,3,4,5],channels_per_kernel=32,
 attention_layers=2,attention_heads=4,attention_width=128,feedforward_width=256,
 residual_logits_weight=.25,branch_initial_seed=1044))
TEXT_HISTORICAL=ROOT/'outputs/ideas_convergence_v1/originals/control_seed44'


def setup_hybrid_context():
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
    protocol.update(condition='hybrid_head',head=HEAD,arm_order=ARMS,seed=44,
        syntax_manifest_sha256=sha_file(features/'manifest.json'),pos_manifest_sha256=sha_file(pos_dir/'manifest.json'),
        extension_sha256=HYBRID_EXTENSION_SHA256,initial_alpha=.1,levels=4,
        primary_comparison='syntax vs pos_control, both CNN and deep head: additional syntax',secondary_comparison='syntax vs text_control, both CNN and deep head: POS plus syntax',
        cnn_comparison='syntax vs syntax_only; CNN and attention contribution with syntax held fixed',
        historical_comparison='Different heads: total recipe difference only, not isolated syntax effect',
        automatic_extra_seeds=False,minimum_repeat_gain_accuracy_pp=1.,
        reason='User requested a separate manual CNN plus syntax notebook; no minute monitor')
    ctx['condition']='hybrid_head';ctx['mode']='syntax'
    path=CAMPAIGN/'hybrid_head/protocol.json'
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


class HybridModel(DeepModel):
    """Deep classifier plus the historical convolution/attention residual branch."""
    def __init__(self, config, arm, base_path=None, basis=None, center=None):
        super().__init__(config, 'syntax' if arm == 'syntax_only' else arm, base_path, basis, center)
        self.use_cnn = arm != 'syntax_only'
        if self.use_cnn:
            # Identical branch initialization regardless of optional input embeddings.
            # fork_rng restores the CPU state; do not change the CUDA generator here.
            with torch.random.fork_rng(devices=[]):
                torch.random.default_generator.manual_seed(1044)
                self.convs = nn.ModuleList([nn.Conv1d(384, 32, k) for k in [2, 3, 4, 5]])
                self.summary = nn.Parameter(torch.zeros(1, 1, 128))
                self.cnn_norm = nn.LayerNorm(128)
                layer = nn.TransformerEncoderLayer(128, 4, 256, dropout=.25,
                    activation='gelu', batch_first=True, norm_first=True)
                self.attention = nn.TransformerEncoder(layer, num_layers=2, enable_nested_tensor=False)
                self.cnn_head = nn.Linear(256, 18)
            position = torch.arange(COMMON['max_length'] + 17).float().unsqueeze(1)
            freq = torch.exp(torch.arange(0, 128, 2).float() * (-math.log(10000) / 128))
            pe = torch.zeros(COMMON['max_length'] + 17, 128)
            pe[:, 0::2] = torch.sin(position * freq)
            pe[:, 1::2] = torch.cos(position * freq)
            self.register_buffer('positions', pe.unsqueeze(0))
        self.cnn_weight = .25

    def convolutional_scores(self, x, mask):
        if x.shape[1] < 5:
            padding = 5 - x.shape[1]
            x = F.pad(x, (0, 0, 0, padding))
            mask = F.pad(mask, (0, padding))
        valid = mask.unfold(1, 5, 1).all(-1)
        width = x.shape[1] - 4
        seq = torch.cat([F.gelu(conv(x.transpose(1, 2)))[:, :, :width]
                         for conv in self.convs], dim=1).transpose(1, 2)
        seq = seq.masked_fill(~valid.unsqueeze(-1), 0)
        seq = torch.cat([self.summary.expand(len(seq), -1, -1), seq], 1)
        valid = torch.cat([torch.ones(len(seq), 1, dtype=torch.bool, device=seq.device), valid], 1)
        seq = self.cnn_norm(seq + .1 * self.positions[:, :seq.shape[1]])
        seq = self.attention(seq, src_key_padding_mask=~valid)
        mean = (seq * valid.unsqueeze(-1)).sum(1) / valid.sum(1, keepdim=True)
        maximum = seq.masked_fill(~valid.unsqueeze(-1), -torch.inf).amax(1)
        return self.cnn_head(torch.cat([mean, maximum], -1))

    def forward(self, input_ids, attention_mask, numeric, pos_ids, syntax_ids):
        embeddings = self.backbone.get_input_embeddings()(input_ids)
        if self.arm != 'text_control':
            embeddings = embeddings + self.pos_embeddings(pos_ids)
        if self.arm == 'syntax':
            embeddings = embeddings + self.syntax_alpha * self.syntax_vector(syntax_ids)
        h = self.backbone(inputs_embeds=embeddings, attention_mask=attention_mask).last_hidden_state
        x = self.project(h)
        mask = attention_mask.bool()
        pooled = (x * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        logits = self.classifier(pooled)
        if self.use_cnn:
            logits = logits + self.cnn_weight * self.convolutional_scores(x, mask)
        return logits, F.normalize(pooled, dim=-1), None


CommonModel = HybridModel


def preflight_hybrid(ctx):
    assert torch.cuda.is_available(), 'Este notebook requiere GPU CUDA.'
    torch.set_num_threads(2)
    device = torch.device('cuda:0')
    ix = np.asarray(ctx['splits']['fit'][:2])
    batch = inputs_for(ctx, ix, device)
    hashes, branch_hashes, audits = {}, {}, {}
    null_reference = pos_reference = syntax_reference = None
    for arm in ['text_control', 'pos_control', 'syntax', 'syntax_only']:
        seed_all(44)
        model = HybridModel(copy.deepcopy(ctx['config']), arm, ctx['base']).to(device).eval()
        hashes[arm] = initial_hash(model)
        if model.use_cnn:
            digest = hashlib.sha256()
            for name, parameter in model.named_parameters():
                if name.startswith(('convs.', 'attention.', 'cnn_norm.', 'cnn_head.', 'summary')):
                    digest.update(parameter.detach().cpu().numpy().tobytes())
            branch_hashes[arm] = digest.hexdigest()
        with torch.no_grad():
            zero = dict(batch, pos_ids=torch.zeros_like(batch['pos_ids']), syntax_ids=torch.zeros_like(batch['syntax_ids']))
            if model.use_cnn:
                result = model(**zero)[0]
                if null_reference is None: null_reference = result.clone()
                else: assert torch.allclose(result, null_reference, atol=2e-5, rtol=2e-4)
            pos = dict(batch, syntax_ids=torch.zeros_like(batch['syntax_ids']))
            if arm == 'pos_control': pos_reference = model(**pos)[0].clone()
            if arm == 'syntax':
                assert torch.allclose(model(**pos)[0], pos_reference, atol=2e-5, rtol=2e-4)
                model.cnn_weight = 0.
                syntax_reference = model(**batch)[0].clone()
                model.cnn_weight = .25
            if arm == 'syntax_only':
                assert torch.allclose(model(**batch)[0], syntax_reference, atol=2e-5, rtol=2e-4)
            actual = model(**batch)[0]
            padded = dict(batch)
            for key in ['input_ids', 'attention_mask', 'pos_ids']:
                padded[key] = F.pad(batch[key], (0, 8), value=ctx['tokenizer'].pad_token_id if key == 'input_ids' else 0)
            padded['syntax_ids'] = F.pad(batch['syntax_ids'], (0, 0, 0, 8))
            assert torch.allclose(actual, model(**padded)[0], atol=2e-5, rtol=2e-4)
        model.train()
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        with precision_context(device):
            loss = F.cross_entropy(model(**batch)[0], torch.as_tensor(ctx['targets'][ix], device=device))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        if model.arm == 'syntax':
            assert model.syntax_alpha.grad.abs() > 0
            assert all(e.weight.grad.abs().max() > 0 for e in model.syntax_embeddings)
        if model.use_cnn:
            assert all(c.weight.grad.abs().max() > 0 for c in model.convs)
        audits[arm] = dict(loss=float(loss.detach()), trainable_parameters=sum(p.numel() for p in model.parameters()))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(set(hashes.values())) == len(set(branch_hashes.values())) == 1
    save_json(CAMPAIGN/'preflight.json', dict(status='passed', shared_hashes=hashes,
        cnn_hashes=branch_hashes, gradients=audits, padding_invariance=True,
        null_features_match=True, disabled_cnn_matches_syntax_only=True,
        gpu=torch.cuda.get_device_name(0)))
    print('PREFLIGHT correcto: controles, padding, inicialización y gradientes.')


def refresh_hybrid_results(ctx):
    folders = {a: CAMPAIGN/'hybrid_head'/f'{a}_seed44' for a in ARMS}
    summary, comparisons = [], []
    for arm, folder in folders.items():
        if (folder/'complete.json').exists():
            result = json.loads((folder/'complete.json').read_text())
            summary.append(dict(arm=arm, **{key: result[key] for key in
                ['accuracy', 'balanced_accuracy', 'stop_reason', 'optimizer_steps', 'selected_step']}))
    for variant, control in [('syntax', 'pos_control'), ('syntax', 'text_control'),
                             ('syntax', 'syntax_only'), ('pos_control', 'text_control')]:
        if all((folders[a]/'complete.json').exists() for a in [variant, control]):
            comparisons.append(pair_comparison(ctx, folders[variant], folders[control], f'{variant}_vs_{control}'))
    report = dict(status='complete' if len(summary) == len(ARMS) else 'partial',
        summary=summary, matched_comparisons=comparisons, seed=44,
        automatic_extra_seeds=False, head=HEAD,
        limitation='One seed, historical holdout, exploratory. Does not establish interaction/synergy.')
    save_json(CAMPAIGN/'results.json', report)
    pd.DataFrame(summary).to_csv(CAMPAIGN/'summary_all.csv', index=False)
    if comparisons: pd.DataFrame(comparisons).to_csv(CAMPAIGN/'matched_comparisons.csv', index=False)
    return report


def run_hybrid(ctx):
    for arm in ARMS:
        print('\nENTRENANDO:', ARM_LABELS[arm], flush=True)
        ctx['mode'] = arm
        train_to_plateau(ctx, arm, 44)
        refresh_hybrid_results(ctx)
    save_json(CAMPAIGN/'state.json', dict(status='complete', updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
