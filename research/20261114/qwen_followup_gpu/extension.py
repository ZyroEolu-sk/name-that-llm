# New campaign definitions. The audited historical definitions above are kept intact
# except for explicit model/loss factory hooks made by prepare.py.
import html
import traceback
from datetime import datetime, timezone

PREVIOUS = ROOT / 'outputs/pca_qwen_lora_v1'
FOLLOWUP = ROOT / 'outputs/qwen_followup_gpu_v1'
CPU_FOLLOWUP = ROOT / 'outputs/qwen_followup_v1/cpu'
FOLLOW_SOURCE = ROOT / 'research/20261114/qwen_followup_gpu/core.py'
LAYERS8 = [2, 4, 6, 8, 12, 16, 20, 24]
CURRENT_ARM = 'control'
FOLLOW_SPEC = dict(
    seed=44, layers=LAYERS8, cpu_epochs=200, cpu_minimum_epochs=30,
    cpu_patience=20, layer_dropout=0.25, bottleneck=128,
    separate_pca_per_layer=[4, 16], rdrop_lambda=1.0,
    gpu_arms=['attention_pool', 'cnn_attention', 'rdrop'],
    lora_initialization='fresh, identical to historical clean control',
    original_control='outputs/pca_qwen_lora_v1/encoder/selected.pt',
    selection='development only, seal choices before holdout',
    interpretation='18 development cases, first ID per true class; first 4 for IG and perturbations',
    ig_steps=[16, 32, 64], ig_baseline='zero input embeddings; positions and mask retained',
    scope='exploratory; historical holdout and development reused; no extra seeds',
)
_original_new_lora = new_lora


def follow_context():
    FOLLOWUP.mkdir(exist_ok=True, parents=True)
    old = json.loads((PREVIOUS / 'protocol.json').read_text())
    assert digest(ROOT / 'research/20261114/pca_qwen/core.py') == old['code_sha256']
    audit = json.loads((PREVIOUS / 'final_audit.json').read_text())
    assert audit['passed'] and audit['zero_development_training_exposure']
    assert digest(PREVIOUS / 'encoder/selected.pt') == audit['selected_encoder']['checkpoint_sha256']
    assert digest(ROOT / 'data/train.csv') == old['data_sha256']
    frame = pd.read_csv(ROOT / 'data/train.csv', dtype=str, keep_default_na=False)
    lookup = {v: i for i, v in enumerate(frame.id)}
    splits = {k: np.array([lookup[v] for v in ids]) for k, ids in old['partitions'].items()}
    groups = {k: set(frame.prompt_id.iloc[ix]) for k, ix in splits.items()}
    assert not (groups['fit'] & groups['dev'] or groups['fit'] & groups['holdout'] or groups['dev'] & groups['holdout'])
    labels = old['labels']
    y = frame.model.map({v: i for i, v in enumerate(labels)}).to_numpy(dtype=np.int64)
    protocol = dict(spec=FOLLOW_SPEC, lora_spec=LORA_SPEC, head_spec=SPEC,
                    parent_protocol_sha256=digest(PREVIOUS/'protocol.json'),
                    parent_checkpoint_sha256=digest(PREVIOUS/'encoder/selected.pt'),
                    parent_features_manifest_sha256=digest(PREVIOUS/'features/manifest.json'),
                    source_sha256=digest(FOLLOW_SOURCE), data_sha256=old['data_sha256'],
                    completed_cpu_audit_sha256=digest(CPU_FOLLOWUP/'final_audit.json'),
                    partitions=old['partitions'], labels=labels,
                    references=['https://arxiv.org/abs/2310.01405',
                                'https://proceedings.mlr.press/v70/sundararajan17a.html'])
    path = FOLLOWUP/'protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Protocol changed: create a new campaign'
    else:
        save_json(path, protocol)
    return dict(frame=frame, splits=splits, y=y, labels=labels,
                protocol_sha256=digest(path), parent_protocol_sha256=digest(PREVIOUS/'protocol.json'))


def follow_status(stage, phase, **extra):
    record = dict(stage=stage, phase=phase, pid=os.getpid(), utc=datetime.now(timezone.utc).isoformat(), **extra)
    save_json(FOLLOWUP/f'{stage}_state.json', record)
    print(json.dumps(record), flush=True)


@contextmanager
def follow_lock(stage):
    FOLLOWUP.mkdir(parents=True, exist_ok=True)
    with (FOLLOWUP/f'{stage}.lock').open('a') as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def load_follow_means(ctx):
    target = FOLLOWUP/'means.npy'
    info = FOLLOWUP/'means_manifest.json'
    if target.exists() and info.exists():
        record = json.loads(info.read_text())
        assert record['sha256'] == digest(target)
        assert record['source_manifest_sha256'] == digest(PREVIOUS/'features/manifest.json')
        return np.load(target)
    manifest = json.loads((PREVIOUS/'features/manifest.json').read_text())
    values = []
    for i, identity in enumerate(ctx['frame'].id):
        path = PREVIOUS/'features'/f'{i:04d}.npz'
        assert digest(path) == manifest['files_sha256'][path.name]
        with np.load(path, allow_pickle=False) as arrays:
            assert str(arrays['id']) == identity
            assert str(arrays['protocol_sha256']) == ctx['parent_protocol_sha256']
            values.append(arrays['mean'])
        if i % 500 == 0:
            follow_status('cpu', 'verifying_features', rows=i)
    means = np.stack(values).astype(np.float32)
    tmp = target.with_suffix('.tmp')
    with tmp.open('wb') as handle:
        np.save(handle, means)
    tmp.replace(target)
    save_json(info, dict(sha256=digest(target), source_manifest_sha256=digest(PREVIOUS/'features/manifest.json'), shape=list(means.shape)))
    return means


class MixedLayers(nn.Module):
    def __init__(self, width, n_layers=8):
        super().__init__()
        self.weights = nn.Parameter(torch.zeros(n_layers))
        self.classifier = nn.Linear(width//n_layers, 18)
        self.n_layers = n_layers

    def forward(self, x):
        return self.classifier((x.reshape(len(x), self.n_layers, -1) * self.weights.softmax(0)[None,:,None]).sum(1))


class DroppedLayers(nn.Module):
    def __init__(self, width):
        super().__init__()
        self.classifier = nn.Linear(width, 18)

    def forward(self, x):
        if self.training:
            x = x.reshape(len(x), 8, -1)
            keep = (torch.rand(len(x), 8, 1, device=x.device) >= .25).to(x.dtype)/.75
            x = (x*keep).flatten(1)
        return self.classifier(x)


def follow_head(name, width):
    if name == 'learned_layer_mix':
        return MixedLayers(width)
    if name == 'layer_dropout':
        return DroppedLayers(width)
    if name == 'supervised_bottleneck':
        return nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Dropout(.25), nn.Linear(128, 18))
    return nn.Linear(width, 18)


def normalized_means(values):
    return ((values-values.mean(-1, keepdims=True))/np.sqrt(values.var(-1, keepdims=True)+1e-5)).astype(np.float32)


def contrast_directions(values, targets, prompts):
    """Class vs mean of OTHER authors for the SAME fit prompt, independently per layer.
    PC1 of balanced +/- differences is an adaptation of RepE, not an unsupervised author claim.
    No query needs a companion answer at inference. Sign fixed by fit-only mean difference.
    """
    classes = np.unique(targets)
    directions, mean_directions = [], []
    counts = []
    for c in classes:
        delta = []
        for i in np.flatnonzero(targets == c):
            reference = (prompts == prompts[i]) & (targets != c)
            assert reference.any()
            delta.append(values[i]-values[reference].mean(0))
        delta = np.stack(delta).astype(np.float64)
        counts.append(len(delta))
        local_pc, local_mean = [], []
        for layer in range(values.shape[1]):
            x = delta[:,layer]
            # Balanced signs make the centered +/- covariance proportional to X.T @ X.
            gram = x@x.T
            eigen, vector = eigh(gram, subset_by_index=(len(x)-1,len(x)-1))
            assert eigen[-1]>1e-12
            direction = x.T@vector[:,-1]/np.sqrt(eigen[-1])
            mean = x.mean(0)
            if np.dot(direction,mean)<0: direction *= -1
            local_pc.append(direction)
            local_mean.append(mean/max(np.linalg.norm(mean),1e-12))
        directions.append(local_pc)
        mean_directions.append(local_mean)
    return np.array(directions,dtype=np.float32), np.array(mean_directions,dtype=np.float32), counts


def historical_cpu_recipe_not_run():
    global OUT
    with follow_lock('cpu'):
        ctx = follow_context()
        OUT = FOLLOWUP/'cpu'
        OUT.mkdir(exist_ok=True)
        if (OUT/'final_audit.json').exists():
            assert json.loads((OUT/'final_audit.json').read_text())['passed']
            return json.loads((OUT/'results.json').read_text())
        means = load_follow_means(ctx)
        indices = [SPEC['layers'].index(k) for k in LAYERS8]
        x = normalized_means(means[:,indices])
        flat = x.reshape(len(x),-1)
        fit = ctx['splits']['fit']
        trials = {}
        def add(name, values, scaling='none'):
            follow_status('cpu','training_head',trial=name,completed=len(trials))
            trials[name] = train_fc(ctx,name,values,scaling)
        add('control_eight_linear',flat)
        # Verify the new control reproduces the earlier experiment before adding new comparisons.
        with np.load(OUT/'trials/control_eight_linear/predictions.npz') as a, np.load(PREVIOUS/'trials/many8_linear_normalized_mean/predictions.npz') as b:
            np.testing.assert_allclose(a['probabilities'],b['probabilities'],atol=1e-6,rtol=1e-6)
        for j,k in enumerate(LAYERS8):
            add(f'layer_{k}_linear', x[:,j])
            add(f'without_{k}_linear', np.delete(x,j,axis=1).reshape(len(x),-1))
        for name in ['learned_layer_mix','layer_dropout','supervised_bottleneck']:
            add(name,flat)
        # Match total retained dimension between separate-per-layer and shared PCA.
        shared_path = OUT/'shared_pca.npz'
        if shared_path.exists():
            with np.load(shared_path) as a: components, center = a['components'], a['center']
        else:
            shared = PCA(144).fit(flat[fit]); components,center = shared.components_,shared.mean_
            save_npz(shared_path,components=components,center=center,fit_ids=ctx['frame'].id.iloc[fit].to_numpy(dtype=str))
        scores = ((flat-center)@components.T).astype(np.float32)
        for total in [32,128,144]: add(f'shared_pca_{total}_linear',scores[:,:total],'scalar')
        per_layer=[]
        for j,k in enumerate(LAYERS8):
            path=OUT/f'layer_{k}_pca.npz'
            if path.exists():
                with np.load(path) as a: comp,mean=a['components'],a['center']
            else:
                pca=PCA(16).fit(x[fit,j]); comp,mean=pca.components_,pca.mean_
                save_npz(path,components=comp,center=mean,fit_ids=ctx['frame'].id.iloc[fit].to_numpy(dtype=str))
            per_layer.append(((x[:,j]-mean)@comp.T).astype(np.float32))
        for width in [4,16]: add(f'separate_pca_{width*8}_linear',np.concatenate([v[:,:width] for v in per_layer],1),'scalar')
        direction_file=OUT/'contrast_directions.npz'
        if direction_file.exists():
            with np.load(direction_file) as a: pcs,averages=a['pc'],a['mean']
        else:
            pcs,averages,counts=contrast_directions(x[fit],ctx['y'][fit],ctx['frame'].prompt_id.to_numpy()[fit])
            save_npz(direction_file,pc=pcs,mean=averages,counts=counts,fit_ids=ctx['frame'].id.iloc[fit].to_numpy(dtype=str))
        for name,directions in [('repe_contrast_pca_linear',pcs),('contrast_mean_linear',averages)]:
            values=np.einsum('nld,cld->nlc',x,directions).reshape(len(x),-1)
            add(name,values,'scalar')
        save_json(OUT/'selections.json',dict(trials=trials,selection='all fitted heads selected on dev; frozen before holdout',protocol_sha256=ctx['protocol_sha256']))
        held=ctx['splits']['holdout']
        predictions={}
        for name,trial in trials.items():
            path=OUT/'trials'/name/'predictions.npz'
            assert digest(path)==trial['predictions_sha256']
            with np.load(path) as a:
                assert a['ids'].tolist()==ctx['frame'].id.tolist()
                predictions[name]=a['probabilities'][held]
        results={}; rows=[]
        for name,p in predictions.items():
            control='control_eight_linear'
            if name.startswith('separate_pca_'): control=name.replace('separate','shared')
            if name=='repe_contrast_pca_linear':control='contrast_mean_linear'
            results[name]=dict(holdout=metrics(ctx['y'][held],p),dev=trials[name]['dev'],
                              control=control,comparison=paired_comparison(ctx,predictions[control],p),
                              vs_eight=paired_comparison(ctx,predictions['control_eight_linear'],p),
                              parameters=trials[name]['parameters'],stop_reason=trials[name]['stop_reason'])
            rows.append(dict(trial=name,accuracy=results[name]['holdout']['accuracy'],control=control,
                             delta_pp=results[name]['comparison']['delta_accuracy_pp'],
                             delta_vs_eight_pp=results[name]['vs_eight']['delta_accuracy_pp']))
        # Same-dimensional, label-agnostic PCA control for both contrastive representations.
        for name in ['repe_contrast_pca_linear','contrast_mean_linear']:
            results[name]['vs_shared_pca144']=paired_comparison(ctx,predictions['shared_pca_144_linear'],predictions[name])
        save_json(OUT/'results.json',dict(status='complete',trials=results,scope=FOLLOW_SPEC['scope']))
        table=pd.DataFrame(rows);table.to_csv(OUT/'summary_all.csv',index=False)
        table[table.delta_pp>=-1e-10].to_csv(OUT/'summary_nonnegative.csv',index=False)
        save_npz(OUT/'holdout_predictions.npz',**predictions,ids=ctx['frame'].id.iloc[held].to_numpy(dtype=str),labels=ctx['labels'])
        # Coefficients are task-dependent; do not interpret learned softmax weights as causal importance.
        mix=torch.load(OUT/'trials/learned_layer_mix/selected.pt',weights_only=False,map_location='cpu')
        save_json(OUT/'layer_weights.json',dict(layers=LAYERS8,weights=mix['state']['weights'].softmax(0).tolist(),scope='fitted global mixture, not causal attribution'))
        audit=dict(passed=True,trials=len(trials),control_reproduced=True,
                   source_sha256=digest(FOLLOW_SOURCE),protocol_sha256=ctx['protocol_sha256'],
                   selections_sha256=digest(OUT/'selections.json'),predictions_sha256=digest(OUT/'holdout_predictions.npz'))
        save_json(OUT/'final_audit.json',audit)
        follow_status('cpu','complete',trials=len(trials))
        return results


class TokenPoolHead(nn.Module):
    def __init__(self, baseline, mode, width=5120):
        super().__init__()
        self.baseline=baseline
        self.mode=mode
        if mode=='attention_pool':
            self.score=nn.Sequential(nn.Linear(width,128),nn.Tanh(),nn.Linear(128,1,bias=False))
        elif mode=='cnn_attention':
            self.projection=nn.Linear(width,128)
            self.convs=nn.ModuleList([nn.Conv1d(128,32,k,padding=0) for k in [2,3,4,5]])
            block=nn.TransformerEncoderLayer(128,4,256,dropout=.25,batch_first=True,norm_first=True)
            self.attention=nn.TransformerEncoder(block,2,enable_nested_tensor=False)
            self.output=nn.Linear(128,18)
            nn.init.zeros_(self.output.weight);nn.init.zeros_(self.output.bias)

    def forward(self,hidden,valid):
        h=hidden.float(); mask=valid.unsqueeze(-1)
        mean=(h*mask).sum(1)/valid.sum(1,keepdim=True)
        if self.mode=='attention_pool':
            scores=self.score(h).squeeze(-1).masked_fill(~valid,-torch.inf)
            return self.baseline((h*scores.softmax(1).unsqueeze(-1)).sum(1))
        z=self.projection(h)*mask
        z=z.transpose(1,2)
        pieces=[]
        for conv in self.convs:
            k=conv.kernel_size[0]
            # Asymmetric same-length padding, explicitly masked before and after conv.
            pieces.append(nn.functional.gelu(conv(nn.functional.pad(z,((k-1)//2,k//2)))))
        z=torch.cat(pieces,1).transpose(1,2)*mask
        z=self.attention(z,src_key_padding_mask=~valid)
        pooled=(z*mask).sum(1)/valid.sum(1,keepdim=True)
        return self.baseline(mean)+.25*self.output(pooled)


def new_lora(training):
    model,head,tokenizer=_original_new_lora(training)
    if CURRENT_ARM in ['attention_pool','cnn_attention']:
        # The base head and all LoRA initial parameters remain identical to the control.
        with torch.random.fork_rng(devices=[0]):
            torch.manual_seed(44)
            head=TokenPoolHead(head,CURRENT_ARM).to('cuda')
    return model,head,tokenizer


def qwen_readout(model,head,tokens,indices,tokenizer):
    batch,valid=qwen_batch(tokens,indices,tokenizer)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        hidden=model(**batch,use_cache=False,output_hidden_states=False).last_hidden_state
    if isinstance(head,TokenPoolHead):return head(hidden,valid)
    mean=(hidden.float()*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
    return head(mean)


def rdrop_objective(first,second,targets,weights=None):
    ce=.5*(nn.functional.cross_entropy(first,targets,weight=weights)+nn.functional.cross_entropy(second,targets,weight=weights))
    logp,logq=first.log_softmax(-1),second.log_softmax(-1)
    symmetric=.5*((logp.exp()*(logp-logq)).sum(-1)+(logq.exp()*(logq-logp)).sum(-1)).mean()
    return ce+FOLLOW_SPEC['rdrop_lambda']*symmetric


def training_objective(model,head,tokens,indices,tokenizer,targets,weights=None):
    first=qwen_readout(model,head,tokens,indices,tokenizer)
    if CURRENT_ARM=='rdrop':
        second=qwen_readout(model,head,tokens,indices,tokenizer)
        return rdrop_objective(first,second,targets,weights)
    return nn.functional.cross_entropy(first,targets,weight=weights)


def evaluate_arm(ctx):
    # Selected checkpoint fixed before this function sees holdout labels.
    model,head,tokenizer=new_lora(training=False)
    ck=torch.load(ENCODER_PATH/'selected.pt',map_location='cpu',weights_only=False)
    assert ck['protocol_sha256']==ctx['protocol_sha256']
    set_peft_model_state_dict(model,ck['adapter']);head.load_state_dict(ck['head'])
    model.eval();head.eval();tokens=tokenize_qwen(ctx,tokenizer)
    held=ctx['splits']['holdout'];pred=[]
    with torch.inference_mode():
        for start in range(0,len(held),2):
            pred.append(qwen_readout(model,head,tokens,held[start:start+2],tokenizer).softmax(1).cpu().numpy())
    p=np.concatenate(pred)
    source=PREVIOUS/'clean_qwen_head_predictions.npz'
    with np.load(source) as a:
        assert a['ids'].tolist()==ctx['frame'].id.iloc[held].tolist()
        control=a['probabilities']
    result=dict(arm=CURRENT_ARM,holdout=metrics(ctx['y'][held],p),
                comparison=paired_comparison(ctx,control,p),control='clean LoRA original mean head',
                selected_step=ck['step'],encoder=json.loads((ENCODER_PATH/'complete.json').read_text()))
    save_npz(OUT/'holdout_predictions.npz',probabilities=p,ids=ctx['frame'].id.iloc[held].to_numpy(dtype=str),labels=ctx['labels'])
    save_json(OUT/'results.json',result)
    with np.load(ENCODER_PATH/'training_exposure.npz') as a:
        assert not a['counts'][ctx['splits']['dev']].any() and not a['counts'][held].any()
    save_json(OUT/'final_audit.json',dict(passed=True,zero_dev_and_holdout_exposure=True,
              predictions_sha256=digest(OUT/'holdout_predictions.npz'),selected_sha256=digest(ENCODER_PATH/'selected.pt'),
              protocol_sha256=ctx['protocol_sha256']))
    del ck,model,head,tokens
    gc.collect();torch.cuda.empty_cache()
    return result


def wait_solar_priority():
    solar=Path('/home/sheng/proyectos/filament-segmentation-2026')
    required={'mitb2-20261114':'comparison_complete','augmentation43':'complete'}
    if (solar/'runs/gpu_priority46/status.json').exists():required['gpu_priority46']='complete'
    while True:
        phases={}
        for name in required:
            path=solar/'runs'/name/'status.json'
            phases[name]=json.loads(path.read_text()).get('phase') if path.exists() else None
        if all(phases[k]==v for k,v in required.items()) and not (solar/'runs/GPU_LOCK').exists():
            return
        follow_status('gpu','waiting_solar',phases=phases)
        time.sleep(30)


@contextmanager
def follow_gpu_lock():
    wait_solar_priority()
    path=ROOT/'outputs/ideas_convergence_v1/training.lock'
    with path.open('a') as handle:
        while True:
            try:
                fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB);break
            except BlockingIOError:
                follow_status('gpu','waiting_project_gpu_lock');time.sleep(30)
        wait_solar_priority()
        assert torch.cuda.is_available()
        free,_=torch.cuda.mem_get_info()
        assert free>=6*1024**3,'GPU occupied: refusing to overlap another job'
        yield


def configure_arm(ctx,arm):
    global OUT,ENCODER_PATH,CURRENT_ARM
    CURRENT_ARM=arm;OUT=FOLLOWUP/arm;OUT.mkdir(exist_ok=True)
    ENCODER_PATH=OUT/'encoder';ENCODER_PATH.mkdir(exist_ok=True)
    armctx=dict(ctx)
    armprotocol=dict(parent_protocol_sha256=ctx['protocol_sha256'],arm=arm,lora=LORA_SPEC,
                     rdrop_extra_compute=arm=='rdrop',code_sha256=digest(FOLLOW_SOURCE))
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==armprotocol
    else:save_json(path,armprotocol)
    armctx['protocol_sha256']=digest(path)
    return armctx


def run_gpu_followup():
    with follow_lock('gpu'):
        ctx=follow_context()
        with follow_gpu_lock():
            follow_status('gpu','interpretation_preflight')
            interpretation_preflight(ctx)
            for arm in FOLLOW_SPEC['gpu_arms']:
                armctx=configure_arm(ctx,arm)
                follow_status('gpu','preflight',arm=arm)
                if not (OUT/'lora_preflight.json').exists():lora_preflight(armctx)
            for arm in FOLLOW_SPEC['gpu_arms']:
                armctx=configure_arm(ctx,arm)
                follow_status('gpu','training',arm=arm)
                train_encoder(armctx)
            save_json(FOLLOWUP/'lora_selections.json',{
                arm:json.loads((FOLLOWUP/arm/'encoder/complete.json').read_text())
                for arm in FOLLOW_SPEC['gpu_arms']})
            results={}
            for arm in FOLLOW_SPEC['gpu_arms']:
                armctx=configure_arm(ctx,arm)
                follow_status('gpu','evaluating_selected',arm=arm)
                if (OUT/'final_audit.json').exists():
                    assert json.loads((OUT/'final_audit.json').read_text())['passed']
                    results[arm]=json.loads((OUT/'results.json').read_text())
                else:results[arm]=evaluate_arm(armctx)
            save_json(FOLLOWUP/'lora_results.json',dict(status='complete',arms=results))
            follow_status('gpu','interpretation')
            run_interpretation(ctx)
        follow_status('gpu','complete',arms=len(results))
        save_json(FOLLOWUP/'gpu_final_audit.json',dict(passed=True,arms=list(results),interpretation=(FOLLOWUP/'interpretation/final_audit.json').exists()))


def eight_logits(states, valid, linear):
    means=torch.stack([(h.float()*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True) for h in states],1)
    return linear(nn.functional.layer_norm(means,(means.shape[-1],),eps=1e-5).flatten(1))


def signed_cam(states, valid, linear, target, alternative):
    """Exact token/layer allocation with the observed pooled LN denominator fixed.
    It sums to the contrastive logit minus bias; contextual positions are not input-word causes.
    """
    h=torch.stack(states,1).float()[0]
    good=valid[0]
    pooled=h[:,good].mean(1)
    denom=(pooled.var(-1,unbiased=False,keepdim=True)+1e-5).sqrt()
    weights=(linear.weight[target]-linear.weight[alternative]).reshape(len(states),-1)
    values=((h-h.mean(-1,keepdim=True))/denom[:,None,:]*weights[:,None,:]).sum(-1)/good.sum()
    values[:,~good]=0
    return values


def integrated_gradients(embedding, forward, target, alternative, steps):
    base=torch.zeros_like(embedding)
    total=torch.zeros_like(embedding,dtype=torch.float32)
    for k in range(steps+1):
        z=(base+(embedding-base)*(k/steps)).detach().requires_grad_(True)
        logits=forward(z)
        gradient=torch.autograd.grad(logits[0,target]-logits[0,alternative],z)[0]
        total+=gradient.float()*(.5 if k in [0,steps] else 1.)
    attribution=(embedding-base).float()*total/steps
    with torch.no_grad():
        a,b=forward(embedding),forward(base)
        difference=float((a[0,target]-a[0,alternative])-(b[0,target]-b[0,alternative]))
    error=float(attribution.sum())-difference
    return attribution.sum(-1)[0].detach(),dict(steps=steps,logit_difference=difference,
             attribution_sum=float(attribution.sum()),completeness_residual=error,
             relative_residual=abs(error)/max(abs(difference),1e-3))


def run_interpretation(ctx):
    global CURRENT_ARM
    folder=FOLLOWUP/'interpretation';folder.mkdir(exist_ok=True)
    if (folder/'final_audit.json').exists():
        assert json.loads((folder/'final_audit.json').read_text())['passed'];return
    CURRENT_ARM='control'
    model,unused,tokenizer=new_lora(training=False)
    ck=torch.load(PREVIOUS/'encoder/selected.pt',map_location='cpu',weights_only=False)
    set_peft_model_state_dict(model,ck['adapter']);del ck,unused
    model.requires_grad_(False).eval()
    selected=torch.load(PREVIOUS/'trials/many8_linear_normalized_mean/selected.pt',map_location='cpu',weights_only=False)
    linear=nn.Linear(5120*8,18).to('cuda');linear.load_state_dict(selected['state']);linear.requires_grad_(False).eval()
    assert np.all(selected['center']==0) and np.all(selected['scale']==1)
    base=model.get_base_model()
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    dev=ctx['splits']['dev']
    cases=[min([int(i) for i in dev if ctx['y'][i]==c],key=lambda i:ctx['frame'].id.iloc[i]) for c in range(18)]
    save_json(folder/'case_selection.json',dict(ids=ctx['frame'].id.iloc[cases].tolist(),rule=FOLLOW_SPEC['interpretation'],split='dev',ig_ids=ctx['frame'].id.iloc[cases[:4]].tolist()))
    with np.load(PREVIOUS/'trials/many8_linear_normalized_mean/predictions.npz') as a:
        cached=a['probabilities']
    outputs=[]
    for number,i in enumerate(cases):
        path=folder/f'{number:02d}.json'
        if path.exists():outputs.append(json.loads(path.read_text()));continue
        follow_status('gpu','interpretation_case',case=number+1,total=len(cases))
        encoded=tokenizer(ctx['frame'].text.iloc[i],return_tensors='pt',truncation=True,max_length=384,add_special_tokens=False,return_offsets_mapping=True)
        offsets=encoded.pop('offset_mapping')[0].tolist()
        ids=encoded['input_ids'].to('cuda');mask=encoded['attention_mask'].to('cuda')
        valid=mask.bool()
        for special in tokenizer.all_special_ids:valid &= ids!=special
        def get_states(input_ids=None,inputs_embeds=None,attention_mask=mask):
            captured={}
            hooks=[base.layers[k-1].register_forward_hook(lambda m,a,v,k=k:captured.__setitem__(k,v)) for k in LAYERS8]
            try:
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    model(input_ids=input_ids,inputs_embeds=(inputs_embeds.to(torch.bfloat16) if inputs_embeds is not None else None),attention_mask=attention_mask,use_cache=False)
                    states=[base.norm(captured[k]).float() for k in LAYERS8]
                return states
            finally:
                for hook in hooks:hook.remove()
        model.eval()
        with torch.no_grad():
            states=get_states(input_ids=ids)
            logits=eight_logits(states,valid,linear)
            probabilities=logits.softmax(-1)[0].cpu().numpy()
        np.testing.assert_allclose(probabilities,cached[i],atol=3e-3,rtol=.03)
        target,alternative=map(int,np.argsort(probabilities)[-2:][::-1])
        cam=signed_cam(states,valid,linear,target,alternative).detach()
        contrast=float(logits[0,target]-logits[0,alternative])
        bias=float(linear.bias[target]-linear.bias[alternative])
        reconstruction=float(cam.sum())+bias
        assert abs(reconstruction-contrast)<2e-3
        # Gradient x activation at each READOUT BRANCH, explicitly not a total upstream gradient.
        branches=[s.detach().requires_grad_(True) for s in states]
        score=eight_logits(branches,valid,linear)
        grad=torch.autograd.grad(score[0,target]-score[0,alternative],branches)
        gxa=torch.stack([(s*g).sum(-1)[0] for s,g in zip(branches,grad)]).detach()
        record=dict(id=ctx['frame'].id.iloc[i],text=ctx['frame'].text.iloc[i],
                    true_label=ctx['labels'][ctx['y'][i]],prediction=ctx['labels'][target],alternative=ctx['labels'][alternative],
                    probabilities=probabilities.tolist(),labels=ctx['labels'],layers=LAYERS8,offsets=offsets,
                    tokens=tokenizer.convert_ids_to_tokens(ids[0].tolist()),valid=valid[0].tolist(),
                    signed_cam=cam.cpu().tolist(),branch_gradient_activation=gxa.cpu().tolist(),
                    contrastive_logit=contrast,bias=bias,cam_reconstruction_error=reconstruction-contrast,
                    precision='FP32 interpolation cast to BF16 at encoder input, matching original embedding dtype; quantization may affect IG completeness',
                    scope='CAM: exact readout allocation with observed LN scale; gradient x activation: independent readout branches; positions are contextual, not isolated words')
        del branches,grad,gxa,score,states,logits
        if number<4:
            # Non-reentrant checkpointing needs train flag. All dropout is disabled explicitly.
            model.train()
            for module in model.modules():
                if isinstance(module,nn.Dropout):module.eval()
            embedding=base.embed_tokens(ids).detach().float()
            def forward(z):return eight_logits(get_states(inputs_embeds=z),valid,linear)
            with torch.no_grad():
                endpoint=forward(embedding)
                np.testing.assert_allclose(endpoint.softmax(1)[0].cpu().numpy(),probabilities,atol=3e-3,rtol=.03)
            record['ig_endpoint_matches_original']=True
            for steps in FOLLOW_SPEC['ig_steps']:
                attribution,diagnostic=integrated_gradients(embedding,forward,target,alternative,steps)
                follow_status('gpu','integrated_gradients',case=number+1,**diagnostic)
                if diagnostic['relative_residual']<=.05 or abs(diagnostic['completeness_residual'])<=.05:break
            record['integrated_gradients']=attribution.cpu().tolist();record['ig_diagnostic']=diagnostic
            record['ig_baseline']=FOLLOW_SPEC['ig_baseline']
            model.eval()
            positions=np.flatnonzero(valid[0].cpu().numpy());count=max(1,int(np.ceil(len(positions)*.1)))
            ranking=attribution.cpu().numpy()
            selected_tokens=positions[np.argsort(ranking[positions])[-count:]]
            random_sets=[np.random.default_rng(4400+r).choice(positions,count,replace=False) for r in range(5)]
            deletion=[]
            for removed in [selected_tokens,*random_sets]:
                keep=np.ones(ids.shape[1],dtype=bool);keep[removed]=False
                short=ids[:,keep];shortmask=torch.ones_like(short);shortvalid=shortmask.bool()
                for special in tokenizer.all_special_ids:shortvalid &= short!=special
                with torch.no_grad():
                    out=eight_logits(get_states(input_ids=short,attention_mask=shortmask),shortvalid,linear)
                deletion.append(contrast-float(out[0,target]-out[0,alternative]))
            record['deletion_check']=dict(fraction=.1,selected_positions=selected_tokens.tolist(),top_positive_drop=deletion[0],random_drops=deletion[1:],
                scope='Token deletion changes positions/context too; five equal-size random controls, descriptive only')
            del embedding,attribution
        save_json(path,record);outputs.append(record)
        torch.cuda.empty_cache()
    save_json(folder/'results.json',dict(cases=outputs,scope='development explanations only; no architecture selection based on these cases'))
    render_interpretation(outputs,folder/'attributions.html')
    save_json(folder/'final_audit.json',dict(passed=True,cases=len(outputs),ig_cases=4,cam_reconstruction_checked=True,
               original_predictions_reproduced=True,results_sha256=digest(folder/'results.json'),
               ig_completeness=[r['ig_diagnostic'] for r in outputs if 'ig_diagnostic' in r],
               limitation='IG baseline dependent; completeness residuals are reported, not silently treated as zero'))
    del model,linear,base
    gc.collect();torch.cuda.empty_cache()


def render_interpretation(records,path):
    sections=[]
    def colored(record,scores):
        text=record['text'];maximum=max(float(np.max(np.abs(scores))),1e-10);parts=[];last=0
        for (a,b),v in zip(record['offsets'],scores):
            if b<=a or a<last:continue
            parts.append(html.escape(text[last:a]))
            color='220,60,45' if v>=0 else '45,100,220'
            parts.append(f'<span style="background:rgba({color},{.65*abs(float(v))/maximum:.3f})" title="{float(v):.6g}">{html.escape(text[a:b])}</span>')
            last=b
        parts.append('<span style="color:#888">'+html.escape(text[last:])+'</span>')
        return ''.join(parts)
    for record in records:
        cam=np.array(record['signed_cam'])
        content=f'<h2>{html.escape(record["id"])} · {html.escape(record["prediction"])} frente a {html.escape(record["alternative"])}</h2><p>Clase real: {html.escape(record["true_label"])}</p>'
        content+='<h3>Contribución de las ocho capas</h3><div class="text">'+colored(record,cam.sum(0))+'</div>'
        for k,scores in zip(record['layers'],cam):
            content+=f'<details><summary>Capa {k}</summary><div class="text">'+colored(record,scores)+'</div></details>'
        if 'integrated_gradients' in record:
            content+='<h3>Integrated Gradients: entrada</h3><div class="text">'+colored(record,record['integrated_gradients'])+'</div>'
            content+='<p>Residual de completitud: '+str(round(record['ig_diagnostic']['completeness_residual'],4))+'</p>'
            content+='<p>Caída del margen al eliminar tokens destacados: '+str(round(record['deletion_check']['top_positive_drop'],3))+'; media de controles aleatorios: '+str(round(float(np.mean(record['deletion_check']['random_drops'])),3))+'</p>'
        sections.append('<section>'+content+'</section>')
    page='<!doctype html><html lang="es"><meta charset="utf-8"><title>Atribución de autoría · Qwen</title><style>body{max-width:1100px;margin:3rem auto;padding:0 1rem;font:17px system-ui;color:#202733;background:#f7f8fa}.text{white-space:pre-wrap;line-height:1.85}section{background:white;padding:2rem;margin:2rem 0;border:1px solid #ddd}summary{cursor:pointer;padding:.7rem}span{border-radius:2px}</style><h1>Qué contribuye a la atribución de autoría</h1><p>Rojo favorece la clase predicha frente a la segunda; azul la perjudica. El texto gris queda fuera del prefijo evaluado. La intensidad se normaliza por mapa: no comparar colores entre ejemplos.</p><p>CAM distribuye la puntuación entre representaciones contextuales. IG atribuye la diferencia respecto a embeddings cero. Son explicaciones del clasificador, no pruebas de autoría ni de causalidad lingüística.</p>'+''.join(sections)+'</html>'
    path.write_text(page)


def interpretation_preflight(ctx):
    global CURRENT_ARM
    path=FOLLOWUP/'interpretation_preflight.json'
    if path.exists():
        assert json.loads(path.read_text())['passed'];return
    CURRENT_ARM='control'
    model,head,tokenizer=new_lora(training=False)
    saved=torch.load(PREVIOUS/'encoder/selected.pt',map_location='cpu',weights_only=False)
    set_peft_model_state_dict(model,saved['adapter']);del saved,head
    linear=torch.nn.Linear(5120*8,18).to('cuda')
    saved=torch.load(PREVIOUS/'trials/many8_linear_normalized_mean/selected.pt',map_location='cpu',weights_only=False)
    linear.load_state_dict(saved['state']);linear.requires_grad_(False)
    tokens=tokenize_qwen(ctx,tokenizer)
    longest=max(ctx['splits']['fit'],key=lambda i:len(tokens[i]))
    batch,valid=qwen_batch(tokens,[longest],tokenizer)
    base=model.get_base_model();model.requires_grad_(False)
    base.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    model.train()
    for module in model.modules():
        if isinstance(module,nn.Dropout):module.eval()
    captured={}
    hooks=[base.layers[k-1].register_forward_hook(lambda m,a,v,k=k:captured.__setitem__(k,v)) for k in LAYERS8]
    embedding=base.embed_tokens(batch['input_ids']).detach().float().requires_grad_(True)
    torch.cuda.reset_peak_memory_stats()
    try:
        with torch.autocast('cuda',dtype=torch.bfloat16):
            model(inputs_embeds=embedding.to(torch.bfloat16),attention_mask=batch['attention_mask'],use_cache=False)
            states=[base.norm(captured[k]).float() for k in LAYERS8]
        output=eight_logits(states,valid,linear)
        gradient=torch.autograd.grad(output[0,0]-output[0,1],embedding)[0]
        assert torch.isfinite(gradient).all() and gradient.abs().sum()>0
        cam=signed_cam([s.detach() for s in states],valid,linear,0,1)
        error=float(cam.sum()+linear.bias[0]-linear.bias[1]-(output[0,0]-output[0,1]))
        assert abs(error)<2e-3
        record=dict(passed=True,input_gradient_finite=True,input_gradient_nonzero=True,
                    cam_reconstruction_error=error,fit_id=ctx['frame'].id.iloc[longest],
                    tokens=int(valid.sum()),peak_gib=torch.cuda.max_memory_allocated()/1024**3,
                    protocol_sha256=ctx['protocol_sha256'],weights_unchanged=True)
        save_json(path,record)
    finally:
        for hook in hooks:hook.remove()
    del model,linear,base,captured,hooks,states,output,gradient,cam,embedding,saved
    gc.collect();torch.cuda.empty_cache()


def run_cpu_followup():
    audit=json.loads((CPU_FOLLOWUP/'final_audit.json').read_text())
    assert audit['passed'] and audit['trials']==27
    assert digest(CPU_FOLLOWUP/'holdout_predictions.npz')==audit['predictions_sha256']
    return json.loads((CPU_FOLLOWUP/'results.json').read_text())
