"""Embedded in the self-contained notebook; never imported by its runner."""
import nltk
from nltk.tag import PerceptronTagger
from nltk.tokenize import TreebankWordTokenizer

CAMPAIGN_ID = 'pos_labels_v1'
CAMPAIGN = ROOT / 'outputs' / CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True, exist_ok=True)
BASELINE = ROOT / 'outputs/ideas_convergence_v1/originals/control_seed44'
TAGGER_DIR = ROOT / 'outputs/style_adapter_memory_20261108/cloud_resources/nltk_data'
nltk.data.path.insert(0, str(TAGGER_DIR))
BASE_MODEL = CommonModel
BASE_INPUTS = inputs_for
BASE_SETUP = setup_context


def prepare_pos(ctx):
    """Tag only the visible prefix; align by maximum character overlap."""
    tagger = PerceptronTagger(lang='eng')
    word_tokenizer = TreebankWordTokenizer()
    vocabulary = ['<NONE>', '<UNK>'] + sorted(tagger.classes)
    lookup = {tag: i for i, tag in enumerate(vocabulary)}
    encoded = ctx['tokenizer'](ctx['frame'].text.tolist(), truncation=True,
        max_length=COMMON['max_length'], return_offsets_mapping=True)
    assert encoded['input_ids'] == ctx['tokens']['input_ids']
    pos = np.zeros((len(ctx['frame']), COMMON['max_length']), dtype=np.int64)
    audit = []; examples = []
    for row, (text, offsets) in enumerate(zip(ctx['frame'].text, encoded['offset_mapping'])):
        visible_end = max(b for a, b in offsets)
        visible = text[:visible_end]
        spans = list(word_tokenizer.span_tokenize(visible))
        words = word_tokenizer.tokenize(visible)
        assert len(words) == len(spans)
        tagged = tagger.tag(words)
        assigned = multi = whitespace = 0
        cursor = 0
        for t, (a, b) in enumerate(offsets):
            if b <= a:
                continue
            while cursor < len(spans) and spans[cursor][1] <= a:
                cursor += 1
            candidates = []
            j = cursor
            while j < len(spans) and spans[j][0] < b:
                left, right = spans[j]
                overlap = max(0, min(b, right) - max(a, left))
                if overlap:
                    candidates.append((overlap, -j, tagged[j][1]))
                j += 1
            if candidates:
                pos[row, t] = lookup[max(candidates)[2]]
                assigned += 1; multi += len(candidates) > 1
            else:
                assert text[a:b].isspace(), (row, t, text[a:b])
                # Whitespace-only tokens have no grammatical category.
                whitespace += 1
        assert assigned > 0
        audit.append(dict(id=ctx['frame'].id.iloc[row], tokens=len(offsets),
            assigned=assigned, multiword_tokens=multi, whitespace_tokens=whitespace,
            visible_characters=visible_end, words=len(words)))
        if row < 5:
            examples.append(dict(id=ctx['frame'].id.iloc[row],
                words=[dict(word=w, tag=p, span=list(s)) for (w,p),s in zip(tagged,spans)],
                token_offsets=offsets, token_pos=[vocabulary[i] for i in pos[row,:len(offsets)]]))
    files = {str(p.relative_to(ROOT)):sha_file(p) for p in sorted((TAGGER_DIR/'taggers/averaged_perceptron_tagger_eng').glob('*.json'))}
    cache = CAMPAIGN/'features'; cache.mkdir(exist_ok=True)
    np.save(cache/'pos_ids.npy', pos, allow_pickle=False)
    pd.DataFrame(audit).to_csv(cache/'alignment.csv', index=False)
    save_json(cache/'examples.json', examples)
    manifest = dict(tagger='NLTK averaged_perceptron_tagger_eng', nltk_version=nltk.__version__,
        tagger_sha256=files, vocabulary=vocabulary, rows=len(pos),
        original_train_sha256=sha_file(ROOT/'data/train.csv'),
        pos_ids_sha256=sha_file(cache/'pos_ids.npy'),
        alignment='Treebank spans; maximal character overlap; earliest word on ties; whitespace and specials NONE',
        context='Only text up to the final visible original subtoken; no author labels or cross-row fitting',
        special_and_padding_id=0, unknown_count=int((pos==1).sum()),
        multiword_tokens=sum(r['multiword_tokens'] for r in audit))
    save_json(cache/'manifest.json', manifest)
    ctx['pos_ids'] = pos; ctx['pos_vocabulary'] = vocabulary
    global POS_VOCAB_SIZE
    POS_VOCAB_SIZE = len(vocabulary)
    return manifest


def setup_pos_context():
    ctx = BASE_SETUP('originals')
    manifest = prepare_pos(ctx)
    baseline_protocol = json.loads((BASELINE.parent/'protocol.json').read_text())
    protocol = json.loads((CAMPAIGN/'originals/protocol.json').read_text())
    for key in ['common','policy','partitions','labels','source_hashes']:
        assert baseline_protocol[key] == protocol[key], key
    protocol.update(features=manifest, condition='pos_labels',
        intervention='text_pos: lexical + learned POS embedding before backbone; pos_only: lexical embeddings masked except non-POS tokens',
        caveat='POS-only retains token lengths, segmentation, whitespace and special tokens; not pure syntax independent of tokenization',
        added_parameters=POS_VOCAB_SIZE*ctx['config'].hidden_size,
        control='Verified historical local originals/control_seed44; no retraining or overwrite',
        control_complete_sha256=sha_file(BASELINE/'complete.json'),
        extension_sha256=EXTENSION_SHA256, automatic_extra_seeds=False,
        repeat_threshold_accuracy_pp=1.0)
    ctx['condition'] = 'pos_labels'
    path = CAMPAIGN/'pos_labels/protocol.json'
    if path.exists():
        assert json.loads(path.read_text()) == protocol, 'Changed protocol; create a new campaign'
    else:
        save_json(path, protocol)
    ctx['protocol_sha256'] = sha_file(path)
    return ctx


class PosModel(BASE_MODEL):
    def __init__(self, config, arm, base_path=None, basis=None, center=None):
        super().__init__(config, 'control', base_path, basis, center)
        self.arm = arm
        assert arm in ['text_pos','pos_only']
        self.pos_embeddings = nn.Embedding(POS_VOCAB_SIZE, config.hidden_size, padding_idx=0)
        nn.init.normal_(self.pos_embeddings.weight, mean=0., std=.02)
        with torch.no_grad(): self.pos_embeddings.weight[0].zero_()

    def forward(self, input_ids, attention_mask, numeric, pos_ids):
        lexical = self.backbone.get_input_embeddings()(input_ids)
        if self.arm == 'pos_only':
            lexical = lexical * (pos_ids == 0).unsqueeze(-1)
        embeddings = lexical + self.pos_embeddings(pos_ids)
        h = self.backbone(inputs_embeds=embeddings, attention_mask=attention_mask).last_hidden_state
        x = self.project(h)
        mask = attention_mask.bool()
        pooled = (x*mask.unsqueeze(-1)).sum(1)/mask.sum(1,keepdim=True).clamp_min(1)
        return self.classifier(pooled), F.normalize(pooled,dim=-1), None


CommonModel = PosModel


def inputs_for(ctx, ix, device):
    batch = BASE_INPUTS(ctx, ix, device)
    length = batch['input_ids'].shape[1]
    batch['pos_ids'] = torch.as_tensor(ctx['pos_ids'][ix,:length],dtype=torch.long,device=device)
    assert batch['pos_ids'].shape == batch['input_ids'].shape
    assert not batch['pos_ids'][batch['attention_mask']==0].any()
    return batch


def preflight(ctx):
    torch.set_num_threads(2)
    baseline = json.loads((BASELINE/'complete.json').read_text())
    assert baseline['stop_reason']=='development_plateau'
    for key, name in [('checkpoint_sha256','selected.pt'),('heldout_sha256','heldout.npz')]:
        assert sha_file(BASELINE/name)==baseline[key]
    env = dict(gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
        transformers=importlib.metadata.version('transformers'),python=platform.python_version(),
        precision='bf16' if torch.cuda.is_bf16_supported() else 'fp32',host='local')
    assert env == baseline['environment'], (env, baseline['environment'])
    seed_all(44)
    model = PosModel(copy.deepcopy(ctx['config']),'text_pos',ctx['base']).cuda()
    initial = hashlib.sha256()
    for name,p in model.named_parameters():
        if name.startswith(('backbone.','project.','classifier.')):
            initial.update(p.detach().cpu().numpy().tobytes())
    assert initial.hexdigest()==json.loads((BASELINE/'gradient_audit.json').read_text())['initial_shared_sha256']
    batch = inputs_for(ctx, np.asarray(ctx['splits']['fit'][:2]), torch.device('cuda:0'))
    model.eval()
    with torch.no_grad():
        x, pooled, mask = model.representations(batch['input_ids'],batch['attention_mask'])
        expected = model.classifier(pooled)
        null_batch = dict(batch, pos_ids=torch.zeros_like(batch['pos_ids']))
        actual = model(**null_batch)[0]
        assert torch.allclose(expected,actual,atol=1e-6,rtol=1e-5)
        with_pos = model(**batch)[0]
        assert not torch.allclose(with_pos, actual,atol=1e-6,rtol=1e-5)
        # Extra padding must not affect any prediction.
        padded = dict(batch)
        for key in ['input_ids','attention_mask','pos_ids']:
            padded[key] = F.pad(batch[key],(0,8),value=ctx['tokenizer'].pad_token_id if key=='input_ids' else 0)
        assert torch.allclose(model(**padded)[0],with_pos,atol=2e-5,rtol=2e-4)
        model.arm='pos_only'
        pos_scores = model(**batch)[0]
        changed = dict(batch,input_ids=batch['input_ids'].clone())
        changed['input_ids'][batch['pos_ids']>0] = ctx['tokenizer'].unk_token_id
        assert torch.equal(model(**changed)[0],pos_scores), 'Lexical leakage in POS-only'
    audits={}
    model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    for arm in ['text_pos','pos_only']:
        model.arm=arm;model.train();model.zero_grad(set_to_none=True)
        with precision_context(torch.device('cuda:0')):
            loss=F.cross_entropy(model(**batch)[0],torch.as_tensor(ctx['targets'][ctx['splits']['fit'][:2]],device='cuda'))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
        assert model.pos_embeddings.weight.grad.abs().max()>0
        audits[arm]=dict(loss=float(loss.detach()),pos_gradient_max=float(model.pos_embeddings.weight.grad.abs().max()))
    record=dict(status='passed',partitions={k:len(v) for k,v in ctx['splits'].items()},
        initial_shared_sha256=initial.hexdigest(),historical_control_verified=True,
        null_pos_matches_text_control=True,padding_invariance=True,pos_only_lexical_invariance=True,
        gradients=audits,environment=env,feature_manifest_sha256=sha_file(CAMPAIGN/'features/manifest.json'),
        updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save_json(CAMPAIGN/'preflight.json',record)
    print('PREFLIGHT',json.dumps(record),flush=True)
    del model;gc.collect();torch.cuda.empty_cache()


def compare_pos(ctx, arm):
    folder=CAMPAIGN/'pos_labels'/f'{arm}_seed44'
    result=json.loads((folder/'complete.json').read_text())
    control=json.loads((BASELINE/'complete.json').read_text())
    assert result['environment']==control['environment']
    for f,r in [(folder,result),(BASELINE,control)]:
        assert sha_file(f/'heldout.npz')==r['heldout_sha256']
        assert sha_file(f/'selected.pt')==r['checkpoint_sha256']
    assert json.loads((folder/'gradient_audit.json').read_text())['initial_shared_sha256']==json.loads((BASELINE/'gradient_audit.json').read_text())['initial_shared_sha256']
    b=np.load(BASELINE/'heldout.npz',allow_pickle=False)
    v=np.load(folder/'heldout.npz',allow_pickle=False)
    for k in ['ids','targets','labels']:assert np.array_equal(b[k],v[k])
    g=ctx['frame'].set_index('id').loc[b['ids'],'prompt_id'].to_numpy()
    c0=b['probabilities'].argmax(1)==b['targets'];c1=v['probabilities'].argmax(1)==v['targets']
    assert all(np.array_equal(np.sort(b['targets'][g==p]),np.arange(18)) for p in set(g))
    delta=np.asarray([(c1[g==p].astype(float)-c0[g==p]).mean() for p in sorted(set(g))])
    rng=np.random.RandomState(20261113)
    draws=delta[rng.randint(len(delta),size=(5000,len(delta)))].mean(1)*100
    interval=np.quantile(draws,[.025,.975]).tolist()
    gain=100*(result['accuracy']-control['accuracy'])
    summary=dict(arm=arm,seed=44,control_accuracy=control['accuracy'],variant_accuracy=result['accuracy'],
        control_balanced_accuracy=control['balanced_accuracy'],variant_balanced_accuracy=result['balanced_accuracy'],
        delta_accuracy_pp=gain,delta_balanced_accuracy_pp=100*(result['balanced_accuracy']-control['balanced_accuracy']),
        paired_prompt_95_interval_pp=interval,interval_includes_zero=interval[0]<=0<=interval[1],
        corrected_errors=int((c1&~c0).sum()),introduced_errors=int((c0&~c1).sum()),
        stop_reason=result['stop_reason'],optimizer_steps=result['optimizer_steps'],selected_step=result['selected_step'],
        next_seed_eligible=result['stop_reason']=='development_plateau' and gain>=1.-1e-10,
        extra_seeds_launched=False,control_reused=True,
        scope='Exploratory single seed on historical holdout; no independent confirmation or ensemble/leaderboard claim')
    save_json(folder/'comparison.json',summary)
    return summary


def refresh_pos_results(ctx):
    results=[]
    for arm in ['text_pos','pos_only']:
        if (CAMPAIGN/'pos_labels'/f'{arm}_seed44/complete.json').exists():
            results.append(compare_pos(ctx,arm))
    save_json(CAMPAIGN/'comparisons.json',results)
    if results:
        pd.DataFrame(results).to_csv(CAMPAIGN/'all_results.csv',index=False)
        pd.DataFrame([r for r in results if r['delta_accuracy_pp']>=0]).to_csv(CAMPAIGN/'sin_empeoramientos.csv',index=False)
    report=dict(status='complete' if len(results)==2 else 'running',seed=44,
        new_fits=2,control=str(BASELINE.relative_to(ROOT)),results=results,
        notebook='notebooks/convergencia/texto_y_etiquetas_pos.ipynb',
        no_additional_seeds_started=True,updated_utc=dt.datetime.now(dt.timezone.utc).isoformat())
    save_json(ROOT/'reports/pos_labels_execution_20261113.json',report)
    return results


def run_pos(ctx):
    for arm in ['text_pos','pos_only']:
        train_to_plateau(ctx,arm,44)
        refresh_pos_results(ctx)
    save_json(CAMPAIGN/'state.json',dict(status='complete',updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
