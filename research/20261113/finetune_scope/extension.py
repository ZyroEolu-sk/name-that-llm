CAMPAIGN_ID = 'syntax_cnn_finetune_v1'
CAMPAIGN = ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True, exist_ok=True)
FT_ARMS = ['last4', 'head_only', 'full']
FT_LABELS = {'last4': 'Últimos 4 bloques + cabeza + POS/sintaxis',
             'head_only': 'ModernBERT congelado; cabeza + POS/sintaxis',
             'full': 'Ajuste completo'}
HYBRID_SETUP = setup_hybrid_context


def setup_scope_context():
    ctx = HYBRID_SETUP()
    protocol = json.loads((CAMPAIGN/'hybrid_head/protocol.json').read_text())
    protocol.update(condition='finetune_scope', arm_order=FT_ARMS,
        scope_extension_sha256=SCOPE_EXTENSION_SHA256,
        primary_comparison='last4 vs full; identical CNN + syntax architecture',
        secondary_comparison='head_only vs full; identical CNN + syntax architecture',
        cnn_comparison=None, historical_comparison=None,
        reason='User requested comparing which encoder layers are trainable',
        frozen_module_mode='eval', input_pos_syntax_always_trainable=True,
        last4_policy='layers 18..21 and final_norm trainable; embeddings and layers 0..17 frozen',
        head_only_policy='entire ModernBERT frozen, including final_norm; new modules trainable')
    path = CAMPAIGN/'finetune_scope/protocol.json'
    if path.exists(): assert json.loads(path.read_text()) == protocol, 'Protocol changed'
    else: save_json(path, protocol)
    ctx.update(condition='finetune_scope', protocol_sha256=sha_file(path))
    return ctx


class ScopeModel(HybridModel):
    def __init__(self, config, arm, base_path=None, basis=None, center=None):
        assert arm in FT_ARMS
        super().__init__(config, 'syntax', base_path, basis, center)
        self.scope = arm
        assert len(self.backbone.layers) == 22
        if arm != 'full':
            self.backbone.requires_grad_(False)
            if arm == 'last4':
                for layer in self.backbone.layers[-4:]: layer.requires_grad_(True)
                self.backbone.final_norm.requires_grad_(True)
        self.train()

    def train(self, mode=True):
        super().train(mode)
        if mode and getattr(self, 'scope', 'full') != 'full':
            self.backbone.eval()
            if self.scope == 'last4':
                for layer in self.backbone.layers[-4:]: layer.train()
                self.backbone.final_norm.train()
        return self


CommonModel = ScopeModel


def parameter_counts(model):
    return dict(trainable=sum(p.numel() for p in model.parameters() if p.requires_grad),
                frozen=sum(p.numel() for p in model.parameters() if not p.requires_grad),
                trainable_encoder=sum(p.numel() for p in model.backbone.parameters() if p.requires_grad))


def preflight_scope(ctx):
    assert torch.cuda.is_available(), 'GPU CUDA requerida'
    device = torch.device('cuda:0')
    ix = np.asarray(ctx['splits']['fit'][:2])
    batch = inputs_for(ctx, ix, device)
    hashes, audits = {}, {}
    reference = None
    for arm in FT_ARMS:
        seed_all(44)
        model = ScopeModel(copy.deepcopy(ctx['config']), arm, ctx['base']).to(device).eval()
        digest = hashlib.sha256()
        for p in model.parameters(): digest.update(p.detach().cpu().numpy().tobytes())
        hashes[arm] = digest.hexdigest()
        with torch.no_grad():
            out = model(**batch)[0]
            if reference is None: reference = out.clone()
            else: assert torch.allclose(out, reference, atol=2e-5, rtol=2e-4)
        model.train()
        model.backbone.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        with precision_context(device):
            loss = F.cross_entropy(model(**batch)[0], torch.as_tensor(ctx['targets'][ix], device=device))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
        assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
        assert model.pos_embeddings.weight.grad.abs().max() > 0
        assert model.syntax_alpha.grad.abs() > 0
        assert all(e.weight.grad.abs().max() > 0 for e in model.syntax_embeddings)
        for i, layer in enumerate(model.backbone.layers):
            expected = arm == 'full' or (arm == 'last4' and i >= 18)
            assert all(p.requires_grad == expected for p in layer.parameters())
            assert layer.training == expected
        if arm == 'head_only': assert parameter_counts(model)['trainable_encoder'] == 0
        audits[arm] = dict(**parameter_counts(model), loss=float(loss.detach()))
        print(FT_LABELS[arm], parameter_counts(model))
        del model
        gc.collect()
        torch.cuda.empty_cache()
    assert len(set(hashes.values())) == 1
    save_json(CAMPAIGN/'preflight.json', dict(status='passed', initial_all_parameters_sha256=hashes,
        modes=audits, frozen_gradients_absent=True, input_embedding_gradients_present=True))


def refresh_scope_results(ctx):
    folders = {a: CAMPAIGN/'finetune_scope'/f'{a}_seed44' for a in FT_ARMS}
    summary, comparisons = [], []
    for arm, folder in folders.items():
        if (folder/'complete.json').exists():
            result = json.loads((folder/'complete.json').read_text())
            audit = json.loads((folder/'gradient_audit.json').read_text())
            summary.append(dict(arm=arm, trainable_parameters=audit['trainable_parameters'],
                frozen_parameters=audit['frozen_parameters'], **{k:result[k] for k in
                ['accuracy','balanced_accuracy','stop_reason','optimizer_steps','selected_step']}))
    for variant, control in [('last4','full'),('head_only','full'),('last4','head_only')]:
        if all((folders[a]/'complete.json').exists() for a in [variant,control]):
            comparisons.append(pair_comparison(ctx,folders[variant],folders[control],f'{variant}_vs_{control}'))
    report = dict(status='complete' if len(summary)==3 else 'partial', summary=summary,
        matched_comparisons=comparisons, seed=44, automatic_extra_seeds=False)
    save_json(CAMPAIGN/'results.json',report)
    pd.DataFrame(summary).to_csv(CAMPAIGN/'summary_all.csv',index=False)
    if comparisons: pd.DataFrame(comparisons).to_csv(CAMPAIGN/'matched_comparisons.csv',index=False)
    return report


def run_scope(ctx):
    for arm in FT_ARMS:
        print('\nENTRENANDO:',FT_LABELS[arm],flush=True)
        ctx['mode']='syntax'
        train_to_plateau(ctx,arm,44)
        refresh_scope_results(ctx)
    save_json(CAMPAIGN/'state.json',dict(status='complete',updated_utc=dt.datetime.now(dt.timezone.utc).isoformat()))
