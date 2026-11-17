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
