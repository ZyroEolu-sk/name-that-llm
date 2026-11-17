"""Train matched eight-layer mean/attention/R-Drop Qwen classifiers."""
FOLLOWUP=ROOT/'outputs/remaining_qwen_combo_v1'
FOLLOW_SOURCE=ROOT/'research/20261115/remaining_ideas/qwen_combo_core.py'
FOLLOW_SPEC=dict(FOLLOW_SPEC,gpu_arms=['many8_mean','many8_pool','many8_pool_rdrop'],
    interpretation='deferred, never called by this campaign',
    readout='Final RMSNorm once on layers 2/4/6/8/12/16/20/24; per-layer pool -> nonaffine LN -> concat -> Linear18',
    attention='Independent width128 tanh scorers per layer, zero output at initialization; masked softmax',
    comparison='new many8_mean is matched control; no sum of historical component gains',
    unused_adapters='layers25-27 frozen in all arms; the eight readouts end at24')
LORA_SPEC=dict(LORA_SPEC,max_steps=1200,readout=FOLLOW_SPEC['readout'])


class MultiDepthPool(nn.Module):
    def __init__(self,attention,width=5120,layers=8):
        super().__init__();self.classifier=nn.Linear(width*layers,18);self.attention=attention
        if attention:
            self.scores=nn.ModuleList([nn.Sequential(nn.Linear(width,128),nn.Tanh(),nn.Linear(128,1,bias=False)) for _ in range(layers)])
            for score in self.scores:nn.init.zeros_(score[-1].weight)

    def forward(self,states,valid):
        values=[]
        for i,h in enumerate(states):
            h=h.float()
            if self.attention:
                score=self.scores[i](h).squeeze(-1).masked_fill(~valid,-torch.inf)
                value=(h*score.softmax(1).unsqueeze(-1)).sum(1)
            else:value=(h*valid.unsqueeze(-1)).sum(1)/valid.sum(1,keepdim=True)
            values.append(nn.functional.layer_norm(value,(value.shape[-1],),eps=1e-5))
        return self.classifier(torch.cat(values,dim=-1))


def new_lora(training):
    model,unused,tokenizer=_original_new_lora(training)
    del unused
    with torch.random.fork_rng(devices=[0]):
        torch.manual_seed(44)
        head=MultiDepthPool(CURRENT_ARM!='many8_mean').to('cuda')
    # All arms read only through layer24. Later adapter parameters have no readout path.
    for layer in model.get_base_model().layers[24:]:layer.requires_grad_(False)
    return model,head,tokenizer


def qwen_readout(model,head,tokens,indices,tokenizer):
    batch,valid=qwen_batch(tokens,indices,tokenizer)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        output=model(**batch,use_cache=False,output_hidden_states=True)
        states=[model.get_base_model().norm(output.hidden_states[k]) for k in LAYERS8]
    return head(states,valid)


def training_objective(model,head,tokens,indices,tokenizer,targets,weights=None):
    first=qwen_readout(model,head,tokens,indices,tokenizer)
    if CURRENT_ARM=='many8_pool_rdrop':
        second=qwen_readout(model,head,tokens,indices,tokenizer)
        return rdrop_objective(first,second,targets,weights)
    return nn.functional.cross_entropy(first,targets,weight=weights)


def configure_arm(ctx,arm):
    global OUT,ENCODER_PATH,CURRENT_ARM
    CURRENT_ARM=arm;OUT=FOLLOWUP/arm;OUT.mkdir(exist_ok=True)
    ENCODER_PATH=OUT/'encoder';ENCODER_PATH.mkdir(exist_ok=True)
    armctx=dict(ctx)
    protocol=dict(parent_protocol_sha256=ctx['protocol_sha256'],arm=arm,lora=LORA_SPEC,
                  rdrop_extra_compute=arm=='many8_pool_rdrop',code_sha256=digest(FOLLOW_SOURCE))
    path=OUT/'protocol.json'
    if path.exists():assert json.loads(path.read_text())==protocol
    else:save_json(path,protocol)
    armctx['protocol_sha256']=digest(path)
    return armctx


def run_combo():
    with follow_lock('gpu'):
        ctx=follow_context()
        with follow_gpu_lock():
            for arm in FOLLOW_SPEC['gpu_arms']:
                armctx=configure_arm(ctx,arm)
                follow_status('gpu','preflight',arm=arm)
                if not (OUT/'lora_preflight.json').exists():lora_preflight(armctx)
                follow_status('gpu','training',arm=arm)
                train_encoder(armctx)
            save_json(FOLLOWUP/'selections.json',{a:json.loads((FOLLOWUP/a/'encoder/complete.json').read_text()) for a in FOLLOW_SPEC['gpu_arms']})
            sealed=digest(FOLLOWUP/'selections.json');results={}
            for arm in FOLLOW_SPEC['gpu_arms']:
                armctx=configure_arm(ctx,arm);follow_status('gpu','evaluating_selected',arm=arm)
                results[arm]=evaluate_arm(armctx)
            with np.load(FOLLOWUP/'many8_mean/holdout_predictions.npz') as a:control=a['probabilities']
            for arm in FOLLOW_SPEC['gpu_arms']:
                with np.load(FOLLOWUP/arm/'holdout_predictions.npz') as a:comparison=paired_comparison(ctx,control,a['probabilities'])
                results[arm]['matched_many8_mean_comparison']=comparison
            assert sealed==digest(FOLLOWUP/'selections.json')
            save_json(FOLLOWUP/'results.json',dict(status='complete',arms=results,selection_sha256=sealed))
            save_json(FOLLOWUP/'final_audit.json',dict(passed=True,selection_sha256=sealed,arms=FOLLOW_SPEC['gpu_arms'],no_interpretation=True))
            follow_status('gpu','complete')
