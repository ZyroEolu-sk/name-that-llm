import ast
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
original = (ROOT / "research/20261114/pca_geometry/core.py").read_text()
assert (
    hashlib.sha256(original.encode()).hexdigest()
    == __import__("json").loads(
        (ROOT / "outputs/pca_geometry_v1/protocol.json").read_text()
    )["code_sha256"]
)
s = (
    original.replace("outputs/pca_geometry_v1", "outputs/pca_qwen_lora_v1")
    .replace(
        "research/20261114/pca_geometry/core.py", "research/20261114/pca_qwen/core.py"
    )
    .replace(
        "notebooks/convergencia/pca_angulos_fc.ipynb",
        "notebooks/convergencia/qwen_pca_angulos_fc.ipynb",
    )
)
s = s.replace("layers=[19, 20, 21, 22]", "layers=[24, 25, 26, 27]")
s = s.replace(
    'checkpoint_choice="fixed text-only control seed44; not best holdout model"',
    'checkpoint_choice="fresh Qwen3-14B 27-layer QLoRA, fit-only, development-selected"',
)
s = s.replace(
    'precision="encoder BF16; PCA and geometry FP32; shared PCA/scalers fit only"',
    'precision="Qwen NF4/BF16, LoRA FP32; PCA FP32 local and FP64 shared; fit-only transforms"',
)
s = s.replace(
    "from transformers import AutoModel, AutoTokenizer, ModernBertConfig",
    "from transformers import AutoModel, AutoTokenizer",
)
s = s.replace(
    'CHECKPOINT = SOURCE / "control_seed44/selected.pt"',
    'CHECKPOINT = OUT / "encoder/selected.pt"',
)
s = s.replace(
    'os.environ.setdefault("USE_TF", "0")',
    'os.environ.setdefault("USE_TF", "0")\nos.environ["OPENBLAS_NUM_THREADS"]="2"\nos.environ["OMP_NUM_THREADS"]="2"\nos.environ["MKL_NUM_THREADS"]="2"\nos.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")',
)


def replace_function(text, name, new):
    tree = ast.parse(text)
    node = next(
        n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == name
    )
    lines = text.splitlines(True)
    return (
        "".join(lines[: node.lineno - 1])
        + new.strip()
        + "\n"
        + "".join(lines[node.end_lineno :])
    )


setup = ast.get_source_segment(
    s,
    next(
        n
        for n in ast.parse(s).body
        if isinstance(n, ast.FunctionDef) and n.name == "setup"
    ),
)
setup = setup.replace(
    '    done = json.loads((SOURCE / "control_seed44/complete.json").read_text())\n    assert digest(CHECKPOINT) == done["checkpoint_sha256"]\n    assert digest(SOURCE / "protocol.json") == done["protocol_sha256"]\n',
    """    provenance=json.loads((BASE_PATH.parent/'base_provenance.json').read_text())
    assert provenance['repo']=='unsloth/Qwen3-14B-Base-bnb-4bit' and provenance['kept_layers']==27
    for record in provenance['files']:
        assert digest(BASE_PATH/record['local_shard'])==record['sha256']
""",
)
setup = setup.replace(
    "        source_checkpoint=str(CHECKPOINT.relative_to(ROOT)),\n        checkpoint_sha256=digest(CHECKPOINT),",
    """        encoder_base=str(BASE_PATH.relative_to(ROOT)),
        encoder_provenance=provenance,
        lora_spec=LORA_SPEC,
        selected_checkpoint=str(CHECKPOINT.relative_to(ROOT)),
        historical_adapters_used=False,
        base_files_sha256={p.name:digest(p) for p in BASE_PATH.iterdir() if p.is_file() and p.suffix in ['.json','.txt']},
        environment={name:__import__('importlib.metadata',fromlist=['version']).version(name)
                     for name in ['torch','transformers','peft','bitsandbytes','accelerate']},""",
)
setup = setup.replace(
    "Frozen supervised encoder previously selected on the same development partition.",
    "Qwen base trunk has 27 of 40 layers, causal attention and 5120 dimensions; not the full 40-layer model. Fresh LoRA fits only fit IDs and reuses development for later head selection.",
)
s = replace_function(s, "setup", setup)
s = replace_function(
    s,
    "load_encoder",
    """
def load_encoder(ctx, device):
    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    assert ck['protocol_sha256']==ctx['protocol_sha256'] and ck['labels']==ctx['labels']
    model,head,tokenizer=new_lora(training=False)
    set_peft_model_state_dict(model,ck['adapter'])
    model.requires_grad_(False).eval()
    assert not any(p.requires_grad for p in model.parameters())
    del ck,head
    return model,tokenizer
""",
)
start = s.index("def extract(")
end = s.index("\ndef load_features", start)
extract = s[start:end]
extract = extract.replace(
    'assert free >= 4 * 1024**3, "Wait for at least 4 GiB free GPU memory."',
    'assert free >= 7 * 1024**3, "Wait for at least 7 GiB free GPU memory."',
)
extract = extract.replace(
    "        special_ids=tokenizer.all_special_ids,",
    "        special_ids=tokenizer.all_special_ids,\n        encoder_sha256=digest(CHECKPOINT),",
)
extract = extract.replace(
    "            return_special_tokens_mask=True,",
    "            return_special_tokens_mask=True,\n            add_special_tokens=False,",
)
extract = extract.replace(
    '        valid = batch["attention_mask"].bool() & ~special',
    """        valid = batch["attention_mask"].bool() & ~special
        for special_id in tokenizer.all_special_ids:
            valid &= batch['input_ids'] != special_id""",
)
old = """            output = model(**batch, output_hidden_states=True)
            states = [model.final_norm(output.hidden_states[k]) for k in SPEC["layers"]]
            assert torch.allclose(
                states[-1], output.last_hidden_state, atol=1e-5, rtol=1e-5
            )"""
new = """            base=model.get_base_model()
            captured={}
            hooks=[base.layers[k-1].register_forward_hook(
                lambda module,args,value,k=k: captured.__setitem__(k,value)) for k in SPEC['layers']]
            try:
                output=model(**batch,use_cache=False,output_hidden_states=False)
            finally:
                for hook in hooks:hook.remove()
            states=[base.norm(captured[k]) for k in SPEC['layers']]
            assert torch.equal(states[-1],output.last_hidden_state)
            del captured,hooks,base"""
assert old in extract
extract = extract.replace(old, new)
extract = extract.replace(
    '            protocol_sha256=ctx["protocol_sha256"],\n        )',
    '            protocol_sha256=ctx["protocol_sha256"],\n            encoder_sha256=token_identity["encoder_sha256"],\n        )',
)
extract = extract.replace(
    '                assert str(prior["protocol_sha256"]) == ctx["protocol_sha256"]',
    '                assert str(prior["protocol_sha256"]) == ctx["protocol_sha256"]\n                assert str(prior["encoder_sha256"]) == token_identity["encoder_sha256"]',
)
old = """                assert (
                    np.linalg.norm(
                        axes[-1].T @ axes[-1] - vh[:8].numpy().T @ vh[:8].numpy()
                    )
                    < 0.05
                )"""
new = """                cross=axes[-1]@vh[:8].numpy().T
                assert max(0.,16.-2.*np.sum(cross.astype(float)**2))**.5 < .05"""
assert old in extract
extract = extract.replace(old, new)
extract = extract.replace("if i % 100 == 0:", "if i % 25 == 0:")
extract = extract.replace(
    "            frozen_encoder=True,",
    '            frozen_encoder=True,\n            encoder_sha256=token_identity["encoder_sha256"],\n            layers=SPEC["layers"],\n            hidden_size=5120,',
)
s = s[:start] + extract + s[end:]
s = s.replace(
    '    fields = ["mean", "axes", "eigen", "spectra", "ranks"]',
    """    encoder_sha=digest(CHECKPOINT)
    fields = ["mean", "axes", "eigen", "spectra", "ranks"]""",
)
s = s.replace(
    '            assert str(a["protocol_sha256"]) == ctx["protocol_sha256"]',
    '            assert str(a["protocol_sha256"]) == ctx["protocol_sha256"]\n            assert str(a["encoder_sha256"]) == encoder_sha',
)
# That replacement is specific to load_features in the original; the affinity cache uses a different indent.
s = s.replace(
    "def metrics(y, probabilities):\n",
    """def metrics(y, probabilities):
    probabilities=np.asarray(probabilities,dtype=np.float64)
    probabilities=probabilities/probabilities.sum(1,keepdims=True)
""",
)
# Store the original clean LoRA classification head as an additional descriptive reference.
s = s.replace(
    "    table = pd.DataFrame(rows)",
    """    ck=torch.load(CHECKPOINT,map_location='cpu',weights_only=False)
    encoder_head=Head(5120);encoder_head.load_state_dict(ck['head']);encoder_head.eval()
    raw_means=np.stack([np.load(OUT/'features'/f'{int(i):04d}.npz',allow_pickle=False)['mean'][-1] for i in held])
    with torch.inference_mode():
        reference_probabilities=encoder_head(torch.tensor(raw_means)).softmax(1).numpy()
    reference=dict(metrics=metrics(ctx['y'][held],reference_probabilities),
                   selected_step=ck['step'],scope='Original clean LoRA head; not the PCA/FC controls')
    save_json(OUT/'clean_qwen_head.json',reference)
    save_npz(OUT/'clean_qwen_head_predictions.npz',probabilities=reference_probabilities,
             ids=ctx['frame'].id.iloc[held].to_numpy(dtype=str),labels=np.array(ctx['labels']),targets=ctx['y'][held])
    table = pd.DataFrame(rows)""",
)
s = replace_function(
    s,
    "run_campaign",
    """
def run_campaign(preflight_only=False):
    with campaign_lock():
        try:
            ctx=setup()
            status('preflight')
            cpu_checks()
            if not (OUT/'lora_preflight.json').exists():lora_preflight(ctx)
            if preflight_only:
                status('preflight_passed');return
            record=train_encoder(ctx)
            ctx['encoder_sha256']=record['checkpoint_sha256']
            if not (OUT/'gpu_preflight.json').exists():extract(ctx,preflight_only=True)
            if not (OUT/'features/manifest.json').exists():extract(ctx)
            data=load_features(ctx)
            geometry,trajectory=prepare_geometry(ctx,data)
            affinity=local_affinities(ctx,data)
            status('fitting',feature_rows=len(data['mean']))
            chosen=fit_all(ctx,data,geometry,trajectory,affinity)
            table=evaluate_all(ctx,chosen)
            status('complete',families=len(table),total_trials=sum(len(v) for v in
                json.loads((OUT/'selections.json').read_text())['all_trials'].values()))
            return table
        except BaseException as error:
            status('interrupted' if isinstance(error,KeyboardInterrupt) else 'error',error=repr(error))
            raise
""",
)
lora = (
    (HERE / "lora.py")
    .read_text()
    .replace(
        "started=time.monotonic();stop_reason='max_budget_not_converged'",
        "started=time.monotonic();stop_reason='max_budget_not_converged';current=first",
    )
)
# The affinity cache carries protocol identity; encoder identity is checked per source feature.
a = s.index("def local_affinities(")
b = s.index("\ndef class_scores", a)
block = s[a:b].replace(
    '            assert str(a["encoder_sha256"]) == encoder_sha\n', ""
)
s = s[:a] + block + s[b:]
s += "\n\n" + lora
ast.parse(s)
path = HERE / "core.py"
if (ROOT / "outputs/pca_qwen_lora_v1/encoder/resume.pt").exists():
    raise RuntimeError("Do not rebuild an active campaign")
path.write_text(s)
print(path)
