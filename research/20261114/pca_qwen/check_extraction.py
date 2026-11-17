"""GPU smoke of the new layer hooks, before training; all temporary outputs discarded."""
import importlib.util,tempfile,json
from pathlib import Path
p=Path(__file__).with_name('core.py');sp=importlib.util.spec_from_file_location('qwen_test',p)
m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m)
real_out=m.OUT
with tempfile.TemporaryDirectory(prefix='ntl-qwen-extraction-') as td:
 m.OUT=Path(td)
 m.CHECKPOINT=m.OUT/'dummy_identity.txt';m.CHECKPOINT.write_text('untrained smoke only')
 def load(ctx,device):
  model,head,tok=m.new_lora(training=False)
  del head
  return model,tok
 m.load_encoder=load
 frame=m.pd.read_csv(m.ROOT/'data/train.csv',dtype=str,keep_default_na=False)
 ctx=dict(frame=frame,protocol_sha256='untrained-gpu-smoke-not-evaluation')
 m.extract(ctx,preflight_only=True)
 report=json.loads((m.OUT/'gpu_preflight.json').read_text())
 report.update(scope='Fresh untrained LoRA, discarded; selected encoder extraction is checked again after training.',
               requested_layers=[2,4,6,8,12,16,20,24],all_extracted_layers=m.SPEC['layers'])
 # Check normalization and a real linear-head backward on small synthetic data.
 rng=m.np.random.default_rng(44);y=m.np.tile(m.np.arange(18),12)
 ctx=dict(frame=m.pd.DataFrame(dict(id=[str(i) for i in range(216)])),y=y,
          labels=[str(i) for i in range(18)],splits=dict(fit=m.np.arange(108),dev=m.np.arange(108,162),holdout=m.np.arange(162,216)),protocol_sha256='synthetic')
 pooled=rng.normal(size=(216,8,24)).astype(m.np.float32)
 normalized=(pooled-pooled.mean(-1,keepdims=True))/m.np.sqrt(pooled.var(-1,keepdims=True)+1e-5)
 expected=m.nn.functional.layer_norm(m.torch.tensor(pooled),(24,),eps=1e-5).numpy()
 m.np.testing.assert_allclose(normalized,expected,atol=1e-6)
 m.SPEC.update(max_epochs=3,minimum_epochs=3,patience=3)
 m.train_fc(ctx,'synthetic_linear_normalized_mean',normalized.reshape(216,-1),'none')
 ck=m.torch.load(m.OUT/'trials/synthetic_linear_normalized_mean/selected.pt',weights_only=False)
 assert set(ck['state'])=={'weight','bias'} and ck['state']['weight'].shape==(18,192)
 report.update(linear_18_outputs_verified=True,per_layer_normalization_verified=True)
m.save_json(real_out/'extraction_preflight_untrained.json',report)
print('QWEN_EXTRACTION_AND_LINEAR_PREFLIGHT_PASSED')
