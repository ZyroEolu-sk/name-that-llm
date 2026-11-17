"""Replay the failed window in an isolated output; preserve the production checkpoint."""
from pathlib import Path
from datetime import datetime,timezone
import importlib.util,json,hashlib,shutil,traceback,inspect,os
ROOT=Path(__file__).resolve().parents[3];SOURCE=ROOT/'research/20261117/augmentation_no_glm/core.py'
OUT=ROOT/'outputs/augmentation_no_glm_diagnostic_v1'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,value):
 p=OUT/name;t=p.with_suffix('.tmp');t.write_text(json.dumps(value,indent=2)+'\n');t.replace(p)
class ProbeComplete(Exception):pass

def main():
 assert not OUT.exists();OUT.mkdir(parents=True);(OUT/'encoder').mkdir()
 original=ROOT/'outputs/augmentation_no_glm_v1/natural/encoder/resume.pt'
 frozen_sha=sha(original);shutil.copy2(original,OUT/'encoder/resume.pt')
 spec=importlib.util.spec_from_file_location('glm_failure_probe',SOURCE);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
 ctx=m.configure_augmentation(m.augmentation_context(),'natural')
 m.OUT=OUT;m.ENCODER_PATH=OUT/'encoder';names={};step_info={}
 original_factory=m.new_lora
 def factory(training):
  model,head,tokenizer=original_factory(training)
  names.update({id(p):'encoder.'+name for name,p in model.named_parameters()})
  names.update({id(p):'head.'+name for name,p in head.named_parameters()})
  return model,head,tokenizer
 m.new_lora=factory
 original_sampler=m.sampler_indices
 def sampler(context,step):
  if step>=80:raise ProbeComplete('Reached step80 without reproducing failure')
  indices=original_sampler(context,step);step_info.update(step=step+1,ids=context['frame'].id.iloc[indices].tolist(),labels=context['frame'].model.iloc[indices].tolist())
  return indices
 m.sampler_indices=sampler
 original_clip=m.nn.utils.clip_grad_norm_
 def clip(parameters,*args,**kwargs):
  params=list(parameters);bad=[];norms=[];maximum=0.;norm32=[]
  for p in params:
   if p.grad is None:continue
   g=p.grad.detach()
   finite=bool(m.torch.isfinite(g).all())
   if not finite:bad.append(dict(name=names.get(id(p),'unknown'),nan=int(m.torch.isnan(g).sum()),inf=int(m.torch.isinf(g).sum())))
   else:
    norms.append(float(m.torch.linalg.vector_norm(g.double())))
    norm32.append(m.torch.linalg.vector_norm(g))
    maximum=max(maximum,float(g.abs().max()))
  norm64=sum(n*n for n in norms)**.5
  total32=float(m.torch.linalg.vector_norm(m.torch.stack(norm32))) if norm32 else 0.
  record=dict(utc=datetime.now(timezone.utc).isoformat(),**step_info,nonfinite_parameters=bad,norm_float64=norm64,norm_float32=total32,max_abs_gradient=maximum)
  with (OUT/'gradient_trace.jsonl').open('a') as f:f.write(json.dumps(record)+'\n')
  save('state.json',record);print(json.dumps({k:v for k,v in record.items() if k not in ['ids','labels','nonfinite_parameters']},allow_nan=True),flush=True)
  if bad or not m.math.isfinite(total32):
   save('failure.json',record);raise ProbeComplete('Reproduced nonfinite gradients or norm; no optimizer step applied')
  return original_clip(params,*args,**kwargs)
 m.nn.utils.clip_grad_norm_=clip
 try:
  with m.follow_lock('gpu'),m.follow_gpu_lock():m.train_encoder(ctx)
 except ProbeComplete as e:save('result.json',dict(status='diagnostic_complete',reason=str(e),failure_reproduced=(OUT/'failure.json').exists(),source_checkpoint_sha256=frozen_sha,original_checkpoint_unchanged=sha(original)==frozen_sha))
 finally:m.nn.utils.clip_grad_norm_=original_clip
 assert sha(original)==frozen_sha
 print((OUT/'result.json').read_text(),flush=True)
if __name__=='__main__':
 try:main()
 except BaseException as e:
  if OUT.exists():save('error.json',dict(error=repr(e),traceback=traceback.format_exc()))
  raise
