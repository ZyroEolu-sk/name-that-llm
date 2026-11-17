import importlib.util,json,tempfile
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).parent
spec=importlib.util.spec_from_file_location('follow',HERE/'core.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch.manual_seed(44)
# Heads: masking, gradients, and identical baseline component.
base=m.Head(16).eval()
h=torch.randn(2,13,16);valid=torch.ones(2,13,dtype=torch.bool);valid[1,8:]=False
for mode in ['attention_pool','cnn_attention']:
 head=m.TokenPoolHead(base,mode,width=16).eval()
 a=head(h,valid);changed=h.clone();changed[1,8:]=10000
 b=head(changed,valid)
 torch.testing.assert_close(a,b)
 if mode=='cnn_attention':
  mean=(h*valid[:,:,None]).sum(1)/valid.sum(1,keepdim=True)
  torch.testing.assert_close(a,base(mean))
 head.train();loss=head(h.requires_grad_(),valid).square().sum();loss.backward()
 assert torch.isfinite(h.grad).all()
# R-Drop both branches receive gradients; equal branches recover CE.
p=torch.randn(5,18,requires_grad=True);q=torch.randn(5,18,requires_grad=True);y=torch.arange(5)
loss=m.rdrop_objective(p,q,y);loss.backward();assert p.grad.abs().sum()>0 and q.grad.abs().sum()>0
assert torch.allclose(m.rdrop_objective(p,p,y),torch.nn.functional.cross_entropy(p,y))
# Contrast directions do not depend on common prompt offsets; verify covariance eigenvector.
rng=np.random.default_rng(4);x=rng.normal(size=(24,2,12)).astype(np.float32);targets=np.tile(np.arange(3),8);prompts=np.repeat(np.arange(8),3)
pc,mean,count=m.contrast_directions(x,targets,prompts)
shift=rng.normal(size=(8,2,12)).astype(np.float32)
pc2,mean2,_=m.contrast_directions(x+shift[prompts],targets,prompts)
np.testing.assert_allclose(np.abs(np.einsum('cld,cld->cl',pc,pc2)),1,atol=1e-5)
for c in range(3):
 delta=np.stack([x[i]-x[(prompts==prompts[i])&(targets!=c)].mean(0) for i in np.flatnonzero(targets==c)])
 _,_,v=np.linalg.svd(np.concatenate([delta[:,0],-delta[:,0]]),full_matrices=False)
 assert abs(pc[c,0]@v[0])>1-1e-5
# Signed CAM exactly reconstructs the contrast; independent of invalid padding.
states=[torch.randn(1,11,16) for _ in range(8)];valid=torch.ones(1,11,dtype=torch.bool);valid[0,-3:]=False
linear=torch.nn.Linear(128,18)
logits=m.eight_logits(states,valid,linear)
cam=m.signed_cam(states,valid,linear,0,1)
torch.testing.assert_close(cam.sum()+linear.bias[0]-linear.bias[1],logits[0,0]-logits[0,1],atol=1e-5,rtol=1e-5)
assert not cam[:,-3:].any()
# IG linear analytic answer and completeness.
e=torch.randn(1,7,5);w=torch.randn(35,18)
attr,diag=m.integrated_gradients(e,lambda z:z.flatten(1)@w,0,1,16)
expected=(e*(w[:,0]-w[:,1]).reshape(1,7,5)).sum(-1)[0]
torch.testing.assert_close(attr,expected,atol=1e-5,rtol=1e-5)
assert abs(diag['completeness_residual'])<1e-4
# Check CPU optimizer/RNG resume for ALL newly introduced stochastic heads.
for name in ['control_eight_linear','learned_layer_mix','layer_dropout','supervised_bottleneck']:
 torch.manual_seed(44);head=m.follow_head(name,64);opt=torch.optim.AdamW(head.parameters());x=torch.randn(12,64);y=torch.arange(12)
 def update():
  opt.zero_grad();loss=torch.nn.functional.cross_entropy(head(x),y);loss.backward();opt.step();return loss.item()
 update();import copy
 saved=copy.deepcopy((head.state_dict(),opt.state_dict(),torch.get_rng_state()))
 a=update();expected=copy.deepcopy(head.state_dict())
 head.load_state_dict(saved[0]);opt.load_state_dict(saved[1]);torch.set_rng_state(saved[2]);b=update()
 assert a==b
 for k,v in head.state_dict().items():assert torch.equal(v,expected[k])
# The inference cache is aligned with the expected source holdout.
with np.load(m.PREVIOUS/'clean_qwen_head_predictions.npz') as a:print('SOURCE_HOLDOUT_KEYS',a.files)
report=dict(passed=True,masked_heads=True,rdrop_gradients=True,contrast_prompt_invariance=True,
 contrast_svd_agreement=True,cam_reconstruction=True,ig_analytic=True,cpu_resume_exact=True)
(HERE/'checks.json').write_text(json.dumps(report,indent=2)+'\n');print(report)
