"""Numerical checks with a small encoder; no fit or GPU use."""
import ast
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
HERE=Path(__file__).parent
class Encoder(nn.Module):
    def __init__(self):
        super().__init__();self.embedding=nn.Embedding(32,768)
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(768,8),nn.GELU(),nn.Linear(8,768)) for _ in range(22)])
        self.final_norm=nn.LayerNorm(768)
    def get_input_embeddings(self):return self.embedding
    def forward(self,inputs_embeds,attention_mask,output_hidden_states=False):
        h=inputs_embeds;states=[h]
        for layer in self.layers:h=h+.05*layer(h);states.append(h)
        return SimpleNamespace(last_hidden_state=self.final_norm(h),hidden_states=tuple(states))
class AutoModel:
    @staticmethod
    def from_pretrained(*args,**kwargs):return Encoder()

ARMS=['syntax','pos_control','text_control','syntax_only']
COMMON=dict(max_length=384,label_smoothing=.05)
POS_VOCAB_SIZE=8;SYNTAX_VOCAB_SIZE=12;GROUP_VOCAB_SIZE=6
IDEAS=['control','attention_pool','layer_mix','syntax_groups','rdrop','dilated_cnn','label_dropout']
SPEC=dict(layer_indices=[16,18,20,22],group_residual_weight=.1,cnn_dilations=[1,2,2,3],label_dropout_probability=.2,rdrop_lambda=1.)
for path,names in [(HERE.parent/'syntax_cnn/embedded_extension.py',['DeepModel','HybridModel','initial_hash']),
                   (HERE/'extension.py',['IdeasModel','training_loss'])]:
    for node in ast.parse(path.read_text()).body:
        if getattr(node,'name',None) in names:exec(compile(ast.Module(body=[node],type_ignores=[]),str(path),'exec'))

torch.manual_seed(123)
batch=dict(input_ids=torch.randint(1,32,(2,17)),attention_mask=torch.ones(2,17,dtype=torch.long),
    numeric=torch.zeros(2,129),pos_ids=torch.randint(1,8,(2,17)),syntax_ids=torch.randint(1,12,(2,17,4)),
    group_starts=torch.tensor([[0,0,8],[0,0,8]]),group_ends=torch.tensor([[17,8,17],[17,8,17]]),
    group_labels=torch.tensor([[1,2,3],[1,2,3]]),group_valid=torch.ones(2,3,dtype=torch.bool),
    group_roots=torch.tensor([[True,False,False],[True,False,False]]),
    group_children=torch.tensor([[[0,.5,.5],[0,0,0],[0,0,0]]]*2))
models={};hashes=[]
for arm in IDEAS:
    torch.manual_seed(44);m=IdeasModel(SimpleNamespace(hidden_size=768),arm,'fake').eval()
    hashes.append(initial_hash(m));models[arm]=m
assert len(set(hashes))==1
with torch.no_grad():
    ref=models['control'](**batch)[0]
    for arm,m in models.items():
        p=dict(batch)
        for key in ['input_ids','pos_ids','attention_mask']:p[key]=F.pad(batch[key],(0,8))
        p['syntax_ids']=F.pad(batch['syntax_ids'],(0,0,0,8))
        assert torch.allclose(m(**batch)[0],m(**p)[0],atol=2e-5,rtol=2e-4),arm
    for arm in ['rdrop','label_dropout']:assert torch.equal(models[arm](**batch)[0],ref)
    m=models['attention_pool'];m.pool_score[-1].weight.zero_()
    assert torch.allclose(m(**batch)[0],ref,atol=2e-5,rtol=2e-4)
    m=models['layer_mix'];m.layer_weights.fill_(-100);m.layer_weights[-1]=100
    assert torch.allclose(m(**batch)[0],ref,atol=2e-5,rtol=2e-4)
    m=models['syntax_groups'];changed=dict(batch,group_children=torch.zeros_like(batch['group_children']))
    assert not torch.allclose(m(**batch)[0],m(**changed)[0],atol=1e-6)
    for length in [2,384]:
        x=torch.randn(1,length,384);mask=torch.ones(1,length,dtype=torch.bool)
        m=models['dilated_cnn']
        assert torch.allclose(m.convolutional_scores(x,mask),m.convolutional_scores(F.pad(x,(0,0,0,8)),F.pad(mask,(0,8))),atol=2e-5,rtol=2e-4)
targets=torch.tensor([0,1]);weights=torch.ones(18)
# R-Drop must reduce to CE when dropout is disabled and both passes agree.
m=models['rdrop']
assert torch.allclose(training_loss(m,batch,targets,weights),F.cross_entropy(m(**batch)[0],targets,label_smoothing=.05),atol=1e-6)
for arm,m in models.items():
    m.train();loss=training_loss(m,batch,targets,weights);loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters()),arm
record=dict(status='passed',scope='CPU small encoder, not a full pretrained-model fit',
    checks=['shared initialization','padding invariance all arms','uniform attention equals mean',
        'last-layer mixture equals control','parent edges affect group predictions','dilated CNN short/full inputs',
        'R-Drop reduces to CE without dropout','finite gradients in all arms'])
(HERE/'cpu_check.json').write_text(json.dumps(record,indent=2)+'\n');print(json.dumps(record))
