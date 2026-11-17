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
ROOT=HERE.parents[2]

class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding=nn.Embedding(32,768)
        self.layers=nn.ModuleList([nn.Sequential(nn.Linear(768,8),nn.GELU(),nn.Dropout(.1),nn.Linear(8,768)) for _ in range(22)])
        self.final_norm=nn.LayerNorm(768)
    def get_input_embeddings(self):return self.embedding
    def forward(self,inputs_embeds,attention_mask):
        x=inputs_embeds
        for layer in self.layers:x=x+.05*layer(x)
        return SimpleNamespace(last_hidden_state=self.final_norm(x))

class AutoModel:
    @staticmethod
    def from_pretrained(*args,**kwargs):return TinyEncoder()

ARMS=['syntax','pos_control','text_control','syntax_only']
FT_ARMS=['last4','head_only','full']
POS_VOCAB_SIZE=8
SYNTAX_VOCAB_SIZE=12
COMMON=dict(max_length=384)
for p,names in [(HERE.parent/'syntax_cnn/embedded_extension.py',['DeepModel','HybridModel']),
                (HERE/'extension.py',['ScopeModel','parameter_counts'])]:
    for node in ast.parse(p.read_text()).body:
        if getattr(node,'name',None) in names:
            exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'))

torch.manual_seed(20)
batch=dict(input_ids=torch.randint(1,32,(2,12)),attention_mask=torch.ones(2,12,dtype=torch.long),
    numeric=torch.zeros(2,129),pos_ids=torch.randint(1,8,(2,12)),syntax_ids=torch.randint(1,12,(2,12,4)))
hashes=[];reference=None;records={}
for arm in FT_ARMS:
    torch.manual_seed(44)
    model=ScopeModel(SimpleNamespace(hidden_size=768),arm,'fake').eval()
    digest=hashlib.sha256()
    for p in model.parameters():digest.update(p.detach().numpy().tobytes())
    hashes.append(digest.hexdigest())
    with torch.no_grad():
        result=model(**batch)[0]
        if reference is None:reference=result.clone()
        else:assert torch.equal(result,reference)
    frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
    model.train()
    for i,layer in enumerate(model.backbone.layers):
        expected=arm=='full' or (arm=='last4' and i>=18)
        assert layer.training==expected
        assert all(p.requires_grad==expected for p in layer.parameters())
    optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-4)
    F.cross_entropy(model(**batch)[0],torch.tensor([0,1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters() if p.requires_grad)
    assert all(p.grad is None for p in model.parameters() if not p.requires_grad)
    assert model.pos_embeddings.weight.grad.abs().max()>0
    assert model.syntax_alpha.grad.abs()>0
    before=model.pos_embeddings.weight.detach().clone()
    optimizer.step()
    assert not torch.equal(before,model.pos_embeddings.weight)
    assert all(torch.equal(p,frozen[n]) for n,p in model.named_parameters() if n in frozen)
    records[arm]=parameter_counts(model)
    del model,optimizer
assert len(set(hashes))==1
record=dict(status='passed',test_encoder='tiny CPU encoder with 22 blocks, not pretrained ModernBERT',
    identical_initial_weights_and_logits=True,frozen_weights_unchanged_after_step=True,
    pos_syntax_gradients_cross_frozen_encoder=True,train_eval_modes_correct=True,counts=records)
(HERE/'cpu_check.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record))
