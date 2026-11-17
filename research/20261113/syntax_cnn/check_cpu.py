"""Check the new branch with a tiny fake encoder, without using the occupied GPU."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F

torch.set_num_threads(2)
HERE = Path(__file__).parent

class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(32, 768)
        self.linear = nn.Linear(768, 768)

    def get_input_embeddings(self):
        return self.embedding

    def forward(self, inputs_embeds, attention_mask):
        return SimpleNamespace(last_hidden_state=self.linear(inputs_embeds))

class AutoModel:
    @staticmethod
    def from_pretrained(*args, **kwargs):
        return TinyEncoder()

ARMS = ['syntax', 'pos_control', 'text_control', 'syntax_only']
POS_VOCAB_SIZE = 8
SYNTAX_VOCAB_SIZE = 12
COMMON = dict(max_length=384)
source = (HERE/'embedded_extension.py').read_text()
for node in ast.parse(source).body:
    if getattr(node, 'name', None) in ['DeepModel', 'HybridModel', 'initial_hash']:
        exec(compile(ast.Module(body=[node], type_ignores=[]), str(HERE/'embedded_extension.py'), 'exec'))

models = {}
for arm in ARMS:
    torch.manual_seed(44)
    models[arm] = HybridModel(SimpleNamespace(hidden_size=768), arm, 'fake').eval()
assert len({initial_hash(model) for model in models.values()}) == 1
for name, p in models['syntax'].named_parameters():
    if name.startswith(('convs.', 'attention.', 'cnn_', 'summary')):
        for arm in ['pos_control', 'text_control']:
            assert torch.equal(p, dict(models[arm].named_parameters())[name]), name

for length in [2, 17]:
    batch = dict(input_ids=torch.randint(1, 32, (2, length)), attention_mask=torch.ones(2, length, dtype=torch.long),
        numeric=torch.zeros(2, 129), pos_ids=torch.randint(1, 8, (2, length)),
        syntax_ids=torch.randint(1, 12, (2, length, 4)))
    padded = dict(batch)
    for key in ['input_ids', 'attention_mask', 'pos_ids']:
        padded[key] = F.pad(batch[key], (0, 8))
    padded['syntax_ids'] = F.pad(batch['syntax_ids'], (0, 0, 0, 8))
    with torch.no_grad():
        for model in models.values():
            assert torch.allclose(model(**batch)[0], model(**padded)[0], atol=2e-5, rtol=2e-4)
        zero = dict(batch, pos_ids=torch.zeros_like(batch['pos_ids']), syntax_ids=torch.zeros_like(batch['syntax_ids']))
        ref = models['text_control'](**zero)[0]
        for arm in ['syntax', 'pos_control']:
            assert torch.allclose(models[arm](**zero)[0], ref, atol=2e-5, rtol=2e-4)
        pos = dict(batch, syntax_ids=torch.zeros_like(batch['syntax_ids']))
        assert torch.allclose(models['syntax'](**pos)[0], models['pos_control'](**pos)[0], atol=2e-5, rtol=2e-4)
        models['syntax'].cnn_weight = 0.
        assert torch.allclose(models['syntax'](**batch)[0], models['syntax_only'](**batch)[0], atol=2e-5, rtol=2e-4)
        models['syntax'].cnn_weight = .25

# Full visible prefix plus extra padding must fit the positional buffer.
with torch.no_grad():
    x = torch.randn(1, 384, 384)
    mask = torch.ones(1, 384, dtype=torch.bool)
    model = models['syntax']
    assert torch.allclose(model.convolutional_scores(x, mask),
        model.convolutional_scores(F.pad(x, (0, 0, 0, 8)), F.pad(mask, (0, 8))), atol=2e-5, rtol=2e-4)

for arm, model in models.items():
    model.train()
    F.cross_entropy(model(**batch)[0], torch.tensor([0, 1])).backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters()), arm
    if model.use_cnn:
        assert all(conv.weight.grad.abs().max() > 0 for conv in model.convs)
    if model.arm == 'syntax':
        assert model.syntax_alpha.grad.abs() > 0
        assert all(e.weight.grad.abs().max() > 0 for e in model.syntax_embeddings)

record = dict(status='passed', encoder='tiny fake encoder on CPU, not ModernBERT',
    checked=['shared initialization', 'CNN initialization', 'zero-feature controls', 'disabled CNN control',
             'short input', '384-token prefix', 'padding invariance', 'finite gradients in all four arms'],
    gpu_training_started=False)
(HERE/'cpu_check.json').write_text(json.dumps(record, indent=2)+'\n')
print(json.dumps(record))
