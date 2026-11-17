"""Build a self-contained source from a pinned historical implementation and explicit hooks."""
import hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).parent
source=(ROOT/'research/20261114/pca_qwen/core.py').read_text()
replacements={
 'model = nn.Linear(x.shape[1], 18) if "_linear_" in name else Head(x.shape[1])':
 'model = follow_head(name, x.shape[1])',
 '''logits = qwen_readout(model, head, tokens, ix, tokenizer)
            loss = nn.functional.cross_entropy(
                logits, torch.tensor(ctx["y"][ix], device="cuda"), weight=weights
            )''':
 '''logits = None  # training_objective performs one or two complete forward passes.
            loss = training_objective(model, head, tokens, ix, tokenizer,
                torch.tensor(ctx["y"][ix], device="cuda"), weights)''',
 '''logits = qwen_readout(model, head, tokens, longest, tokenizer)
    loss = nn.functional.cross_entropy(
        logits, torch.tensor(ctx["y"][longest], device="cuda")
    )''':
 '''logits = None
    loss = training_objective(model, head, tokens, longest, tokenizer,
        torch.tensor(ctx["y"][longest], device="cuda"))''',
 '''predicted = qwen_readout(model, head, tokens, longest, tokenizer)
        objective = nn.functional.cross_entropy(
            predicted, torch.tensor(ctx["y"][longest], device="cuda")
        )''':
 '''objective = training_objective(model, head, tokens, longest, tokenizer,
            torch.tensor(ctx["y"][longest], device="cuda"))''',
}
for a,b in replacements.items():
 assert source.count(a)==1,a
 source=source.replace(a,b)
source += '\n\n'+(HERE/'extension.py').read_text()
path=HERE/'core.py'
protocol=ROOT/'outputs/qwen_followup_gpu_v1/protocol.json'
if protocol.exists():
 import json
 assert json.loads(protocol.read_text())['source_sha256']==hashlib.sha256(source.encode()).hexdigest(),'Immutable launched protocol'
path.write_text(source)
print(path)
