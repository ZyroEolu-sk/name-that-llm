"""Install an audited, notebook-embedded compatibility fix; retain historical hashes."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
path = ROOT / 'notebooks/convergencia/mezclas_originales.ipynb'
book = json.loads(path.read_text())
engine = (Path(__file__).parent / 'engine.py').read_text()
tree = ast.parse(engine)
node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'inputs_for')
source = ast.get_source_segment(engine, node)
old = "lens=torch.as_tensor(np.array(ctx['lengths'][ix]),device=device)"
new = "lens=torch.as_tensor(np.array(ctx['lengths'][ix]),dtype=torch.long,device=device)"
assert source.count(old) == 1
fixed = source.replace(old, new) + '\n'
train_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'train_to_plateau')
train_source = ast.get_source_segment(engine, train_node)
old_before = "before={n:p.detach().flatten()[:4096].float().cpu().clone() for n,p in watched}"
new_before = """audit_indices={n:p.grad.detach().flatten().abs().topk(min(4096,p.numel())).indices for n,p in watched}
                assert all(p.grad.detach().flatten()[audit_indices[n]].abs().max()>0 for n,p in watched)
                before={n:p.detach().flatten()[audit_indices[n]].float().cpu().clone() for n,p in watched}"""
assert train_source.count(old_before) == 1
train_source = train_source.replace(old_before,new_before)
train_source = train_source.replace("p.detach().flatten()[:4096].float().cpu()-before[n]",
                                    "p.detach().flatten()[audit_indices[n]].float().cpu()-before[n]")
train_source = train_source.replace("watched_parameter_changes=changes)",
                                    "watched_parameter_changes=changes,audit_selection='4096 largest absolute gradient coordinates',runtime_patch=RUNTIME_PATCH)")
fixed += '\n' + train_source + '\n'
digest = hashlib.sha256(fixed.encode()).hexdigest()
patch = dict(id='splice_lengths_int64_20261111', function_sha256=digest,
             original_engine_sha256=book['metadata']['name_that_llm']['engine_sha256'],
             change='Cast cached uint16 lengths to torch.long before attention mask comparison.',
             gradient_audit='Check actual updates at nonzero gradient coordinates instead of unused embedding prefix',
             scope='Token values, masks, sampling, optimizer, losses and stopping policy unchanged')
cell_source = ('# Compatibility repair recorded separately from the historical engine.\n' + fixed +
               '\nRUNTIME_PATCH = ' + repr(patch) + '\n' +
               "save_json(CAMPAIGN/'splice_runtime_patch.json', RUNTIME_PATCH)\n")
if not any(c.get('id') == 'splice-dtype-repair' for c in book['cells']):
    index = next(i for i,c in enumerate(book['cells']) if c['cell_type']=='code' and 'JOBS = ' in ''.join(c['source']))
    book['cells'].insert(index, dict(cell_type='code', id='splice-dtype-repair', metadata={},
                                    execution_count=None, outputs=[], source=cell_source.splitlines(True)))
else:
    cell = next(c for c in book['cells'] if c.get('id') == 'splice-dtype-repair')
    cell.update(source=cell_source.splitlines(True),execution_count=None,outputs=[])
book['metadata']['name_that_llm']['runtime_patch'] = patch
path.write_text(json.dumps(book, ensure_ascii=False, indent=1) + '\n')
(ROOT/'reports/convergence_splice_dtype_repair_20261111.json').write_text(json.dumps(patch, indent=2)+'\n')
print(json.dumps(patch))
