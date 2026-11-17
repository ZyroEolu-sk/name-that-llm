"""Build code-only continuation notebooks using existing Kaggle outputs as inputs."""
import ast
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
for seed in [42,43]:
    source = ROOT/f'notebooks/kaggle/convergence_originals_seed{seed}'
    book = json.loads((source/'train.ipynb').read_text())
    cells = []
    for c in book['cells']:
        text = ''.join(c['source'])
        if c['cell_type'] == 'code' and text.startswith('notebook_run('):
            jobs = ast.literal_eval(ast.parse(text).body[0].value.args[0])
            if jobs[0]['arm'] not in ['cnn','conv_transformer','subspace']:
                continue
        if c['cell_type'] == 'code':
            c['outputs'] = []
            c['execution_count'] = None
        cells.append(c)
    setup = f'''# Resume only the incomplete CNN and run the two remaining arms.
# Source is the previous Kaggle session, trained exclusively on official originals.
import json, shutil, hashlib
from pathlib import Path
seed = {seed}
roots = list(Path('/kaggle/input').rglob('originals/cnn_seed'+str(seed)+'/resume.pt'))
assert len(roots)==1, f'Expected one prior CNN checkpoint, found {{len(roots)}}; do not restart from scratch'
source = roots[0].parents[1]
target = Path('/kaggle/working/outputs/ideas_convergence_v1/originals')
target.mkdir(parents=True,exist_ok=True)
shutil.copy2(source/'protocol.json',target/'protocol.json')
for arm in ['control','style','memory','triplet','cnn']:
    folder = source/f'{{arm}}_seed{{seed}}'
    dest = target/folder.name
    dest.mkdir(exist_ok=True)
    for p in folder.iterdir():
        if p.suffix in ['.json','.npz'] or (arm=='cnn' and p.name in ['resume.pt','selected.pt']):
            shutil.copy2(p,dest/p.name)
assert (target/f'cnn_seed{{seed}}'/'selected.pt').exists()
print('CONTINUATION_CHECKPOINT_COPIED', seed, flush=True)
'''
    # Place restoration after the dependency setup, before the training definitions/calls.
    index = next(i for i,c in enumerate(cells) if c['cell_type']=='code') + 1
    cells.insert(index,dict(cell_type='code',id=f'restore-seed{seed}',metadata={},execution_count=None,
                            outputs=[],source=setup.splitlines(True)))
    cells.insert(0,dict(cell_type='markdown',id=f'continuation-seed{seed}',metadata={},source=[
        f'# Continuación de originales, semilla {seed}\n\nSolo CNN desde checkpoint, CNN+atención y subespacio. Los cuatro ajustes completos se reutilizan. Si no está el checkpoint, se detiene sin reentrenar.\n']))
    book['cells'] = cells
    dest = ROOT/f'notebooks/kaggle/convergence_continue_seed{seed}_20261111'
    dest.mkdir(parents=True,exist_ok=True)
    (dest/'train.ipynb').write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
    meta = json.loads((source/'kernel-metadata.json').read_text())
    meta.update(id=f'shengkaizhu/ntl-convergence-continue-seed-{seed}-20261111',
                title=f'NTL Convergence Continue Seed {seed} 20261111',
                kernel_sources=[f'shengkaizhu/ntl-convergence-originals-seed-{seed}-v1'])
    (dest/'kernel-metadata.json').write_text(json.dumps(meta,indent=2)+'\n')
    print(dest)
