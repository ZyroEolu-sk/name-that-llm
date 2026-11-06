"""Package a private, Kaggle-only three-row likelihood compatibility check."""
from pathlib import Path
import ast
import json
import nbformat as nbf


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'target60'
WORKER = HERE.parent / 'reliable_ensemble/likelihood_refiner.py'


def main():
    source = WORKER.read_text()
    ast.parse(source, filename='likelihood_refiner.py')
    previous = json.loads((PREVIOUS / 'target60.ipynb').read_text())
    runtime = ''.join(previous['cells'][1]['source'])
    runtime = 'from pathlib import Path\nassert Path("/kaggle/input").is_dir(), "Run only on Kaggle"\n' + runtime
    intro = '''# Name That LLM · Private likelihood compatibility check

This private notebook executes **only on Kaggle, on two T4 GPUs**, with Internet
disabled. It checks the verified ATLAS worker on exactly the three public sample
test rows. It is not an accuracy evaluation and does not produce a competition
submission. The input class probabilities are deliberately uniform placeholders
for the worker API; they are not predictions or an ensemble.

The worker verifies the source, bundle, checkpoint and adapter hashes; loads the
Qwen3-8B-Base model; evaluates all three rows; checks label alignment and normalized
finite probabilities; and records GPU inference duration and any OOM retries.
The worker allowance is 1,800 seconds. No `submission.parquet` is generated.

ATLAS component: [Joseph Adamski](https://www.kaggle.com/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1),
adapter/documentation CC BY-SA 4.0, Python implementation Apache 2.0. The model
was fitted on all official training rows and has no independent OOF validation.
Qwen3-8B-Base is licensed Apache 2.0. Official data retain the competition terms.
'''
    prepare = '''import json
import numpy as np
import pandas as pd

ROOT = Path('/kaggle/working/likelihood_smoke')
ROOT.mkdir(parents=True, exist_ok=True)
input_root = Path('/kaggle/input')
official = [p for p in [input_root / 'competitions/name-that-llm', input_root / 'name-that-llm'] if (p / 'test.csv').is_file()]
assert len(official) == 1, official
test_csv = official[0] / 'test.csv'
test = pd.read_csv(test_csv, dtype=str, keep_default_na=False)
assert len(test) == 3, 'This compatibility check only accepts the three visible sample rows.'
assert test.id.is_unique and set(test.columns) == {'id', 'text'}
bundle_paths = list(input_root.rglob('atlas_bundle.json'))
assert len(bundle_paths) == 1, bundle_paths
labels = json.loads(bundle_paths[0].read_text())['labels']
assert len(labels) == 18 and len(set(labels)) == 18
probabilities = np.full((3, 18), 1 / 18, dtype=np.float64)
np.savez_compressed(ROOT / 'uniform_api_placeholders.npz', ids=test.id.to_numpy(dtype=str),
                    labels=np.array(labels), probabilities=probabilities)
print('API placeholders only: uniform class probabilities for 3 public sample rows.')
'''
    write_source = '(ROOT / "likelihood_refiner.py").write_text(' + repr(source) + ', encoding="utf-8")\n'
    run = '''command = [sys.executable, '-u', str(ROOT / 'likelihood_refiner.py'),
           '--texts-csv', str(test_csv), '--base-probabilities', str(ROOT / 'uniform_api_placeholders.npz'),
           '--output-dir', str(ROOT / 'atlas'), '--budget-seconds', '1800', '--margin', '0.4']
process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in process.stdout:
    print(line, end='', flush=True)
if process.wait() != 0:
    raise RuntimeError('ATLAS compatibility check failed; inspect the log.')
'''
    verify = '''report = json.loads((ROOT / 'atlas/atlas_report.json').read_text())
assert report['processed_rows'] == 3 and report['artifacts_verified'] and report['model_loaded']
with np.load(ROOT / 'atlas/atlas_probabilities.npz', allow_pickle=False) as archive:
    assert archive['ids'].tolist() == test.id.tolist()
    assert archive['processed_mask'].tolist() == [True, True, True]
    assert archive['probabilities'].shape == (3, 18)
    assert np.isfinite(archive['probabilities']).all()
    np.testing.assert_allclose(archive['probabilities'].sum(1), 1, atol=1e-6)
    print('Sample-only probability shape:', archive['probabilities'].shape)
assert not Path('/kaggle/working/submission.parquet').exists()
summary = {'status': 'complete', 'purpose': 'compatibility only; no accuracy evaluation',
           'rows': 3, 'placeholder_base_probabilities': 'uniform',
           'competition_submission_performed': False, 'atlas': report}
(ROOT / 'smoke_summary.json').write_text(json.dumps(summary, indent=2) + '\\n')
print('SMOKE_COMPLETE', json.dumps(summary))
'''
    cells = [nbf.v4.new_markdown_cell(intro)]
    cells.extend(nbf.v4.new_code_cell(text) for text in [runtime, prepare, write_source, run, verify])
    notebook = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    for i, cell in enumerate(cells):
        if cell.cell_type == 'code':
            ast.parse(cell.source, filename=f'smoke-cell-{i}')
    nbf.validate(notebook)
    nbf.write(notebook, HERE / 'likelihood_smoke.ipynb')
    metadata = json.loads((PREVIOUS / 'kernel-metadata.json').read_text())
    metadata.update(id='kai0806dr/name-that-llm-private-likelihood-check',
                    title='Name That LLM Private Likelihood Check',
                    code_file='likelihood_smoke.ipynb', is_private=True,
                    enable_gpu=True, enable_internet=False,
                    dataset_sources=['josephadamski91/ntl-atlas-qwen3-8b-v1'],
                    model_sources=['qwen-lm/qwen-3/Transformers/8b-base/1'],
                    kernel_sources=['kai0806dr/name-that-llm-offline-runtime/1'],
                    competition_sources=['name-that-llm'])
    assert metadata['is_private'] is True and metadata['enable_internet'] is False
    (HERE / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Packaged private Kaggle-only compatibility check; no local inference.')


if __name__ == '__main__':
    main()
