"""Package a Kaggle-only latency/parity revision; preserve the v1 smoke builder."""
from pathlib import Path
import ast
import json
import nbformat as nbf


HERE = Path(__file__).resolve().parent
PREVIOUS = HERE.parent / 'target60'


def main():
    worker = (HERE.parent / 'reliable_ensemble/likelihood_refiner.py').read_text()
    diagnostic = (HERE / 'performance_check.py').read_text()
    for name, source in [('likelihood_refiner.py', worker), ('performance_check.py', diagnostic)]:
        ast.parse(source, filename=name)
    previous = json.loads((PREVIOUS / 'target60.ipynb').read_text())
    runtime = ''.join(previous['cells'][1]['source'])
    runtime = 'from pathlib import Path\nassert Path("/kaggle/input").is_dir(), "Run only on Kaggle"\n' + runtime
    intro = '''# Name That LLM · Private likelihood performance check · v2

This revision measures the runtime, GPU memory and numerical parity of two
ATLAS execution configurations: batch 2 / source chunk 2, and batch 4 / source
chunk 3. Both use the same verified model and the **12 longest official training
texts by tokenizer length**, truncated at 512 tokens. Only `id,text` are read;
author labels are not used and no classification accuracy is calculated.

Uniform input probabilities are API placeholders. Each configuration runs in
its own process with a fresh model load; inference-only time is compared
separately from load time. Parity uses `rtol=1e-3, atol=1e-4`. Any OOM retry,
incomplete coverage or failed parity check disqualifies the candidate setting.
No competition prediction file or submission is produced. All computation runs
in this private Kaggle notebook with two T4 GPUs and Internet disabled.

The previous three-row smoke remains available as version 1. Its local builder,
notebook artifact and downloaded reports are retained.

ATLAS: [Joseph Adamski](https://www.kaggle.com/datasets/josephadamski91/ntl-atlas-qwen3-8b-v1),
adapter/documentation CC BY-SA 4.0, Python implementation Apache 2.0.
Qwen3-8B-Base: Qwen team, Apache 2.0. Official data retain competition terms.
'''
    write = (
        'ROOT = Path("/kaggle/working/likelihood_perf")\nROOT.mkdir(parents=True, exist_ok=True)\n'
        '(ROOT / "likelihood_refiner.py").write_text(' + repr(worker) + ', encoding="utf-8")\n'
        '(ROOT / "performance_check.py").write_text(' + repr(diagnostic) + ', encoding="utf-8")\n'
    )
    run = '''process = subprocess.Popen([sys.executable, '-u', str(ROOT / 'performance_check.py')],
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in process.stdout:
    print(line, end='', flush=True)
if process.wait() != 0:
    raise RuntimeError('Likelihood performance diagnostic failed; inspect the log.')
'''
    check = '''import json
summary = json.loads((ROOT / 'performance_summary.json').read_text())
assert summary['status'] == 'complete' and summary['accuracy_evaluated'] is False
assert not Path('/kaggle/working/submission.parquet').exists()
print(json.dumps(summary, indent=2))
'''
    cells = [nbf.v4.new_markdown_cell(intro)]
    cells.extend(nbf.v4.new_code_cell(source) for source in [runtime, write, run, check])
    for i, cell in enumerate(cells):
        if cell.cell_type == 'code':
            ast.parse(cell.source, filename=f'perf-cell-{i}')
    notebook = nbf.v4.new_notebook(cells=cells, metadata={'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
    nbf.validate(notebook)
    nbf.write(notebook, HERE / 'likelihood_performance.ipynb')
    metadata = json.loads((PREVIOUS / 'kernel-metadata.json').read_text())
    metadata.update(id='kai0806dr/name-that-llm-private-likelihood-check',
                    title='Name That LLM Private Likelihood Check',
                    code_file='likelihood_performance.ipynb', is_private=True,
                    enable_gpu=True, enable_internet=False,
                    dataset_sources=['josephadamski91/ntl-atlas-qwen3-8b-v1'],
                    model_sources=['qwen-lm/qwen-3/Transformers/8b-base/1'],
                    kernel_sources=['kai0806dr/name-that-llm-offline-runtime/1'],
                    competition_sources=['name-that-llm'])
    assert metadata['is_private'] is True and metadata['enable_internet'] is False
    (HERE / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Packaged private performance revision; no model executed locally.')


if __name__ == '__main__':
    main()
