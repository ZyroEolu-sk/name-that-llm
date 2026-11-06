"""Assemble source and metadata only; never execute model code locally."""
import argparse
import json
from pathlib import Path

import nbformat


HERE = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--recovery-dataset", help="Explicit private dataset containing saved validation and recovery_manifest.json")
    args = parser.parse_args()
    inherited = HERE.parent / "target60/train_svc.py"
    sources = {"target60_features.py": inherited.read_text(), "domain_svc.py": (HERE / "domain_svc.py").read_text()}
    introduction = """# Name That LLM · Private domain-adapted SVC

This original experiment extends **our private Target60 SVC**, one component of
the notebook that scored 0.626. It investigates domain shift between the official
training examples and the much larger public corpus. It does not claim that an
SVC validation score is a score of the complete neural ensemble.

We retain the four TF-IDF views for a controlled comparison. The changes are:
official-example weights 1, 4, and 12; a separate smoothed class balance for each
data source; three new prompt-grouped splits with fixed seeds; and paired prompt
bootstrap intervals. Vocabularies are fitted once per split on its training rows
and the filtered public corpus, never its held-out official rows. The unchanged
cosine filter excludes public passages with similarity >=0.30 to any official
passage; it does not guarantee independence of external prompts.

Selection requires mean balanced-accuracy improvement >=0.003 and wins in at
least two of three splits. Only an eligible candidate is fitted on all official
rows and the same filtered corpus. Overlapping repeated splits are selection
data, not an untouched final holdout. No neural checkpoints participate in CV.

All training and validation run **only in this private, offline Kaggle CPU
notebook**. This experiment never submits to the competition.

### Attribution

Feature views inherited through our private Target60 notebook from
[Nishant Dahal](https://www.kaggle.com/code/nishantdahal/two-stage-lora-part-two)
and [Pickle Rick](https://www.kaggle.com/code/mrpicklerick/ntl-0-627-encoder-ratio-6-to-1).
Public corpus: [NTL handwriting blend](https://www.kaggle.com/datasets/nishantdahal/ntl-handwriting-blend),
CC BY-SA 4.0; constituent corpora retain the licenses and credits in the attached
source_credits.json. Official data remain subject to the competition rules.
"""
    setup = """import os
import sys
import subprocess
import json
from pathlib import Path
os.environ.update({'OMP_NUM_THREADS': '4', 'OPENBLAS_NUM_THREADS': '4',
                   'MKL_NUM_THREADS': '4', 'PYTHONUNBUFFERED': '1'})
wheels = list(Path('/kaggle/input').rglob('scikit_learn-1.6.1-*.whl'))
assert len(wheels) == 1, wheels
subprocess.run([sys.executable, '-m', 'pip', 'install', '--disable-pip-version-check',
                '--no-index', '--find-links', str(wheels[0].parent), '--no-deps',
                'scikit-learn==1.6.1', 'joblib==1.6.0'], check=True)
ROOT = Path('/kaggle/working/domain_svc')
CODE = ROOT / 'code'
CODE.mkdir(parents=True, exist_ok=True)
"""
    source_cell = "SOURCES = " + repr(sources) + "\nfor name, source in SOURCES.items():\n    (CODE / name).write_text(source, encoding='utf-8')\n"
    credits = json.loads((HERE.parent / "target60/source_credits.json").read_text())
    source_cell += "(ROOT / 'source_credits.json').write_text(json.dumps(" + repr(credits) + ", indent=2) + '\\n')\n"
    run = """command = [sys.executable, '-u', str(CODE / 'domain_svc.py')]
process = subprocess.Popen(command,
                           stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
for line in process.stdout:
    print(line, end='', flush=True)
if process.wait() != 0:
    raise RuntimeError('Private domain SVC experiment failed; inspect the log.')
"""
    if args.recovery_dataset:
        recovery = """recovery_manifests = list(Path('/kaggle/input').rglob('recovery_manifest.json'))
assert len(recovery_manifests) == 1, recovery_manifests
command += ['--resume-validation-root', str(recovery_manifests[0].parent)]
"""
        run = run.replace("process = subprocess.Popen(command,", recovery + "process = subprocess.Popen(command,")
    inspect = """import pandas as pd
report = json.loads((ROOT / 'experiment_report.json').read_text())
assert report['status'] == 'completed' and not report['competition_submission_performed']
display(pd.DataFrame(report['results']))
display(pd.DataFrame(report['comparison']).T)
print('Selected:', report['selected_candidate'])
print('Final classifier trained:', report['final_model_trained'])
print('Report:', ROOT / 'experiment_report.json')
"""
    cells = [nbformat.v4.new_markdown_cell(introduction)]
    cells.extend(nbformat.v4.new_code_cell(source) for source in [setup, source_cell, run, inspect])
    notebook = nbformat.v4.new_notebook(cells=cells, metadata={"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}})
    nbformat.validate(notebook)
    nbformat.write(notebook, HERE / "domain_svc.ipynb")
    config = {"id": "kai0806dr/name-that-llm-private-domain-svc", "title": "Name That LLM Private Domain SVC",
              "code_file": "domain_svc.ipynb", "language": "python", "kernel_type": "notebook",
              "is_private": True, "enable_gpu": False, "enable_internet": False,
              "docker_image": "gcr.io/kaggle-private-byod/python@sha256:9a6bcfda6d03b2cd9aa347ee8c1bae62043328ed0f4afe9bda014e4f8bbf9435",
              "dataset_sources": ["nishantdahal/ntl-handwriting-blend"],
              "competition_sources": ["name-that-llm"],
              "kernel_sources": ["kai0806dr/name-that-llm-offline-runtime/1"], "model_sources": []}
    if args.recovery_dataset:
        config["dataset_sources"].append(args.recovery_dataset)
    (HERE / "kernel-metadata.json").write_text(json.dumps(config, indent=2) + "\n")
    print("Built private Kaggle-only notebook", HERE / "domain_svc.ipynb")


if __name__ == "__main__":
    main()
