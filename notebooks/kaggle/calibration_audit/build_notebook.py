"""Package the diagnostic without running any experiment locally."""
from pathlib import Path
import json
import nbformat as nbf

HERE = Path(__file__).resolve().parent
source = (HERE / 'audit.py').read_text()
intro = '''# Name That LLM · Private calibration audit

Original diagnostic for the private Target60 improvement project. The entire
experiment runs in Kaggle on CPU. No classifier is trained and no submission
is generated. The notebook inspects the attached checkpoint artifacts and
evaluates text-only topic grouping using prompt-disjoint calibration/evaluation
splits, including incomplete topic batches. Author labels are excluded from
the clustering analysis. A better clustering score is not evidence of better
competition accuracy.

Sources retained from the previous private notebook:
- [Nishant Dahal: NTL handwriting blend](https://www.kaggle.com/datasets/nishantdahal/ntl-handwriting-blend), CC BY-SA 4.0.
- [Nuri Dudak: NTL two-stage encoders](https://www.kaggle.com/datasets/nuridudak/ntl-two-stage-encoders), Apache 2.0; underlying data retain their licenses.
- Our private Target60 trained artifacts and the official competition data.

The distance-0.85 TF-IDF/average-linkage grouping is the previous notebook's
reference. This notebook adds separate calibration/evaluation prompts and
batch-thinning diagnostics; it does not copy another participant's notebook.
'''
notebook = nbf.v4.new_notebook(cells=[nbf.v4.new_markdown_cell(intro), nbf.v4.new_code_cell(source)], metadata={
    'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}})
nbf.validate(notebook)
compile(source, 'audit.py', 'exec')
nbf.write(notebook, HERE / 'audit.ipynb')
metadata = {
    'id': 'kai0806dr/name-that-llm-private-calibration-audit',
    'title': 'Name That LLM Private Calibration Audit',
    'code_file': 'audit.ipynb', 'language': 'python', 'kernel_type': 'notebook',
    'is_private': True, 'enable_gpu': False, 'enable_internet': False,
    'dataset_sources': ['nishantdahal/ntl-handwriting-blend', 'nuridudak/ntl-two-stage-encoders',
                        'kai0806dr/name-that-llm-target60-trained-artifacts'],
    'competition_sources': ['name-that-llm'], 'kernel_sources': [], 'model_sources': [],
}
assert metadata['is_private'] is True
(HERE / 'kernel-metadata.json').write_text(json.dumps(metadata, indent=2) + '\n')
print('Packaged private diagnostic; experiment was not executed locally.')
