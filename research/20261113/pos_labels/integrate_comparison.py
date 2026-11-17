"""Insert the POS result reader without rebuilding the historical notebook."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
source=(Path(__file__).parent/'comparison_cell.py').read_text()
path=ROOT/'notebooks/comparacion_todos_los_experimentos.ipynb'
book=json.loads(path.read_text())
if not any(c.get('id')=='pos-labels-results-20261113' for c in book['cells']):
    index=next(i for i,c in enumerate(book['cells']) if c['cell_type']=='markdown' and '## Historial completo:' in ''.join(c['source']))
    book['cells'][index:index]=[
        dict(cell_type='markdown',id='pos-labels-title-20261113',metadata={},source=['## Texto original + etiquetas POS: piloto del 13 de noviembre\n']),
        dict(cell_type='code',id='pos-labels-results-20261113',metadata={},source=source.splitlines(True),execution_count=None,outputs=[])]
    path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
path=ROOT/'research/20261110/comparison_all/report_cells.py'
text=path.read_text();marker='# %% Texto original + etiquetas POS: piloto del 13 de noviembre'
if marker not in text:
    anchor='# %% Historial completo: baselines, generaciones y primeras arquitecturas'
    assert anchor in text
    path.write_text(text.replace(anchor,marker+'\n'+source+'\n'+anchor,1))
print('POS reader integrated; historical cells and outputs preserved.')
