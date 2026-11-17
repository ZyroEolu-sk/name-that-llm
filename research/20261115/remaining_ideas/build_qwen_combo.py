import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).parent
assert not (ROOT/'outputs/remaining_qwen_combo_v1/protocol.json').exists()
source=(ROOT/'research/20261114/qwen_followup_gpu/core.py').read_text()+'\n'+(HERE/'qwen_combo_extension.py').read_text()
ast.parse(source);(HERE/'qwen_combo_core.py').write_text(source)
cells=[]
def cell(kind,text,name):
    c=dict(cell_type=kind,id=name,metadata={},source=text.splitlines(True))
    if kind=='code':c.update(outputs=[],execution_count=None)
    cells.append(c)
cell('markdown','''# Qwen: multicapa + atención + R-Drop

Tres LoRA nuevos con controles emparejados: ocho capas con media, ocho capas con
atención aprendida, y la misma atención con R-Drop. Qwen3-14B Base 27/40 bloques;
se leen capas 2/4/6/8/12/16/20/24 y se congelan los adaptadores posteriores a24,
sin ruta hacia la cabeza. No se interpreta esta prueba como ajuste del modelo completo.
Una RMSNorm final por capa, pooling, LayerNorm no afín y lineal sobre la concatenación.
Atención inicial uniforme: mismo clasificador y logits iniciales que la media.

1727/432/540 por prompt, seed44, microbatch2×8. Igual política en los tres brazos:
máximo1200, mínimo180, eval60, paciencia4; R-Drop necesita dos pasadas por microbatch.
Preflight real con actualización descartada y restauración del optimizador/RNG.
Selecciones selladas antes de reserva. Los controles históricos se muestran separados
porque cambian la lectura y el presupuesto. Explicabilidad aplazada. Kernel ml.
''','design')
lines=source.splitlines(True);tree=ast.parse(source)
starts=sorted(set([0]+[min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])-1 for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]))
for i,(a,b) in enumerate(zip(starts,starts[1:]+[len(lines)])):cell('code',''.join(lines[a:b]),f'definition-{i:03d}')
cell('code','run_combo()\n','train')
path=ROOT/'notebooks/convergencia/qwen_multicapa_pooling_rdrop.ipynb'
path.write_text(json.dumps(dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='ml',display_name='ml (venv)',language='python'),name_that_llm=dict(source_sha256=hashlib.sha256(source.encode()).hexdigest()))),indent=1,ensure_ascii=False)+'\n')
print(path)
