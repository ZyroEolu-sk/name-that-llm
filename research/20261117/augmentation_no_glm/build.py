"""Build a standalone frozen notebook from preserved control code plus an isolated recipe."""
import ast,hashlib,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];SOURCE=Path(__file__).parent;OUT=ROOT/'outputs/augmentation_no_glm_v1'
assert not (OUT/'gpu_state.json').exists(),'Do not rebuild a launched campaign'
old=ROOT/'research/20261115/screening/qwen_combo.py'
text=old.read_text()
# Keep the historical weighted objective exactly; do not recompute weights from synthetic frequencies.
before='''    counts = np.bincount(ctx["y"][ctx["splits"]["fit"]], minlength=18)
    weights = torch.tensor(
        len(ctx["splits"]["fit"]) / (18 * counts), device="cuda", dtype=torch.float32
    )'''
after='''    counts = ctx["original_counts"]
    weights = torch.tensor(
        ctx["original_weight_rows"] / (18 * counts), device="cuda", dtype=torch.float32
    )'''
assert text.count(before)==1
core=text.replace(before,after)+'\n\n'+(SOURCE/'recipe.py').read_text()
compile(core,str(SOURCE/'core.py'),'exec');(SOURCE/'core.py').write_text(core)
# Ensure historical architecture/init/loss/readout/optimizer/eval code remains byte-identical.
changed=[]
a=ast.parse(text);b=ast.parse(core)
for node in a.body:
    if not isinstance(node,(ast.FunctionDef,ast.ClassDef)):continue
    same=[n for n in b.body if type(n)==type(node) and n.name==node.name and n.lineno==node.lineno]
    assert len(same)==1
    if ast.dump(node,include_attributes=False)!=ast.dump(same[0],include_attributes=False):changed.append(node.name)
assert changed==['train_encoder'],changed
book=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(display_name='ml (venv)',language='python',name='ml'),language_info=dict(name='python')),cells=[])
def cell(kind,ident,source):
    value=dict(cell_type=kind,id=ident,metadata={},source=source.splitlines(keepends=True))
    if kind=='code':value.update(execution_count=None,outputs=[])
    book['cells'].append(value)
cell('markdown','description','''# Exclusión de GLM del entrenamiento; evaluación completa de18 autores

Control reutilizado: Qwen3-14B Base truncado a27 bloques, LoRA limpio, media de8 capas.
Dos ajustes nuevos desde base preentrenada; no reutilizan sus adaptadores ajustados.
300 pasos por ajuste, batch16, 8 originales +8 sintéticos; pesos CE del fit original fijos.
Se excluyen del ajuste los192 originales y12 sintéticos de GLM5.3/GLM5.3Flash.
Quedan1535 originales y7310 sintéticos. La cabeza mantiene18 clases; desarrollo432
y reserva540 incluyen GLM. Muestreo equilibrado entre14 autores sintéticos.
Comparación principal emparejada con cada brazo histórico que incluía GLM.
Los pesos CE se conservan del fit completo original1727; no hay división por cero.
GLM no recibe ejemplos positivos; se informa acierto global y por autor.
El lote está congelado y verificado en outputs/augmentation_no_glm_v1/frozen.json.
Mismo cómputo en pasos/ejemplos, menos exposiciones originales que el control; no es
un control de igual número de épocas, tokens, tiempo ni entrenamiento hasta convergencia.
Selección de ambos ajustes sellada antes de inferencia de reserva. Reserva histórica,
una semilla: evidencia exploratoria. No hay subida Kaggle ni ampliación automática.
''')
cell('code','settings',"RUN_TRAINING = globals().get('RUN_TRAINING', False)\n")
cell('code','definitions',core)
cell('code','run',"if RUN_TRAINING:\n    results = run_augmentation(preflight_only=globals().get('PREFLIGHT_ONLY', False))\nelse:\n    print('Entrenamiento desactivado; consultar las salidas o activar RUN_TRAINING explícitamente.')\n")
cell('code','results',"if (CAMPAIGN/'results.json').exists():\n    print((CAMPAIGN/'results.json').read_text())\nelif (CAMPAIGN/'gpu_state.json').exists():\n    print((CAMPAIGN/'gpu_state.json').read_text())\n")
path=ROOT/'notebooks/convergencia/qwen_augmentation_sin_glm.ipynb'
path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
files=[old,SOURCE/'core.py',SOURCE/'recipe.py',SOURCE/'build.py',SOURCE/'prepare.py',SOURCE/'execute.py',SOURCE/'check.py',SOURCE/'finalize.py',path]
manifest={'historical_definitions_changed_in_copy':changed,'historical_source_modified':False,'files_sha256':{str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in files}}
(SOURCE/'build_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'notebook':str(path),'core_sha256':manifest['files_sha256'][str((SOURCE/'core.py').relative_to(ROOT))],'historical_source_modified':False}))
