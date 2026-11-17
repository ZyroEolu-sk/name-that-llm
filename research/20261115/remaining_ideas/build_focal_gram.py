"""Embed isolated copies of the existing engine plus the new controlled ablations."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).parent
book=json.loads((ROOT/'notebooks/convergencia/sintaxis_jerarquica_cabeza_profunda.ipynb').read_text())
core=''.join(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code' and c.get('id','').split('-part-')[0]=='core')
engine=(ROOT/'research/20261113/syntax_deep/embedded_engine.py').read_text()
old="loss=F.cross_entropy(logits,yy,weight=weights,label_smoothing=COMMON['label_smoothing'])"
assert engine.count(old)==1
engine=engine.replace(old,'loss=suite_loss(model,logits,yy,weights)')
engine=engine.replace("complete=folder/'complete.json'","complete=folder/'selection.json'")
engine=engine.replace("[('checkpoint_sha256','selected.pt'),('heldout_sha256','heldout.npz')]","[('checkpoint_sha256','selected.pt')]")
start=engine.index("    chosen=torch.load(folder/'selected.pt'")
end=engine.index('\ndef notebook_run',start)
engine=engine[:start]+'''    record=dict(arm=arm,seed=seed,selected_step=state['best_step'],best_development_ba=state['best_ba'],
        optimizer_steps=state['step'],stop_reason=state['stop_reason'],protocol_sha256=ctx['protocol_sha256'],
        checkpoint_sha256=sha_file(folder/'selected.pt'),holdout_evaluated=False)
    save_json(folder/'selection.json',record)
    del model,opt;gc.collect();torch.cuda.empty_cache()
    return record
''' +engine[end:]
extension=(HERE/'focal_gram_extension.py').read_text()
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
prefix=f"CORE_SHA256={sha(core)!r}\nENGINE_SHA256={sha(engine)!r}\nSUITE_EXTENSION_SHA256={sha(extension)!r}\n"
source=prefix+core+'\n'+engine+'\n'+extension
ast.parse(source)
(HERE/'focal_gram_core.py').write_text(source)
cells=[]
def cell(kind,text,identity):
    c=dict(cell_type=kind,id=identity,metadata={},source=text.splitlines(True))
    if kind=='code':c.update(outputs=[],execution_count=None)
    cells.append(c)
cell('markdown','''# Focal loss y Gram entrenable: controles emparejados

Campaña autorizada el 15 de noviembre. ModernBERT completo, originales solamente,
1.727 ajuste / 432 desarrollo / 540 reserva, separados por prompt. Semilla 44.
Doce ajustes: CE suavizada 0,05, CE dura, focal gamma 1/2; capacidad de media,
diagonal, Gram y covarianza centrada, cada una con proyección aprendida 32/64.
Los cuatro controles de momentos tienen exactamente los mismos parámetros para cada ancho.
La capacidad usa el producto exterior de la media, sin covarianza entre tokens.
Máscara de atención idéntica, incluyendo especiales del tokenizer; padding excluido.
El encoder y las proyecciones se entrenan conjuntamente. No son PCA congeladas.

Misma inicialización compartida, optimizador, lotes y parada por desarrollo del motor
histórico: mínimo 600, evaluaciones cada 60, paciencia 8, tres reducciones de LR,
máximo 12.000. Tope sin meseta se etiqueta explícitamente. Checkpoints con optimizador/RNG.
Todas las selecciones se sellan antes de calcular reserva. Comparaciones exploratorias;
conservar negativos. El notebook contiene todo el código y no cambia campañas anteriores.
''','design')
tree=ast.parse(source);lines=source.splitlines(True)
starts=sorted(set([0]+[min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])-1 for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]))
for i,(a,b) in enumerate(zip(starts,starts[1:]+[len(lines)])):cell('code',''.join(lines[a:b]),f'definition-{i:03d}')
cell('code',"""LOCKS=[]
try:
    for path in [CAMPAIGN/'training.lock',ROOT/'outputs/ideas_convergence_v1/training.lock']:
        h=path.open('a');fcntl.flock(h,fcntl.LOCK_EX|fcntl.LOCK_NB);LOCKS.append(h)
    ctx=setup_suite()
    preflight_suite(ctx)
except BaseException:
    for h in LOCKS:h.close()
    raise
""",'preflight')
cell('code',"try:\n    run_suite(ctx)\nfinally:\n    for h in LOCKS:h.close()\n",'train')
cell('code',"display(pd.DataFrame(json.loads((CAMPAIGN/'results.json').read_text())['summary']))\n",'results')
out=ROOT/'notebooks/convergencia/focal_gram_controlado.ipynb'
assert not (ROOT/'outputs/remaining_focal_gram_v1/focal_gram/protocol.json').exists(),'Already running: do not rebuild'
out.write_text(json.dumps(dict(cells=cells,nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='ml',display_name='ml (venv)',language='python'),name_that_llm=dict(source_sha256=sha(source)))),indent=1,ensure_ascii=False)+'\n')
print(out)
