import ast,json,hashlib
from pathlib import Path
root=Path(__file__).resolve().parents[3];here=Path(__file__).parent
source=(here/'core.py').read_text()
assert not (root/'outputs/llm_boosting_v1/protocol.json').exists(), 'Do not rebuild an active campaign'
lines=source.splitlines(True);tree=ast.parse(source)
starts=sorted(set([0]+[min([n.lineno]+[d.lineno for d in getattr(n,'decorator_list',[])])-1 for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))]))
chunks=[''.join(lines[a:b]) for a,b in zip(starts,starts[1:]+[len(lines)])];assert ''.join(chunks)==source
cells=[]
def cell(kind,s,id,**meta):
    c=dict(cell_type=kind,id=id,metadata=meta,source=s.splitlines(True))
    if kind=='code':c.update(execution_count=None,outputs=[])
    cells.append(c)
cell('markdown',"""# Boosting secuencial de LLM con QLoRA

## Alcance autorizado
Sustituir las cabezas del piloto por modelos de lenguaje con adaptación interna. Esperar a que termine la campaña Qwen limpia y se libere el lock global de GPU. No se interrumpe, modifica o reconstruye aquella campaña.

## Modelos
Base: el checkpoint seleccionado de Qwen3-14B-Base limpio (27 de40 bloques, NF4/BF16); entrenamiento exclusivo en1727 originales de ajuste. Se reutilizan sus logits a partir de la caché auditada.
Corrector1: Qwen3-8B-Base completo (todas sus capas), un LoRA nuevo.
Corrector2: Qwen2.5-7B-Instruct completo (todas sus capas), otro LoRA nuevo. Se usa como encoder causal, sin chat template ni generación.

Se adaptan con LoRA r16/alpha32/dropout0,05 todos los q/k/v/o/gate/up/down de todos los bloques. Los pesos preentrenados cuantizados y los embeddings permanecen congelados; LoRA cambia el procesamiento interno, no solo la cabeza. Lectura: media enmascarada de la última capa normalizada →128→64→18. BF16 enGPU, adaptadores/cabeza FP32; embedding congelado enCPU. No es full fine-tuning de cada peso.

## Boosting y control
F0 es el Qwen14B limpio. En cada etapa se optimiza CE(F_anterior+0,25*h_LLM(texto),y), con todos los modelos anteriores congelados. La salida del corrector empieza en cero; las primeras actualizaciones abren la propagación de gradientes hacia LoRA. El preflight exige gradiente y cambio real del adaptador tras esa apertura.
Para cada backbone se entrena además un LoRA independiente con la misma inicialización, datos y máximo de pasos, mediante CE propia; se promedian sus probabilidades con F0. Así se compara boosting frente a añadir los mismos modelos con un ensemble convencional. El early stopping y la escala del objetivo pueden producir diferentes pasos y cómputo real. No son varias semillas de repetición.

## Protocolo
Originales:1727 ajuste,432 desarrollo,540 reserva separados por prompt. Sin augmentation nuevo. Máximo384 tokens, sin BOS/EOS añadidos; padding/especiales excluidos del promedio. Seed44. PagedAdamW8bit:LR LoRA5e-5/cabeza5e-4, weight_decay0,01. Microbatch2×8=16, warmup20, evaluación cada60 pasos, mínimo180, paciencia4 evaluaciones sin mejora deBA superior a0,2pp, máximo480 por ajuste. Tope sin meseta se etiqueta max_budget_not_converged. Checkpoints cada15 pasos con optimizador, RNG y exposición por ID.
Los logits anteriores de ajuste son in-sample: es boosting convencional por etapas, no cross-fitting. Desarrollo y reserva históricos: evidencia exploratoria. Las ramas se seleccionan por BA y CE de desarrollo; se guarda la selección de prefijo0/1/2 antes de calcular reserva. No se añaden semillas automáticamente.

## Ejecución y auditoría
Kernel ml (venv). Notebook autosuficiente en definiciones; requiere los pesos descargados y los artefactos limpios de la campaña previa. Ejecutar todo adquiere lock propio y espera al predecesor y lock global, además de6GiB libres. No ejecutarlo por duplicado: consultar state.json, launch.json, execution.log y locks.
CPU: pruebas con Qwen3/Qwen2 pequeños, gradientes de LoRA, base congelada y restauración exacta. GPU: preflight real de ambos backbones con textos largos, backward, actualización descartada, memoria y restauración de optimizador/RNG antes de entrenarlos. Un fallo se registra y detiene; no se sustituye silenciosamente por cabezas ni modelos distintos.
Resultados en outputs/llm_boosting_v1/results.json y summary_all.csv, todos los negativos conservados. IC95 por prompt y correcciones/errores introducidos. No llamar a la reserva local test oculto de Kaggle. La preparación no crea un envío ni atribuye una puntuación pendiente.
""",'design')
for i,s in enumerate(chunks):
    nodes=ast.parse(s).body;name=next((n.name for n in nodes if isinstance(n,(ast.FunctionDef,ast.ClassDef))),'Configuración')
    cell('markdown','### '+name+'\n',f'note-{i}');cell('code',s,f'definition-{i}',llm_boost_definition=True)
cell('code',"results = run_campaign(checks_only=globals().get('CHECKS_ONLY', False))\n",'train')
cell('code',"pd.DataFrame(results['holdout']).T if results and 'holdout' in results else results\n",'results')
for c in cells:
    if c['cell_type']=='code':compile(''.join(c['source']),c['id'],'exec')
book=dict(cells=cells,metadata=dict(kernelspec=dict(name='ml',display_name='ml (venv)',language='python'),language_info=dict(name='python',version='3.12'),name_that_llm=dict(core_sha256=hashlib.sha256(source.encode()).hexdigest())),nbformat=4,nbformat_minor=5)
path=root/'notebooks/convergencia/boosting_llm_lora.ipynb';path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
print(path,len(cells),'cells compiled')
