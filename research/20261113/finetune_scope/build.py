import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.notebook_sources import load_build_source
HERE=Path(__file__).parent
assert not (ROOT/'outputs/syntax_cnn_finetune_v1/state.json').exists()
source=ROOT/'notebooks/convergencia/cnn_atencion_sintaxis.ipynb'
book=load_build_source(source)
by_id={c['id']:c for c in book['cells']}
engine=''.join(by_id['engine']['source'])
# Only modify a private copy: other notebooks and running fits stay untouched.
engine=engine.replace('assert all(p.requires_grad for p in model.parameters())',
    'assert any(p.requires_grad for p in model.parameters())')
engine=engine.replace("if name.startswith('backbone.')==trunk and (p.ndim>1)==decay", 
    "if p.requires_grad and name.startswith('backbone.')==trunk and (p.ndim>1)==decay")
engine=engine.replace('for p in model.parameters())\n                matrices=',
    'for p in model.parameters() if p.requires_grad)\n                assert all(p.grad is None for p in model.parameters() if not p.requires_grad)\n                matrices=')
engine=engine.replace("if n.startswith('backbone.') and p.ndim>1]", 
    "if p.requires_grad and n.startswith('backbone.') and p.ndim>1]\n                if not matrices:matrices=[(n,p) for n,p in model.named_parameters() if p.requires_grad and p.ndim>1]")
engine=engine.replace('trainable_parameters=sum(p.numel() for p in model.parameters()),frozen_parameters=0',
    'trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),frozen_parameters=sum(p.numel() for p in model.parameters() if not p.requires_grad)')
engine=engine.replace('total=len(ARMS)', 'total=len(FT_ARMS)')
extension=(HERE/'extension.py').read_text()
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
# Strip inherited hash definitions before computing the new engine digest.
engine='\n'.join(line for line in engine.splitlines() if not line.startswith(('CORE_SHA256=','ENGINE_SHA256=','HYBRID_EXTENSION_SHA256=')))+'\n'
hashes=dict(book['metadata']['name_that_llm'],engine_sha256=sha(engine),scope_extension_sha256=sha(extension))
definitions=''.join(f'{k.upper()}={v!r}\n' for k,v in hashes.items())
by_id['engine']['source']=(definitions+engine).splitlines(True)
by_id['hybrid']['source']+=('\n\n'+extension).splitlines(True)
intro='''# Comparación: ajuste completo, últimos 4 bloques o encoder congelado

Ejecución **manual**, kernel **ml (venv)**. Arquitectura idéntica en los tres casos: texto + POS + sintaxis → ModernBERT → cabeza profunda y rama CNN + atención. La CNN recorre las representaciones **después de ModernBERT**. No se inicia entrenamiento al abrir este archivo.

## Qué cambia
| Orden / clave | Parámetros de ModernBERT entrenables | Módulos nuevos entrenables |
|---|---|---|
| `last4` | Bloques 19–22 y normalización final | Todos |
| `head_only` | Ninguno | Todos |
| `full` | Todos, incluidos embeddings y 22 bloques | Todos |

«Módulos nuevos» incluye cabeza 768→384→192→96→18, CNN, atención añadida, embeddings POS/sintácticos y α. Por tanto, `head_only` significa encoder congelado, no únicamente la última capa lineal. Los módulos congelados están en modo evaluación; no reciben gradientes de parámetros ni entran en el optimizador. Se comprueba que todas las variantes parten exactamente de los mismos pesos y logits en evaluación.

**Importante:** los embeddings POS/sintácticos se suman antes del encoder y siguen aprendiendo. Por eso se conserva autograd a través de los bloques congelados: no se usa `no_grad()` ni `detach()` en ese recorrido. Congelar ahorra estados de optimizador y gradientes de pesos, pero no elimina todo el coste de retropropagación.

## Hipótesis y evaluación
Congelar parte del encoder puede reducir el sobreajuste con pocos ejemplos; también puede impedir aprender señales útiles. No hay garantía de mejora. Esta prueba compara tres recetas bajo las mismas tasas de aprendizaje; no busca la tasa óptima individual de cada receta.

Tres ajustes nuevos e independientes, seed44, mismos 1.727 originales de ajuste, 432 de validación y 540 de reserva por prompt. Conserva cabeza/dropout 0,25, CNN kernels 2/3/4/5, dos bloques de atención añadida, pérdida, optimizador, muestreo y parada por desarrollo. Evalúa cada 60 pasos; mínimo 600, paciencia ocho evaluaciones, hasta tres reducciones de LR y tope 12.000. El tope sin meseta no es convergencia. No hay informe por minuto.

Se compara accuracy y BA de reserva del checkpoint seleccionado en desarrollo, con diferencias e IC95 por prompts. Conserva negativos. Una semilla y reserva histórica: exploratorio. No lanza semillas adicionales automáticamente. No demuestra qué receta mejora el leaderboard.

## Ejecutar
Espera a que termine el entrenamiento actual y usa **Ejecutar todo**. Primero comprueba cachés, inicialización y qué parámetros reciben gradiente. Los locks impiden entrenamientos simultáneos del proyecto. Resultados y checkpoints propios en `outputs/syntax_cnn_finetune_v1/`; volver a ejecutar todo permite reanudar sin cambiar código o protocolo.

El código de entrenamiento está embebido; requiere datos, cachés y modelo local del proyecto. No instala dependencias ni ejecuta de nuevo el parser. Las comprobaciones GPU se ejecutan manualmente con este notebook.
'''
by_id['design']['source']=intro.splitlines(True)
by_id['preflight']['source']=''.join(by_id['preflight']['source']).replace('setup_hybrid_context()','setup_scope_context()').replace('preflight_hybrid(ctx)','preflight_scope(ctx)').splitlines(True)
by_id['train']['source']=''.join(by_id['train']['source']).replace('run_hybrid(ctx)','run_scope(ctx)').splitlines(True)
by_id['train-title']['source']=['## Entrenar\nÚltimos cuatro bloques, encoder congelado y ajuste completo.\n']
by_id['results']['source']=''.join(by_id['results']['source']).replace('ARM_LABELS','FT_LABELS').replace("'selected_step','stop_reason'", "'trainable_parameters','frozen_parameters','selected_step','stop_reason'").splitlines(True)
for c in book['cells']:
    if c['cell_type']=='code': ast.parse(''.join(c['source']))
book['metadata']['name_that_llm']=hashes
target=ROOT/'notebooks/convergencia/cnn_sintaxis_comparacion_capas.ipynb'
target.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
(HERE/'embedded_engine.py').write_text(engine)
(ROOT/'reports/finetune_scope_preparation_20261113.json').write_text(json.dumps(dict(
    status='ready_for_manual_execution',automatic_training_launched=False,notebook=str(target.relative_to(ROOT)),
    modes=['last4','head_only','full'],hashes=hashes,validation='Python syntax checked; GPU preflight pending manual execution'),indent=2)+'\n')
print(target)
