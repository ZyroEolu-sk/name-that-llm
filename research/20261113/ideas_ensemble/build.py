import ast
import hashlib
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from tools.notebook_sources import load_build_source
HERE=Path(__file__).parent
OUT=ROOT/'outputs/ideas_qwen_complement_v1'
assert not (OUT/'state.json').exists(),'Do not rebuild over training'
book=load_build_source(ROOT/'notebooks/convergencia/cnn_atencion_sintaxis.ipynb')
cells={c['id']:c for c in book['cells']}
engine=(ROOT/'research/20261113/syntax_deep/embedded_engine.py').read_text()
old='''                    logits,z,memory=model(**inputs_for(ctx,ix,device))
                    loss=F.cross_entropy(logits,yy,weight=weights,label_smoothing=COMMON['label_smoothing'])
                    if arm=='triplet':loss=loss+COMMON['triplet_weight']*triplet_loss(z,yy,gg)
                    if arm=='memory':loss=loss+COMMON['memory_weight']*F.cross_entropy(memory,yy,weight=weights)'''
assert engine.count(old)==1
engine=engine.replace(old,"                    loss=training_loss(model,inputs_for(ctx,ix,device),yy,weights)")
engine=engine.replace('total=len(ARMS)','total=len(IDEAS)')
extension=(HERE/'extension.py').read_text()
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
hashes=dict(book['metadata']['name_that_llm'],engine_sha256=sha(engine),ideas_extension_sha256=sha(extension))
definitions=''.join(f'{k.upper()}={v!r}\n' for k,v in hashes.items())
cells['engine']['source']=(definitions+engine).splitlines(True)
cells['hybrid']['source']+=('\n\n'+extension).splitlines(True)
cells['design']['source']='''# Seis ideas y su aportación a un ensemble de Qwen

El usuario autorizó ejecutar las seis propuestas. **Siete ajustes secuenciales en GPU**, seed44: un control común y seis variantes. Kernel **ml (venv)**. No reanuda ninguna cola ni notebook anterior. El lanzador ejecuta exactamente las celdas de este notebook.

## Base común
ModernBERT-base completo, texto + POS + cuatro ancestros sintácticos, cabeza 768→384→192→96→18 con dropout 0,25 y rama CNN/atención. Misma inicialización compartida, pérdida base, muestreo y particiones: 1.727 ajuste, 432 desarrollo y 540 reserva histórica por prompt. Todas las variantes cambian un componente; no se combinan entre sí.

| Variante | Cambio fijado antes de observar resultados |
|---|---|
| control | Arquitectura CNN + atención + sintaxis existente |
| attention_pool | Pooling aprendido de 64 unidades en la rama principal |
| layer_mix | Mezcla softmax aprendida de estados tras bloques 16/18/20/22, normalizados por final_norm |
| syntax_groups | Vectores por constituyente real; tipos, spans, relaciones padre–hijo; dos rondas ascendentes de 96 dimensiones; aporte residual 0,1 |
| rdrop | Media de CE de dos pasadas con dropout + KL simétrica, coeficiente 1 |
| dilated_cnn | Mismos filtros y pesos iniciales; dilataciones 1/2/2/3; mismas posiciones de salida que el control, contexto derecho faltante a cero |
| label_dropout | Anular conjuntamente POS y sintaxis en el 20% de ejemplos de ajuste; etiquetas completas en evaluación |

Los árboles y etiquetas se reutilizan de la caché congelada. Los grupos usan todos los constituyentes visibles; no se vuelve a ejecutar el parser. El grafo tiene dos rondas de mensajes, no una recursión ilimitada hasta la raíz. Sus spans ya resumen los tokens de cada constituyente. Los cambios de arquitectura también cambian capacidad: no se atribuye automáticamente toda mejora a la información sintáctica.

R-Drop usa dos pasadas por microbatch y por ello cuesta más cómputo. La comparación mantiene ejemplos y política de pasos, no igualdad estricta de FLOPs. El encoder conserva su dropout original. Todo el modelo se ajusta; la comparación de capas congeladas es otro experimento.

## Ensemble de referencia, fijado antes de evaluar variantes
Se reutilizan dos miembros Qwen3-14B de 27 capas con QLoRA: baseline oficial y variante histórica con augmentation v005. Se comprueban los 540 IDs y el orden de las 18 clases. Promedio 50/50 de sus probabilidades, temperatura 1. Cada candidato se combina con **80% referencia Qwen + 20% candidato**. Los mismos pesos se aplican al control.

No hay predicciones Qwen de desarrollo fuera de su entrenamiento, así que **no se ajustan los pesos usando desarrollo contaminado ni reserva**. Es una prueba con pesos fijados, no el ensemble final ni una optimización de la mezcla. Se informa: candidato frente al control, Qwen+candidato frente a Qwen+control, y Qwen+candidato frente a Qwen solo. La primera diferencia de ensemble es la principal. Se conservan todas las predicciones para una evaluación futura con el ensemble definitivo.

## Parada, resultados y seguimiento
Evaluación cada 60 pasos; mínimo 600, paciencia ocho evaluaciones, mejora significativa >0,2 pp y hasta tres reducciones de LR. Tope 12.000 etiquetado sin convergencia si no hubo meseta. Reserva del mejor checkpoint de desarrollo. Accuracy, BA e IC95 pareados por prompts, condicionados a una semilla; sin corrección por las seis comparaciones. Reserva histórica exploratoria.

No añade semillas automáticamente. Umbral práctico +1 pp en Qwen+candidato frente a Qwen+control para considerar repeticiones. Las pruebas actuales autorizadas no se cancelan por ese umbral. Conserva negativos. No hay monitor por minuto; solo verbose de evaluación.

Resultados incrementales: `outputs/ideas_qwen_complement_v1/results.json` y `summary.csv`. Locks compartidos impiden colisionar con otros entrenamientos. Checkpoints incluyen optimizador y RNG. No modificar código/protocolo sobre checkpoints. Reejecutar todo continúa y omite ajustes completos verificados.
'''.splitlines(True)
cells['preflight']['source']=''.join(cells['preflight']['source']).replace('setup_hybrid_context()','setup_ideas_context()').replace('preflight_hybrid(ctx)','preflight_ideas(ctx)').splitlines(True)
cells['train']['source']=''.join(cells['train']['source']).replace('run_hybrid(ctx)','run_ideas(ctx)').splitlines(True)
cells['train-title']['source']=['## Ejecutar las seis ideas y su control\nLa petición actual autoriza ejecutar esta campaña.\n']
cells['results']['source']="""from IPython.display import display
path=CAMPAIGN/'summary.csv'
if path.exists():
    display(pd.read_csv(path).style.format({'accuracy':'{:.2%}','BA':'{:.2%}','ensemble':'{:.2%}',
        'delta_individual_pp':'{:+.2f}','delta_ensemble_pp':'{:+.2f}','delta_vs_qwen_pp':'{:+.2f}'}))
else: print('Todavía no hay ajustes completos.')
print('Resultados completos e intervalos:',CAMPAIGN/'results.json')
""".splitlines(True)
for cell in book['cells']:
    if cell['cell_type']=='code':ast.parse(''.join(cell['source']))
book['metadata']['name_that_llm']=hashes
target=ROOT/'notebooks/convergencia/seis_ideas_ensemble_qwen.ipynb'
target.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
(HERE/'embedded_engine.py').write_text(engine)
print(target)
