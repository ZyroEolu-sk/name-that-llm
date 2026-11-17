"""Build the manual, standalone notebook requested by the user."""
import ast
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).parent
core=(ROOT/'research/20261110/convergence/embedded_core.py').read_text()
engine=(ROOT/'research/20261113/pos_labels/embedded_engine.py').read_text()
old="""    if not IS_KAGGLE:
        old=json.loads((ROOT/BASE_RUN/f'control_seed{seed}'/'gradient_audit.json').read_text())
        assert initial.hexdigest()==old['initial_shared_sha256']"""
new="""    reference=CAMPAIGN/f'initial_shared_seed{seed}.json'
    if reference.exists():
        assert initial.hexdigest()==json.loads(reference.read_text())['initial_shared_sha256']
    else:
        save_json(reference,dict(initial_shared_sha256=initial.hexdigest(),seed=seed,head=HEAD))"""
assert engine.count(old)==1
engine=engine.replace(old,new).replace("total=2,pid=os.getpid()","total=len(ARMS),pid=os.getpid()")
features=(ROOT/'research/20261113/syntax_labels/features.py').read_text()
source=(ROOT/'research/20261113/syntax_labels/extension.py').read_text()
node=next(n for n in ast.parse(source).body if isinstance(n,ast.FunctionDef) and n.name=='pair_comparison')
pair=ast.get_source_segment(source,node)+'\n'
extension=(HERE/'extension.py').read_text()
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
hashes=dict(core_sha256=sha(core),engine_sha256=sha(engine),features_sha256=sha(features),extension_sha256=sha(extension),comparison_sha256=sha(pair))
intro='''# Sintaxis jerárquica con cabeza profunda — ejecución manual

**Listo para Ejecutar todo.** Seleccionar el kernel **NTL Sintaxis · cabeza profunda**. Abrir el archivo no inicia entrenamiento; ejecutar las celdas sí. El primer ajuste es texto + POS + sintaxis. Después se ejecutan sus controles con la misma cabeza. El usuario pidió detener el ensayo POS anterior y continuar desde aquí por su cuenta: no hay un lanzador automático para esta nueva campaña.

## Arquitectura solicitada
ModernBERT-base: 22 bloques de encoder, 768 dimensiones y 12 cabezas de atención. Todos los parámetros se ajustan. Cabeza nueva:

```
Por token: Linear(768,384) → LayerNorm → GELU → Dropout(0.25)
Promedio de tokens válidos
Linear(384,192) → LayerNorm → GELU → Dropout(0.25)
Linear(192,96) → LayerNorm → GELU → Dropout(0.25)
Linear(96,18)
```

Son cuatro capas lineales, tres ocultas decrecientes y una salida de 18 clases. La última produce logits. El aumento del dropout afecta a esta cabeza; no modifica incidentalmente los parámetros de dropout del encoder preentrenado.

## Sintaxis y suma de embeddings
El parser benepar_en3 preentrenado y congelado se ejecuta en GPU. Se guardan sus árboles por frase, spans y hashes. spaCy English tokeniza y segmenta por reglas; solo se analiza el prefijo visible de cada texto a 384 subtokenes. No se generan textos nuevos ni se consulta la clase de autor para etiquetar.

Por palabra se conservan hasta cuatro ancestros de constituyentes cercanos, excluyendo POS y TOP artificial. Cada nivel tiene una tabla aprendible independiente que codifica conjuntamente tipo de grupo (NP, VP, PP, S...) y límite B/I/E/S. La representación se promedia sobre niveles presentes, con cero para padding y especiales. **Entrada = embedding léxico + embedding POS + α × media de embeddings sintácticos**, con α aprendido desde 0,1. Los subtokenes de una palabra comparten su recorrido; el solapamiento de caracteres resuelve la alineación. RoPE permanece activo. Cuatro niveles resumen el árbol, pero no identifican todos los grupos de forma única.

## Orden y controles
1. **syntax**: texto + POS + sintaxis, con cabeza profunda.
2. **pos_control**: texto + POS, con la misma cabeza profunda.
3. **text_control**: texto solo, con la misma cabeza profunda.
4. **syntax_shuffled**: arquitectura idéntica a syntax, con recorridos permutados entre palabras de cada frase.

Todos parten de la misma inicialización preentrenada y comparten inicialización de cabeza; POS también se inicializa idénticamente donde existe. No continuamos desde el ajuste POS detenido. El desorden conserva el multiconjunto de recorridos por frase a nivel de palabra, pero puede cambiar las frecuencias por subtoken. Conserva estadísticas globales y prueba la utilidad de la alineación local.

## Evaluación
Semilla 44. Mismos 1.727 originales de ajuste, 432 de desarrollo y 540 de reserva, separados por prompt. Misma pérdida, muestreo y tasas que la batería anterior. Evaluación cada 60 pasos, paciencia de 8 evaluaciones y mejora significativa para la meseta >0,2 pp. Tras 600 pasos mínimos, hasta tres reducciones de LR por mitad; una nueva meseta detiene. Tope 12.000 pasos etiquetado max_budget_not_converged. Se evalúa en reserva el mejor checkpoint por BA de desarrollo, desempate CE y paso más temprano.

Se informa accuracy, BA, cambios en puntos porcentuales e IC95 por remuestreo de prompts. El contraste syntax frente a pos_control mide la aportación adicional de sintaxis bajo la nueva cabeza. Frente a text_control mide POS y sintaxis juntos. Frente al control desordenado examina la alineación. Comparar con el 25,93% histórico cambia también la cabeza: es el efecto de la receta completa y no debe atribuirse solo a sintaxis.

Una semilla y una reserva histórica ya consultada son evidencia exploratoria; no equivalen al leaderboard ni al ensemble. No lanzar semillas adicionales automáticamente; umbral práctico +1 pp. Los errores de parsing, las frases truncadas y los dominios de código/fórmulas son limitaciones. Se conservan resultados negativos y se filtran de la vista final según la preferencia del usuario.

## Seguimiento y reanudación
La celda de entrenamiento imprime un informe completo cada minuto, además de los registros de evaluación. Guarda checkpoints con optimizador y RNG. Tras una interrupción se puede ejecutar de nuevo el mismo notebook para reanudar; no modificar arquitectura, protocolo ni campaña sobre checkpoints existentes. Los locks evitan duplicar un entrenamiento activo. Artefactos: `outputs/syntax_deep_v2/`.

El ensayo POS anterior quedó detenido por el usuario: checkpoint 1980, mejor checkpoint 900 y BA de desarrollo 25,46%; sin evaluación final de reserva. No se presenta como ensayo completo ni se reanuda aquí. Las variantes antiguas no iniciadas quedaron canceladas.

## Referencias
- [ModernBERT](https://huggingface.co/answerdotai/ModernBERT-base)
- [Berkeley Neural Parser](https://github.com/nikitakit/self-attentive-parser)
- [Sintaxis de constituyentes en atención](https://aclanthology.org/2022.findings-emnlp.173/)
- [Límites de sintaxis predicha](https://aclanthology.org/2021.eacl-main.228/)
'''
def cell(kind,source,id):
    c=dict(cell_type=kind,id=id,metadata={},source=source.splitlines(True))
    if kind=='code':c.update(execution_count=None,outputs=[])
    return c
definitions=f"CORE_SHA256={hashes['core_sha256']!r}\nENGINE_SHA256={hashes['engine_sha256']!r}\nDEEP_EXTENSION_SHA256={hashes['extension_sha256']!r}\n"
preparation='''# The cached parser output is reused; no automatic restart of cancelled fits.
test_syntax_encoding()
if not (SYNTAX_OUT/'features/manifest.json').exists():
    prepare_syntax()  # GPU, frozen parser; included here for standalone execution.
print('Features ready:', SYNTAX_OUT/'features/manifest.json')
'''
preflight='''# Prevent simultaneous copies and collision with another project training.
LOCKS=[]
try:
    for path in [CAMPAIGN/'training.lock', ROOT/'outputs/ideas_convergence_v1/training.lock']:
        lock=path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);LOCKS.append(lock)
    ctx=setup_deep_context()
    preflight_deep(ctx)
except BaseException:
    for lock in LOCKS:lock.close()
    raise
'''
training='''import threading
from IPython.display import display
stop_verbose=threading.Event()
def minute_verbose():
    while not stop_verbose.wait(60):
        try:
            state=json.loads((CAMPAIGN/'state.json').read_text()) if (CAMPAIGN/'state.json').exists() else {}
            report=dict(local_time=dt.datetime.now().astimezone().isoformat(timespec='seconds'),head=HEAD,state=state)
            if state.get('status')=='training':
                folder=CAMPAIGN/state['condition']/f"{state['arm']}_seed{state['seed']}"
                history=json.loads((folder/'history.json').read_text()) if (folder/'history.json').exists() else []
                if history:
                    report['latest_evaluation']=history[-1]
                    report['best_development_checkpoint']=max(history,key=lambda x:(x['dev_ba'],-x['dev_ce'],-x['step']))
                    if len(history)>1:report['seconds_per_step_last_interval']=(history[-1]['elapsed_seconds']-history[-2]['elapsed_seconds'])/(history[-1]['step']-history[-2]['step'])
                report['stop_policy']=POLICY
                report['holdout']='Not evaluated until this fit stops and reloads its selected checkpoint'
            gpu=subprocess.run(['nvidia-smi','--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu,power.draw','--format=csv,noheader'],capture_output=True,text=True,timeout=5)
            report['gpu']=gpu.stdout.strip()
            line=json.dumps(report,ensure_ascii=False)
            with (CAMPAIGN/'verbose_minute.jsonl').open('a') as handle:handle.write(line+'\\n')
            print('VERBOSE_1_MIN',line,flush=True)
        except Exception as error:
            print('VERBOSE_WARNING',repr(error),flush=True)
monitor=threading.Thread(target=minute_verbose,daemon=True);monitor.start()
try:
    run_deep(ctx)
except KeyboardInterrupt:
    previous=json.loads((CAMPAIGN/'state.json').read_text()) if (CAMPAIGN/'state.json').exists() else {}
    save_json(CAMPAIGN/'state.json',dict(status='interrupted_by_user',previous=previous,checkpoints_preserved=True))
    raise
finally:
    stop_verbose.set();monitor.join(timeout=6)
    for lock in LOCKS:lock.close()
'''
book=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='ntl-syntax-deep',display_name='NTL Sintaxis · cabeza profunda',language='python'),name_that_llm=hashes),cells=[
    cell('markdown',intro,'design'),cell('code',f"FEATURES_SHA256={hashes['features_sha256']!r}\n"+features,'features'),
    cell('code',preparation,'prepare-features'),cell('code',core,'core'),cell('code',definitions+engine,'engine'),
    cell('code',pair+extension,'deep-model'),
    cell('markdown','## Comprobaciones previas\nVerifica igualdad de pesos compartidos, controles con señales anuladas, padding, orden jerárquico y gradientes. No inicia el ajuste.','preflight-title'),
    cell('code',preflight,'preflight'),
    cell('markdown','## Entrenar\nEsta celda ejecuta primero sintaxis y después los controles. Interrumpir conserva el último checkpoint periódico.','train-title'),
    cell('code',training,'train'),
    cell('code',"report=json.loads((CAMPAIGN/'results.json').read_text())\nprint('Estado:',report['status'])\nif (CAMPAIGN/'sin_empeoramientos.csv').exists():\n    display(pd.read_csv(CAMPAIGN/'sin_empeoramientos.csv'))\nelse:\n    print('Falta el control de texto con la misma cabeza; no se atribuye todavía una mejora a sintaxis.')\nif report['matched_comparisons']:\n    display(pd.DataFrame([r for r in report['matched_comparisons'] if r['delta_accuracy_pp']>=0]))\nprint('Auditoría completa, incluidos negativos:',CAMPAIGN/'results.json')\n",'results')])
for c in book['cells']:
    if c['cell_type']=='code':ast.parse(''.join(c['source']))
out=ROOT/'outputs/syntax_deep_v2';out.mkdir(parents=True,exist_ok=True)
path=ROOT/'notebooks/convergencia/sintaxis_jerarquica_cabeza_profunda.ipynb'
assert not (out/'state.json').exists(),'Do not rebuild once training starts'
path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
(HERE/'embedded_engine.py').write_text(engine)
spec=Path.home()/'.local/share/jupyter/kernels/ntl-syntax-deep';spec.mkdir(parents=True,exist_ok=True)
(spec/'kernel.json').write_text(json.dumps(dict(argv=[str(ROOT/'.venv-syntax-parser/bin/python'),'-m','ipykernel_launcher','-f','{connection_file}'],display_name='NTL Sintaxis · cabeza profunda',language='python',env=dict(USE_TF='0',USE_FLAX='0')),indent=2)+'\n')
report=dict(status='ready_for_manual_execution',automatic_training_launched=False,
    user_requested_manual_execution=True,head=dict(widths=[768,384,192,96,18],dropout=.25),
    order=['syntax','pos_control','text_control','syntax_shuffled'],seed=44,new_fits=4,
    notebook=str(path.relative_to(ROOT)),hashes=hashes,verbose_interval_seconds=60,
    cancelled_old_pending=['pos_only','syntax_labels_v1/syntax','syntax_labels_v1/syntax_shuffled'])
(ROOT/'reports/syntax_deep_execution_20261113.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
