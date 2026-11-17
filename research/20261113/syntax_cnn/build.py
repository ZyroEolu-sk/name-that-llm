"""Build a standalone manual notebook, without executing its cells."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).parent
OUT = ROOT/'outputs/syntax_cnn_v1'
assert not (OUT/'state.json').exists(), 'Do not rebuild an experiment that has started.'
core = (ROOT/'research/20261110/convergence/embedded_core.py').read_text()
engine = (ROOT/'research/20261113/syntax_deep/embedded_engine.py').read_text()
old = (ROOT/'research/20261113/syntax_deep/extension.py').read_text()
tree = ast.parse(old)
def node_source(name):
    return ast.get_source_segment(old, next(n for n in tree.body if getattr(n, 'name', None) == name))+'\n'

header = '''CAMPAIGN_ID='syntax_cnn_v1'
CAMPAIGN=ROOT/'outputs'/CAMPAIGN_ID
CAMPAIGN.mkdir(parents=True,exist_ok=True)
COMMON['dropout']=.25
BASE_SETUP=setup_context
BASE_INPUTS=inputs_for
ARMS=['syntax','pos_control','text_control','syntax_only']
ARM_LABELS={'syntax':'Texto + POS + sintaxis + CNN/atención',
 'pos_control':'Texto + POS + CNN/atención',
 'text_control':'Texto + CNN/atención',
 'syntax_only':'Texto + POS + sintaxis, sin CNN/atención'}
HEAD=dict(widths=[768,384,192,96,18],dropout=.25,
 cnn=dict(input_width=384,kernels=[2,3,4,5],channels_per_kernel=32,
 attention_layers=2,attention_heads=4,attention_width=128,feedforward_width=256,
 residual_logits_weight=.25,branch_initial_seed=1044))
TEXT_HISTORICAL=ROOT/'outputs/ideas_convergence_v1/originals/control_seed44'
'''
setup = node_source('setup_deep_context').replace('setup_deep_context', 'setup_hybrid_context')
setup = setup.replace("'deep_head'", "'hybrid_head'").replace("'deep_head/protocol.json'", "'hybrid_head/protocol.json'")
setup = setup.replace("capacity_control='syntax vs syntax_shuffled, identical deep architecture'", "cnn_comparison='syntax vs syntax_only; CNN and attention contribution with syntax held fixed'")
setup = setup.replace("primary_comparison='syntax vs pos_control, both deep head'", "primary_comparison='syntax vs pos_control, both CNN and deep head: additional syntax'")
setup = setup.replace("secondary_comparison='syntax vs text_control, both deep head'", "secondary_comparison='syntax vs text_control, both CNN and deep head: POS plus syntax'")
setup = setup.replace("reason='User stopped previous POS experiment, requested more decreasing FC layers, dropout increase and syntax first'", "reason='User requested a separate manual CNN plus syntax notebook; no minute monitor'")
setup = setup.replace('DEEP_EXTENSION_SHA256', 'HYBRID_EXTENSION_SHA256')
pair_source = (ROOT/'research/20261113/syntax_labels/extension.py').read_text()
pair = ast.get_source_segment(pair_source, next(n for n in ast.parse(pair_source).body if getattr(n, 'name', None) == 'pair_comparison'))+'\n'
extension = '\n\n'.join([header, setup, node_source('DeepModel'), node_source('inputs_for'),
                          node_source('initial_hash'), pair, (HERE/'hybrid.py').read_text()])
digest = lambda s: hashlib.sha256(s.encode()).hexdigest()
hashes = dict(core_sha256=digest(core), engine_sha256=digest(engine), hybrid_extension_sha256=digest(extension))
definitions = '\n'.join(f'{k.upper()}={v!r}' for k,v in hashes.items())+'\n'
intro = '''# CNN + atención + sintaxis jerárquica

Notebook de ejecución **manual**, kernel **ml (venv)**. Ejecutar todo inicia primero la combinación y después tres controles. No hay lanzador automático. Usa CUDA y reutiliza las etiquetas POS y sintácticas verificadas del proyecto; no vuelve a ejecutar el parser ni instala librerías.

## Pregunta e hipótesis
¿Aporta la estructura sintáctica información útil a la variante CNN + atención, y aporta esa rama algo al modelo de sintaxis? Las convoluciones pueden reconocer patrones locales y la atención relacionarlos; las etiquetas ofrecen información explícita sobre constituyentes. Es una hipótesis, no una mejora garantizada ni una suma de las mejoras anteriores.

## Arquitectura
Por token, la entrada es **embedding léxico + embedding POS + α × media de cuatro embeddings de ancestros sintácticos**, con α aprendible desde 0,1. Cada nivel tiene su propia tabla de constituyente y límite B/I/E/S. ModernBERT-base conserva RoPE y ajusta todos sus parámetros. El parser que produjo la caché estaba congelado.

```
Entrada con etiquetas → ModernBERT-base (22 bloques)
                     → Linear 768→384 → LayerNorm → GELU → Dropout 0,25
                       ├─ Promedio enmascarado → 384→192→96→18 → logits principales
                       └─ CNN k=2,3,4,5 (32 canales por kernel)
                          → concatenación de 128 canales
                          → posición sinusoidal + 2 bloques de atención (4 cabezas)
                          → promedio y máximo enmascarados → Linear 256→18

Logits finales = logits principales + 0,25 × logits CNN/atención
```

Las capas ocultas de la cabeza usan LayerNorm/GELU/dropout 0,25. La atención añadida también usa dropout 0,25; el dropout del encoder preentrenado se conserva. La CNN mantiene el mecanismo de la variante anterior, adaptando sus entradas de 128 a 384 dimensiones para conservar la cabeza profunda. Se alinean las cuatro convoluciones por el comienzo de ventanas válidas de cinco tokens, como en la implementación histórica. Padding queda excluido; un token resumen evita secuencias de atención vacías en textos muy cortos.

## Cuatro ajustes comparables, semilla 44
| Orden / clave | Entrada | Rama CNN + atención |
|---|---|---|
| 1. `syntax` | Texto + POS + sintaxis | Sí |
| 2. `pos_control` | Texto + POS | Sí |
| 3. `text_control` | Texto | Sí |
| 4. `syntax_only` | Texto + POS + sintaxis | No |

`syntax − pos_control` mide la sintaxis adicional; `syntax − text_control`, POS y sintaxis juntos; `syntax − syntax_only`, la rama CNN/atención bajo sintaxis. No se demuestra una interacción o sinergia estadística con estos contrastes. Los cuatro se ajustan desde la base preentrenada con inicialización compartida comprobada, sin continuar checkpoints de otras campañas. El control sin CNN se repite en este entorno para evitar mezclar entornos e inicializaciones. No incluye otra prueba CNN sin atención.

## Protocolo
Mismos 1.727 textos de ajuste, 432 de validación y 540 de reserva, separados por prompt; máximo 384 subtokenes, mismos datos originales y pérdida. Validación cada 60 pasos, mínimo 600, paciencia de ocho evaluaciones, mejora significativa >0,2 pp y hasta tres reducciones de LR. Tope 12.000 pasos: alcanzarlo sin meseta no se etiqueta convergencia. Selección por balanced accuracy de desarrollo, desempate por pérdida y paso más temprano. Checkpoints periódicos conservan optimizador y RNG.

Solo se imprime el progreso habitual por evaluación: `dev_accuracy` y `dev_ba` son validación; `train_loss` es entrenamiento. No hay informe por minuto. Al finalizar cada ajuste se evalúa su checkpoint seleccionado en reserva. La tabla final informa accuracy, BA, diferencias e IC95 por prompts, conservando también negativos. Una semilla y reserva histórica: evidencia exploratoria. No lanza semillas adicionales; umbral práctico +1 pp.

## Ejecución y aislamiento
Selecciona **ml (venv)** y ejecuta todo cuando haya terminado el entrenamiento anterior. Los locks comprueban que no haya otro entrenamiento del proyecto; si lo hay, la celda termina con un mensaje sin interrumpirlo. Las comprobaciones GPU se ejecutan antes del entrenamiento, al ejecutar este notebook. No se necesita instalar un parser: se requieren las cachés existentes verificadas.

Resultados independientes en `outputs/syntax_cnn_v1/`. Para reanudar, vuelve a ejecutar todo en un kernel libre; no cambies el código o protocolo después de crear checkpoints. Las celdas contienen todas las definiciones de entrenamiento y no importan módulos Python del proyecto; requieren sus datos, cachés y el modelo preentrenado local.
'''
locks = '''# Detectar conflictos antes de cargar el modelo en GPU.
LOCKS=[]
try:
    for path in [CAMPAIGN/'training.lock', ROOT/'outputs/ideas_convergence_v1/training.lock']:
        lock=path.open('a')
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BaseException:
            lock.close()
            raise
        LOCKS.append(lock)
    ctx=setup_hybrid_context()
    preflight_hybrid(ctx)
except BaseException as error:
    for lock in LOCKS: lock.close()
    LOCKS=[]
    if isinstance(error, BlockingIOError):
        raise RuntimeError('Ya hay un entrenamiento activo. Espera a que termine y vuelve a ejecutar esta celda.') from error
    raise
'''
training = '''# Solo entrenamiento y sus evaluaciones; sin monitor por minuto.
if not LOCKS or any(lock.closed for lock in LOCKS):
    raise RuntimeError('Ejecuta primero la celda de comprobaciones para adquirir los locks.')
try:
    run_hybrid(ctx)
except KeyboardInterrupt:
    state_path=CAMPAIGN/'state.json'
    previous=json.loads(state_path.read_text()) if state_path.exists() else {}
    save_json(state_path,dict(status='interrupted_by_user',previous=previous,checkpoints_preserved=True))
    raise
finally:
    for lock in LOCKS: lock.close()
    LOCKS=[]
'''
results = '''from IPython.display import display
path=CAMPAIGN/'results.json'
if path.exists():
    report=json.loads(path.read_text())
    print('Estado:',report['status'])
    table=pd.DataFrame(report['summary'])
    if not table.empty:
        table['modelo']=table['arm'].map(ARM_LABELS)
        display(table[['modelo','accuracy','balanced_accuracy','selected_step','stop_reason']].style.format({'accuracy':'{:.2%}','balanced_accuracy':'{:.2%}'}))
    comparisons=pd.DataFrame(report['matched_comparisons'])
    if not comparisons.empty:
        display(comparisons[['comparison','control_accuracy','variant_accuracy','delta_accuracy_pp','paired_prompt_95_interval_pp']].style.format({'control_accuracy':'{:.2%}','variant_accuracy':'{:.2%}','delta_accuracy_pp':'{:+.2f}'}))
    print('Resultados completos, incluidos negativos:',path)
else:
    print('Todavía no hay ajustes completos; no hay mejora final que informar.')
'''
def cell(kind, source, name):
    c = dict(cell_type=kind, id=name, metadata={}, source=source.splitlines(True))
    if kind == 'code':
        ast.parse(source)
        c.update(execution_count=None, outputs=[])
    return c
book = dict(nbformat=4, nbformat_minor=5, metadata=dict(
    kernelspec=dict(name='ml', display_name='ml (venv)', language='python'), name_that_llm=hashes), cells=[
    cell('markdown', intro, 'design'), cell('code', core, 'core'),
    cell('code', definitions+engine, 'engine'), cell('code', extension, 'hybrid'),
    cell('markdown', '## Comprobaciones GPU\nVerifica cachés, controles, máscaras, inicialización y gradientes antes de entrenar.', 'preflight-title'),
    cell('code', locks, 'preflight'), cell('markdown', '## Entrenar\nPrimero la combinación; después los tres controles.', 'train-title'),
    cell('code', training, 'train'), cell('code', results, 'results')])
target = ROOT/'notebooks/convergencia/cnn_atencion_sintaxis.ipynb'
target.write_text(json.dumps(book, ensure_ascii=False, indent=1)+'\n')
(HERE/'embedded_extension.py').write_text(extension)
report = dict(status='ready_for_manual_execution', automatic_training_launched=False,
    notebook=str(target.relative_to(ROOT)), kernel='ml', hashes=hashes,
    arms=['syntax','pos_control','text_control','syntax_only'], seed=44,
    validation='Python cells parsed; GPU preflight runs when user executes notebook',
    minute_verbose=False)
(ROOT/'reports/syntax_cnn_preparation_20261113.json').write_text(json.dumps(report, indent=2)+'\n')
print(target)
