"""Prepare self-contained priority notebooks; does not train."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
core = (ROOT/'research/20261110/convergence/embedded_core.py').read_text()
engine = (ROOT/'research/20261110/convergence/engine.py').read_text()
preparation = (HERE/'preparation.py').read_text()
reporting = (HERE/'reporting.py').read_text()
engine = engine.replace("CAMPAIGN_ID='ideas_convergence_v1'", "CAMPAIGN_ID='priority_word_perturbations_v1'")
line = "    frame=pd.concat([original,aug[['id','prompt_id','text','model']]],ignore_index=True) if augmentation else original.copy()"
assert engine.count(line) == 1
engine = engine.replace(line, line + "\n    if condition in PERTURBATIONS:\n        frame,source_hashes['training_snapshot']=install_training_snapshot(frame,splits,condition)")
engine = engine.replace('total=90,pid=os.getpid()', 'total=2,pid=os.getpid()')
sha = lambda s: hashlib.sha256(s.encode()).hexdigest()
combined = engine + preparation
constants = f"CORE_SHA256={sha(core)!r}\nENGINE_SHA256={sha(combined)!r}\n"
def cell(kind, text, ident):
    item = dict(cell_type=kind, id=ident, metadata={}, source=text.splitlines(True))
    if kind == 'code':
        compile(text, ident, 'exec')
        item.update(execution_count=None, outputs=[])
    return item

for condition, name, title in [('word_permutation','permutacion_palabras','Permutar algunas palabras'),
                                ('word_omission','omision_palabras','Omitir algunas palabras')]:
    path = ROOT/f'notebooks/convergencia/{name}.ipynb'
    if path.exists():
        raise RuntimeError('Notebook already exists; do not overwrite execution')
    intro = f'''# {title}: prueba prioritaria con ModernBERT

El usuario pidió pausar la cola local y priorizar permutación y omisión. Se usa ModernBERT-base totalmente entrenable, semilla 44, las mismas particiones por prompt y la misma política hasta meseta que el control ya terminado. El control tiene 25,93 % de accuracy en los 540 originales de reserva. No es una puntuación de Kaggle ni una estimación independiente final.

## Hipótesis y tratamiento

Comprobar si una perturbación ligera de palabras durante el ajuste mejora la generalización a textos originales. Se selecciona la misma mitad de los ejemplos de ajuste dentro de cada autor. En permutación se intercambia el valor de un 10 % de las posiciones de palabras mediante un desplazamiento circular, al menos dos posiciones; en omisión se elimina un 10 %, al menos una palabra. El regex que define palabra figura en el código. Puntuación y espacios quedan intactos. La omisión puede dejar espacios adicionales: es parte de esta receta experimental, no una eliminación semántica perfecta.

Las transformaciones son estáticas y deterministas, guardadas por separado en `data/experiments/word_perturbations_v001/`. No aumentan el número de entradas por época: cada época mantiene 1.727 ejemplos, etiquetas, orden de muestreo y actualizaciones comparables. No son respuestas nuevas auténticas. Los 432 originales de desarrollo y los 540 de reserva nunca se transforman ni aportan fragmentos.

## Control, selección y límites

Se reutiliza `outputs/ideas_convergence_v1/originals/control_seed44/`: mismo checkpoint inicial, arquitectura, precisión BF16, GPU, optimizador, batch efectivo, tasas y particiones. Se verifican hashes de predicciones e igualdad de parámetros de protocolo e inicialización. Cada condición selecciona su checkpoint solo con desarrollo y para con la misma política, por lo que sus pasos finales pueden diferir. Una configuración al 10 % y una semilla no agotan esta idea.

Las diferencias de accuracy/BA se evalúan sobre los mismos 540 originales y el intervalo se obtiene remuestreando los 30 prompts completos. El intervalo no incluye toda la variabilidad entre semillas. El umbral posterior de 1 punto solo decide si merece estudiar otra semilla; no demuestra significación. No se lanza otra semilla automáticamente en este piloto prioritario.

## Implementación reproducible

Todo el entrenamiento está embebido debajo. El lanzador solo ejecuta este notebook. No importa módulos de entrenamiento del proyecto ni modifica la campaña anterior.
'''
    n = dict(nbformat=4, nbformat_minor=5, metadata={
        'kernelspec':dict(name='ntl-modernbert-common',display_name='NTL ModernBERT',language='python'),
        'name_that_llm_priority':dict(condition=condition,core_sha256=sha(core),engine_sha256=sha(combined))},
        cells=[cell('markdown',intro,'description'),cell('code',constants+core,'model-and-sampler'),
               cell('code',engine,'training-engine'),cell('code',preparation,'snapshot'),
               cell('code',reporting,'paired-evaluation'),
               cell('code',f"snapshot = prepare_snapshot()\nprint(snapshot['counts'])\nnotebook_run([dict(condition={condition!r}, arm='control', seed=44)])\ncomparison = compare_priority({condition!r})\n",'execute')])
    path.write_text(json.dumps(n,indent=1,ensure_ascii=False)+'\n')
    print(path.relative_to(ROOT))
(HERE/'priority_engine.py').write_text(engine)
