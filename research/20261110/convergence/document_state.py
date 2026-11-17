from pathlib import Path
import json,hashlib,datetime,zipfile
import nbformat as nb
ROOT=Path(__file__).resolve().parents[3]
files={'cnn_embeddings':'cnn','stylometry_tfidf':'style','siamese_hard_negatives':'triplet','conv_transformer':'conv_transformer','style_memory':'memory','prompt_subspace':'subspace'}
backup=ROOT/'outputs/notebook_backups/ideas_before_convergence_links_20261110.zip'
if not backup.exists():
 with zipfile.ZipFile(backup,'w',compression=zipfile.ZIP_DEFLATED) as z:
  for stem in files:z.write(ROOT/f'notebooks/{stem}.ipynb',arcname=stem+'.ipynb')
for stem,arm in files.items():
 path=ROOT/f'notebooks/{stem}.ipynb';book=nb.read(path,as_version=4)
 if any('Seguimiento de convergencia — 10 de noviembre' in c.source for c in book.cells):continue
 book.cells.append(nb.v4.new_markdown_cell(f'''## Seguimiento de convergencia — 10 de noviembre

El entrenamiento hasta meseta de esta misma idea está en [{stem}.ipynb](convergencia/{stem}.ipynb). El [modelo base](convergencia/modelo_base.ipynb) comparte política y particiones. Las salidas anteriores conservan el presupuesto fijo de 300 pasos y no se reetiquetan como convergencia.

La [comparación general](comparacion_todos_los_experimentos.ipynb) muestra accuracy base → idea, BA, cambios e intervalos. La siguiente celda solo consulta resultados completos; no inicia entrenamientos. Los que alcancen un límite sin meseta aparecen como `max_budget_not_converged`.
'''))
 book.cells.append(nb.v4.new_code_cell(f'''from pathlib import Path
import json
import pandas as pd
from IPython.display import display
review_root=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
review_rows=[]
for review_path in (review_root/'outputs/ideas_convergence_v1').glob('*/{arm}_seed*/complete.json'):
    result=json.loads(review_path.read_text())
    control_path=review_path.parent.parent/f"control_seed{{result['seed']}}"/'complete.json'
    control=json.loads(control_path.read_text()) if control_path.exists() else None
    review_rows.append({{'Condición':result['condition'],'Semilla':result['seed'],
        'Accuracy base':None if control is None else control['accuracy'],'Accuracy idea':result['accuracy'],
        'Cambio (pp)':None if control is None else 100*(result['accuracy']-control['accuracy']),
        'Pasos':result['optimizer_steps'],'Parada':result['stop_reason']}})
if review_rows:
    display(pd.DataFrame(review_rows).style.format({{'Accuracy base':'{{:.2%}}','Accuracy idea':'{{:.2%}}','Cambio (pp)':'{{:+.2f}}'}},na_rep='Pendiente').hide(axis='index'))
else:
    print('Todavía no hay ajustes hasta meseta terminados para esta idea.')
'''))
 nb.write(book,path)
intro='''# Reanudación y seguimiento — 10 de noviembre de 2026

El usuario pidió entrenar todas las ideas hasta meseta, comparar accuracy base/idea y repartir parte del trabajo en Kaggle. La nueva batería tiene **90 ajustes**: 84 = siete brazos × cuatro condiciones × tres semillas, más seis de mezclas/control. No incluye implementar focal loss ni modificar el ensemble Reliable 0,632; ese trabajo sigue pendiente y separado.

## Trabajos activos

- El experimento antiguo de mezclas se reanudó desde checkpoint con `research/20261109/splice_originals/execute_notebook.py`. No duplicarlo ni modificar su notebook mientras siga activo. Su variante terminó con 31,11 % en 540 originales; el control seguía entrenando al preparar este documento. Consultar su estado actual abajo.
- `research/20261110/convergence/execute_queue.py` ejecuta los respectivos notebooks bajo `notebooks/convergencia/`. Espera al entrenamiento anterior y a GPU libre. La lógica de entrenamiento está íntegra en cada notebook, con copia fuente auditada en `research/20261110/convergence/engine.py` y `embedded_core.py`.
- 76 ajustes están asignados a local. Kaggle recibe originales de semillas 42 y 43: siete brazos por semilla, sin lotes privados de respuestas. El primer intento usó un kernelspec local inexistente en Kaggle; la versión corregida usa python3. Semilla 43 v2 aceptada; semilla 42 v2 inicialmente rechazada por máximo de dos sesiones GPU, mientras v1 inválida seguía en cola. El monitor reintenta **solo esa corrección conocida**, como máximo cada 10 minutos, y registra respuestas inciertas sin reenviarlas.
- Las GPU/precisiones se registran por ajuste. Control e ideas de cada condición/semilla comparten host. No ocultar el cambio de hardware/precisión al interpretar augmentation entre condiciones.

## Política y comparaciones

Evaluar BA de desarrollo cada 60 pasos; mínimo 600 (5.179 en mezclas). Paciencia 8, min_delta 0,002; dividir LR por dos hasta tres veces, después otra paciencia para parar por meseta. Warmup 60. Checkpoint con mayor BA real, empate menor CE. Los topes 12.000/20.716 se marcan `max_budget_not_converged`, nunca como convergencia. No garantiza el máximo accuracy global.

Los 432 originales de desarrollo eligen checkpoint/parada; los 540 de reserva evalúan. Ningún fragmento reservado se incorpora a entrenamiento. La reserva histórica da evidencia exploratoria. El código y los hashes se verificaron antes de lanzar; el informe técnico es `reports/convergence_preflight_20261110.json`.

El [notebook de comparación completa](comparacion_todos_los_experimentos.ipynb) incluye 140 filas iniciales, 56 contrastes, 84 ajustes ModernBERT históricos y 10 envíos a Kaggle, con fuentes y apéndice. No todos esos registros son ensayos independientes: hay medias, ensembles y variantes sobre las mismas predicciones. El dispatcher lo refresca al terminar ajustes y al importar resultados remotos. Fuente y refresco: `research/20261110/comparison_all/`.

## Reanudar

Primero comprobar procesos, `queue.lock`, `training.lock`, estados y versiones remotas. Si no está ejecutándose la cola:

```bash
/home/sheng/venvs/ml/bin/python -u research/20261110/convergence/execute_queue.py
```

No volver a ejecutar `build.py` sobre notebooks que estén entrenando: es un generador de preparación, no un reanudador. El dispatcher reanuda estados completos con modelo/optimizador/RNG/posición de muestreo; reutiliza completos. Los pesos elegidos quedan en `selected.pt`; el optimizador de ajustes con meseta se descarta tras guardar todas las métricas, los de ajustes incompletos o limitados se conservan.

Kaggle continúa con el equipo apagado. La cola y el monitor locales necesitan que este equipo permanezca encendido. No hay apagados programados ni nuevas entregas al concurso en esta batería.
'''
code='''from pathlib import Path
import json
from IPython.display import display,Markdown
ROOT=next(p for p in [Path.cwd(),*Path.cwd().parents] if (p/'data/train.csv').exists())
for rel in ['outputs/experiments/splice_originals_v001/state.json','outputs/ideas_convergence_v1/queue_state.json','outputs/ideas_convergence_v1/state.json','outputs/ideas_convergence_v1/remote_state.json','reports/convergence_execution_20261110.json','reports/comparison_all_20261110/manifest.json']:
    path=ROOT/rel
    if path.exists():
        obj=json.loads(path.read_text());obj.pop('jobs',None);obj.pop('sources',None)
        display(Markdown('### '+rel));print(json.dumps(obj,indent=2,ensure_ascii=False))
'''
book=nb.v4.new_notebook(cells=[nb.v4.new_markdown_cell(intro),nb.v4.new_code_cell(code)],metadata={'kernelspec':{'name':'ml','display_name':'ML','language':'python'}})
nb.write(book,ROOT/'notebooks/estado_y_reanudacion_20261110.ipynb')
p=ROOT/'AGENTS.md';s=p.read_text();heading='## Reanudación actualizada el 10 de noviembre de 2026'
if heading not in s:
 content='''
## Reanudación actualizada el 10 de noviembre de 2026

Leer ahora primero `notebooks/estado_y_reanudacion_20261110.ipynb` y
`reports/convergence_execution_20261110.json`. La batería hasta meseta ya tiene
implementación y una cola local activa; no seguir describiéndola como un plan
sin lanzar. Son 90 ajustes, 76 asignados a local y 14 a Kaggle. Consultar
`outputs/ideas_convergence_v1/queue_state.json`, `state.json`, `remote_state.json`
y procesos/locks antes de reanudar. La cola espera al control de mezclas anterior,
reanudado después del apagado; no duplicar ni interrumpir ese entrenamiento.

Los notebooks de entrenamiento respectivos están en `notebooks/convergencia/`;
las seis ideas originales tienen enlaces y lectura de los resultados nuevos.
`research/20261110/convergence/execute_queue.py` solo orquesta notebooks e importa
resultados; todas las definiciones de entrenamiento están embebidas en ellos.
`reports/convergence_preflight_20261110.json` registra las comprobaciones.
Topes sin meseta se etiquetan `max_budget_not_converged`; no garantizar máximos.

El usuario autorizó paralelizar en Kaggle. Se envían únicamente código y fuentes
oficiales/públicas, sin lotes privados generados. Kernels reales:
`shengkaizhu/ntl-convergence-originals-seed-42-v1` y
`shengkaizhu/ntl-convergence-originals-seed-43-v1`. El kernelspec de v1 fue
incorrecto; v2 usa python3. La corrección de seed42 quedó inicialmente bloqueada
por dos sesiones GPU simultáneas; el monitor registra y reintenta esa subida
conocida, no peticiones inciertas. Consultar versiones reales antes de subir.
No confundir aceptado/QUEUED con entrenamiento activo o completado.

`notebooks/comparacion_todos_los_experimentos.ipynb` y
`reports/comparison_all_20261110/` comparan todas las pruebas accesibles, con
accuracy base/idea, BA, intervalos y fuentes. Se actualizan desde la cola.
El índice detallado incluye copias, rejillas y épocas; no sumarlas como ensayos
independientes. Se preservan todos los resultados históricos de presupuesto fijo.
Reliable 0,632 + mezclas sigue como borrador separado, no lanzado. Focal loss no
se ha implementado. Mantener estas distinciones en respuestas al usuario.

'''
 s=s.replace('# Instrucciones para trabajar en Name That LLM\n','# Instrucciones para trabajar en Name That LLM\n'+content,1);p.write_text(s)
print('Saved per-idea links, handoff notebook and AGENTS continuation state.')
