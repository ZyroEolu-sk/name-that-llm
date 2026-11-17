"""Record the user's manual-execution handoff and supersede obsolete queues."""
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
path=ROOT/'AGENTS.md';text=path.read_text()
marker='## Cambio posterior: cabeza profunda y ejecución manual'
addition='''## Cambio posterior: cabeza profunda y ejecución manual

El usuario pidió más capas FC decrecientes y algo más de dropout, después
**parar POS y priorizar sintaxis**, y finalmente **abrir el notebook para
ejecutarlo él mismo**. Esta es la instrucción vigente: no lanzar automáticamente
los ajustes nuevos ni reanudar POS o la cola antigua.

Notebook vigente: `notebooks/convergencia/sintaxis_jerarquica_cabeza_profunda.ipynb`.
Kernel: `NTL Sintaxis · cabeza profunda`, con `.venv-syntax-parser/bin/python`.
Se ejecuta manualmente con Ejecutar todo. Modelo ModernBERT-base, 22 bloques de
encoder, cabeza 768→384→192→96→18, LayerNorm/GELU y dropout 0,25 en las tres
capas ocultas. El primer bloque se aplica por token, luego promedio con máscara,
después las otras capas. El dropout del encoder no se cambia incidentalmente.

Orden de ajustes nuevos: syntax, pos_control, text_control, syntax_shuffled;
todos con la misma cabeza profunda y seed44. Primero sintaxis por petición del
usuario. Comparar con el 25,93% histórico cambia también la cabeza; no atribuir
esa diferencia solo a sintaxis. Los controles nuevos aíslan las aportaciones.
La celda de entrenamiento imprime toda la información disponible **cada minuto**
(preferencia posterior a cinco minutos), además del verbose por evaluación.

Campaña nueva `outputs/syntax_deep_v2/`; consultar protocolo, preflight, state,
training.lock y procesos antes de actuar. `reports/syntax_deep_execution_20261113.json`
indica ready_for_manual_execution hasta que el usuario ejecute. El constructor
está en `research/20261113/syntax_deep/build.py`; no reconstruir sobre entrenamientos.

POS quedó detenido sin evaluación de reserva: checkpoint 1980 con optimizador
y RNG, seleccionado 900, BA de desarrollo 25,46%. POS-only no empezó y queda
cancelado. El pipeline antiguo de sintaxis se detuvo antes de entrenar; sus dos
ajustes no deben relanzarse. Ver `reports/pos_stop_syntax_priority_20261113.json`.

La extracción sintáctica en GPU sí terminó: 2.699 filas en ~233 s. Caché y árboles
en `outputs/syntax_labels_v1/features/`, reutilizados por v2. Se corrigió el uso
de inference_mode porque TreeCRF necesita autograd interno al decodificar; los
pesos del parser permanecen congelados. La identidad del intento fallido está
archivada, sin filas aceptadas, en features_failed_inference_mode.

'''
if marker not in text:path.write_text(text.replace('\n\n','\n\n'+addition,1))
path=ROOT/'ideas-name-that-llm.html';html=path.read_text()
html=html.replace('prueba en ejecución local, resultado pendiente.','prueba detenida por el usuario antes de evaluar reserva; checkpoint conservado.')
old='<h1 id="seccion-30">Sintaxis jerárquica sumada a texto + POS</h1>'
note='''<p><strong>Actualización posterior: ejecución manual con cabeza profunda.</strong> El usuario pidió parar POS, aumentar la cabeza a 768→384→192→96→18 con dropout 0,25 y abrir el notebook para ejecutarlo personalmente. Los árboles de 2.699 textos ya se extrajeron en GPU. Se ejecuta primero sintaxis, luego controles POS y texto con la misma cabeza, y sintaxis desordenada. No se ha lanzado automáticamente el entrenamiento v2.</p>
<p><a href="notebooks/convergencia/sintaxis_jerarquica_cabeza_profunda.ipynb">Notebook vigente: sintaxis y cabeza profunda</a> · <a href="reports/syntax_deep_execution_20261113.json">Estado y resultados v2</a>. Verbose completo cada minuto dentro del notebook. El diseño v1 de abajo queda como antecedente y sus ajustes no se lanzaron.</p>'''
if 'Actualización posterior: ejecución manual con cabeza profunda.' not in html:html=html.replace(old,old+'\n'+note,1)
html=html.replace('Texto + POS y misma arquitectura con recorridos desordenados. Resultado pendiente.','Cabeza profunda 768→384→192→96→18, dropout 0,25; controles con la misma cabeza. Listo para ejecución manual.')
path.write_text(html)
comparison='''# Current syntax experiment: manual execution, deeper head, matched controls.
p='outputs/syntax_deep_v2/results.json'
if not (ROOT/p).exists():
 display(Markdown('**Sintaxis con cabeza profunda: lista para ejecución manual.** Cabeza 768→384→192→96→18; dropout 0,25. Los árboles ya están extraídos. El ensayo POS anterior se detuvo sin evaluar reserva.'))
else:
 x=read(p);protocol='Cabeza profunda; 540 originales; seed44; parada por desarrollo'
 for r in x['summary']:
  add('Sintaxis y cabeza profunda',r['arm'],r['balanced_accuracy'],p,protocol,r['accuracy'],'una semilla')
 for r in x['matched_comparisons']:
  contrast('Sintaxis y cabeza profunda',r['comparison'],r['control_balanced_accuracy'],r['variant_balanced_accuracy'],p,protocol,np.asarray(r['paired_prompt_95_interval_pp'])/100,r['control_accuracy'],r['variant_accuracy'],note='Controles con la misma cabeza; reserva histórica exploratoria')
 for r in x['historical_comparisons']:
  contrast('Cambio completo de receta y cabeza',r['comparison'],r['control_balanced_accuracy'],r['variant_balanced_accuracy'],p,'Cabezas distintas; efecto total de receta',np.asarray(r['paired_prompt_95_interval_pp'])/100,r['control_accuracy'],r['variant_accuracy'],note='No atribuir la diferencia solo a POS o sintaxis')
'''
path=ROOT/'notebooks/comparacion_todos_los_experimentos.ipynb';book=json.loads(path.read_text())
cell=next(c for c in book['cells'] if c.get('id')=='syntax-labels-results-20261113')
old_comparison=''.join(cell['source']);cell.update(source=comparison.splitlines(True),execution_count=None,outputs=[])
pos_cell=next(c for c in book['cells'] if c.get('id')=='pos-labels-results-20261113')
pos_old=''.join(pos_cell['source'])
pos_new=pos_old.replace("pos_status.append(dict(variante=label,estado='Pendiente de resultado final'))","pos_status.append(dict(variante=label,estado='Detenido por el usuario, sin reserva' if arm=='text_pos' else 'Cancelado sin iniciar'))")
pos_cell.update(source=pos_new.splitlines(True),execution_count=None,outputs=[])
path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
path=ROOT/'research/20261110/comparison_all/report_cells.py';source=path.read_text()
if old_comparison in source:source=source.replace(old_comparison,comparison,1)
if pos_old in source:source=source.replace(pos_old,pos_new,1)
path.write_text(source)
(ROOT/'research/20261113/syntax_deep/comparison_cell.py').write_text(comparison)
print('Manual handoff recorded. No automatic training started.')
