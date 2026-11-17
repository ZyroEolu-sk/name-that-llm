"""Build a standalone notebook, without modifying historical experiments."""
import ast
import hashlib
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).parent
core=(ROOT/'research/20261110/convergence/embedded_core.py').read_text()
engine=(ROOT/'research/20261110/convergence/engine.py').read_text()
# Keep the recipe and sampling unchanged. The new arms share the control trunk.
old="ROOT/BASE_RUN/f'{arm}_seed{seed}'/'gradient_audit.json'"
assert engine.count(old)==1
engine=engine.replace(old,"ROOT/BASE_RUN/f'control_seed{seed}'/'gradient_audit.json'")
# Audit actual nonzero-gradient coordinates (the historical prefix test could
# sample unused lexical rows). This is the existing Nov 11 correction.
old="before={n:p.detach().flatten()[:4096].float().cpu().clone() for n,p in watched}"
assert engine.count(old)==1
engine=engine.replace(old,"""audit_indices={n:p.grad.detach().flatten().abs().topk(min(4096,p.numel())).indices for n,p in watched}
                assert all(p.grad.detach().flatten()[audit_indices[n]].abs().max()>0 for n,p in watched)
                before={n:p.detach().flatten()[audit_indices[n]].float().cpu().clone() for n,p in watched}""")
engine=engine.replace("p.detach().flatten()[:4096].float().cpu()-before[n]","p.detach().flatten()[audit_indices[n]].float().cpu()-before[n]")
engine=engine.replace("completed=len(list(CAMPAIGN.glob('*/*/complete.json'))),total=90","completed=len(list(CAMPAIGN.glob('*/*/complete.json'))),total=2")
extension=(HERE/'extension.py').read_text()
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
for source in [core,engine,extension]:ast.parse(source)
intro='''# ¿Aporta información útil el texto junto con sus etiquetas POS?

## Pregunta e hipótesis
La petición confirmada es **texto original + etiquetas gramaticales**, no posiciones explícitas. POS identifica categorías como nombre o verbo. La hipótesis es que suministrar estas categorías reduzca la necesidad de inferirlas y ayude a atribuir el generador. No se presupone mejora. ModernBERT ya usa RoPE para representar posiciones.

## Diseño y controles
Semilla 44; solo originales; 1.727 filas de ajuste, 432 de desarrollo y 540 de reserva histórica, agrupadas por prompt. Control original reutilizado únicamente tras verificar hashes, receta, particiones, pesos iniciales y entorno. Comparación principal: **texto + POS frente a texto**. Diagnóstico secundario: **POS sin embeddings léxicos de las palabras etiquetadas**; conserva segmentación de subpalabras, longitud, tokens de espacio y especiales, y por tanto no es una representación puramente sintáctica.

Etiquetador NLTK averaged_perceptron_tagger_eng preentrenado y congelado; se registran versión y hashes locales. No se ajusta con autores, desarrollo ni reserva. Cada texto se etiqueta por separado, únicamente hasta el final del prefijo visible al tokenizer. Spans Treebank y máxima intersección de caracteres alinean cada subtoken; empate: primera palabra. Espacios aislados, padding y especiales tienen etiqueta NONE.

## Representación
Para subtoken t, embedding léxico e_t de dimensión d=768 y etiqueta p_t, la entrada combinada es u_t=e_t+E_POS[p_t]. E_POS es una tabla aprendida de K×d valores, inicializada con N(0,0.02²), fila NONE nula. El control anulado E_POS[0]=0 reproduce el control textual en evaluación. La variante POS sola utiliza u_t=1[p_t=NONE]e_t+E_POS[p_t]. Conservamos atención, RoPE, pooling con máscara, cabeza, pérdida, muestreo y tasas de aprendizaje. La rama añade K×768 parámetros; sin un control de capacidad o etiquetas aleatorias, una mejora no demostraría por sí sola que su causa sea la gramática.

Todos los parámetros se ajustan, incluidos el encoder y la tabla POS. La selección se hace por BA de desarrollo, desempate CE y paso más temprano. La parada usa meseta, tres reducciones de LR y tope de 12.000 pasos: alcanzar el tope se etiqueta max_budget_not_converged. Cada variante puede parar en un paso diferente bajo la misma regla; no se afirma presupuesto realizado idéntico.

## Evaluación y límites
Accuracy, BA y diferencia pareada; IC95 por remuestreo de 30 prompts completos (5.000 réplicas). La reserva contiene una fila por clase y prompt; por eso accuracy y BA coinciden también en el bootstrap. No añadir semillas automáticamente; una mejora menor de +1 pp no merece repetición según la política vigente. Una semilla y una reserva ya consultada son exploratorias, no confirmación ni mejora del ensemble o leaderboard. Se conservan resultados negativos para auditoría y se omiten de la exportación de mejoras.

Las etiquetas predichas pueden ser incorrectas, especialmente en fórmulas y código; el etiquetado por documento no incorpora un segmentador de frases. Las etiquetas no sustituyen la posición ni eliminan el aprendizaje de relaciones sintácticas.

## Fuentes
- [Modelo ModernBERT, Answer.AI](https://huggingface.co/answerdotai/ModernBERT-base)
- [Tokenizador y spans Treebank, NLTK](https://www.nltk.org/api/nltk.tokenize.treebank.html)
- [PerceptronTagger, NLTK](https://www.nltk.org/api/nltk.tag.perceptron.html)

## Ejecución
Las definiciones están embebidas abajo; el lanzador solo ejecuta este notebook con locks. Abrirlo no entrena: NTL_POS_RUN=1 habilita las dos pruebas. Artefactos y checkpoints en outputs/pos_labels_v1. El control histórico no se sobrescribe.
'''
def cell(kind,source,id):
    c=dict(cell_type=kind,id=id,metadata={},source=source.splitlines(True))
    if kind=='code':c.update(execution_count=None,outputs=[])
    return c
hashes=dict(core_sha256=sha(core),engine_sha256=sha(engine),extension_sha256=sha(extension))
definitions=f"CORE_SHA256={hashes['core_sha256']!r}\nENGINE_SHA256={hashes['engine_sha256']!r}\nEXTENSION_SHA256={hashes['extension_sha256']!r}\n"
book=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='ntl-pos-labels',display_name='NTL POS',language='python'),name_that_llm=hashes),cells=[
    cell('markdown',intro,'design'),cell('code',core,'common-core'),cell('code',definitions+engine,'training-engine'),
    cell('code',extension,'pos-extension'),
    cell('code',"# Protect GPU use against both this experiment and the historical queue.\nLOCKS=[]\nfor path in [CAMPAIGN/'training.lock',ROOT/'outputs/ideas_convergence_v1/training.lock']:\n    lock=path.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);LOCKS.append(lock)\nctx=setup_pos_context()\npreflight(ctx)\n",'preflight'),
    cell('code',"if os.environ.get('NTL_POS_RUN')=='1':\n    run_pos(ctx)\nelse:\n    print('Preflight only: no training launched.')\n",'run'),
    cell('code',"control=json.loads((BASELINE/'complete.json').read_text())\nview=[dict(variante='Texto original — control',accuracy=control['accuracy'],balanced_accuracy=control['balanced_accuracy'],delta_pp=0.,lectura='Control reutilizado')]\nif (CAMPAIGN/'comparisons.json').exists():\n    for r in json.loads((CAMPAIGN/'comparisons.json').read_text()):\n        if r['delta_accuracy_pp']>=0:\n            view.append(dict(variante=r['arm'],accuracy=r['variant_accuracy'],balanced_accuracy=r['variant_balanced_accuracy'],delta_pp=r['delta_accuracy_pp'],lectura='Inconcluso' if r['interval_includes_zero'] else 'Mejora observada; confirmar'))\ndisplay(pd.DataFrame(view))\nprint('Resultados completos, incluidos empeoramientos: outputs/pos_labels_v1/all_results.csv')\n",'results')])
path=ROOT/'notebooks/convergencia/texto_y_etiquetas_pos.ipynb'
if path.exists():
    assert not (ROOT/'outputs/pos_labels_v1/execution_state.json').exists(), 'Do not rebuild an executing notebook'
path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
(HERE/'embedded_engine.py').write_text(engine)
report=dict(status='prepared',seed=44,new_fits=['text_pos','pos_only'],control='originals/control_seed44',
    notebook=str(path.relative_to(ROOT)),hashes=hashes,automatic_extra_seeds=False,
    user_clarification='Texto original + etiquetas POS',execution_host='local')
(ROOT/'reports/idea_pos_labels_20261113.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
html_path=ROOT/'ideas-name-that-llm.html';html=html_path.read_text()
if 'id="seccion-29"' not in html:
    html=html.replace('</nav>','<a class="level-1" href="#seccion-29">Texto + etiquetas POS</a></nav>',1)
    row='<tr><td><a href="#seccion-29">Texto + etiquetas POS</a></td><td>ModernBERT con embeddings POS alineados; POS solo como diagnóstico. Semilla 44, parada por desarrollo.</td><td>Control original verificado; mismas particiones, inicialización compartida y receta. Resultado pendiente.</td></tr>\n'
    anchor='<tr><td>Rasgos lingüísticos y memoria</td>'
    assert anchor in html;html=html.replace(anchor,row+anchor,1)
    section='''<h1 id="seccion-29">Texto original junto con etiquetas gramaticales POS</h1>
<p><strong>Solicitado el 13 de noviembre de 2026; prueba preparada, resultado pendiente.</strong> Combinar el texto original con categorías gramaticales predichas por un etiquetador POS. La aclaración del usuario es texto + etiquetas; POS no significa posición. ModernBERT ya codifica posiciones con RoPE. La hipótesis es facilitar información gramatical, no eliminar el aprendizaje de sintaxis.</p>
<p>El piloto usa el etiquetador NLTK local y añade a cada embedding de subpalabra el embedding de su etiqueta alineada. No inserta palabras artificiales ni recorta texto adicional. Compara texto + POS con el control textual de semilla 44; añade POS sin embeddings léxicos de las palabras como diagnóstico. Este último conserva segmentación, longitud, espacios y especiales. Mismos 1.727 originales de ajuste, 432 de desarrollo y 540 de reserva, separados por prompt; misma receta y parada por desarrollo.</p>
<p>El control se reutiliza tras verificar pesos iniciales, protocolo, entorno, hashes y predicciones. La tabla POS añade parámetros: una mejora por sí sola no demuestra causalidad gramatical. Los errores del etiquetador y las fórmulas o código son limitaciones. No se repiten mejoras menores de +1 pp; no se lanzan más semillas automáticamente. La reserva histórica y una semilla solo permiten conclusiones exploratorias.</p>
<p><a href="notebooks/convergencia/texto_y_etiquetas_pos.ipynb">Notebook autosuficiente</a> · <a href="reports/pos_labels_execution_20261113.json">Estado y resultados</a>. Accuracy, BA, diferencias e IC95 por prompts; resultados negativos preservados en la auditoría.</p>
<p>Referencias: <a href="https://huggingface.co/answerdotai/ModernBERT-base">ModernBERT</a> y <a href="https://www.nltk.org/api/nltk.tag.perceptron.html">etiquetador NLTK</a>.</p>
'''
    html=html.replace('<footer>',section+'\n<footer>',1)
    html_path.write_text(html)
print(json.dumps(report,indent=2))
