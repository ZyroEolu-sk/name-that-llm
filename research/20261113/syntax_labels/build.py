"""Prepare the self-contained GPU syntax experiment and its comparison reader."""
import ast
import hashlib
import json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).parent
core=(ROOT/'research/20261110/convergence/embedded_core.py').read_text()
engine=(ROOT/'research/20261113/pos_labels/embedded_engine.py').read_text()
pos_extension=(ROOT/'research/20261113/pos_labels/extension.py').read_text()
node=next(n for n in ast.parse(pos_extension).body if isinstance(n,ast.ClassDef) and n.name=='PosModel')
pos_model=ast.get_source_segment(pos_extension,node)+'\n'
features=(HERE/'features.py').read_text();extension=(HERE/'extension.py').read_text()
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
hashes=dict(core_sha256=sha(core),engine_sha256=sha(engine),features_sha256=sha(features),
    pos_model_sha256=sha(pos_model),pos_extension_sha256=sha(pos_extension),extension_sha256=sha(extension))
for source in [core,engine,features,pos_model,extension]:ast.parse(source)
intro='''# Sintaxis jerárquica sumada a texto + POS

## Pregunta y contrastes
¿Mejora la atribución de generadores al suministrar la jerarquía sintáctica además del texto y POS? Contraste principal: texto + POS + sintaxis frente a texto + POS. Control de igual capacidad: misma arquitectura y sintaxis desordenada dentro de cada frase. También se compara con el control de texto solo, 25,93% de accuracy. No se añade un modelo nuevo de texto o POS: reutilizamos resultados verificados de seed44. Las variantes nuevas parten del mismo modelo preentrenado, no del checkpoint ya ajustado de POS.

## Árboles y alineación
Parser benepar_en3 preentrenado y congelado, ejecutado en **GPU** a petición del usuario. spaCy blank English tokeniza y segmenta con reglas. El parser recibe solo el prefijo visible de cada original a 384 subtokenes. Se conservan los árboles, sus spans y hashes del modelo. Las etiquetas del parser son un inventario externo fijo; no se aprende vocabulario con la reserva. Se excluyen nodos artificiales TOP y preterminales POS; se conservan cadenas unarias reales.

Cada palabra recibe sus cuatro ancestros de constituyentes más cercanos. Por cada nivel se codifica conjuntamente el tipo (NP, VP, PP, S...) y el límite B/I/E/S (inicio, interior, final, único). Todos los subtokenes de una palabra comparten su recorrido; en solapamientos se escoge la palabra de mayor intersección de caracteres, con empate a la primera. Padding y especiales reciben cero. Un límite es relativo al grupo completo, no al subtoken. Las frases truncadas al final se analizan como fragmentos visibles.

## Modelo y notación
Para token i, L_i∈{0,…,4} es el número de ancestros presentes y c_ik el código conjunto de tipo y límite del ancestro k. Hay cuatro tablas E_k∈R^(V×768), una por nivel, con fila cero nula. **s_i = Σ_k E_k[c_ik] / max(L_i,1)**. La entrada es **u_i = e_i + E_POS[p_i] + α s_i**, donde e_i es el embedding léxico, p_i la etiqueta POS anterior y α un escalar aprendido inicializado a 0,1. E_k se inicializa con N(0,0,02²). ModernBERT conserva RoPE, atención y cabeza; se ajustan todos los parámetros. Una tabla por nivel distingue recorridos con diferente orden jerárquico. Es un resumen del árbol: no garantiza reconstrucción ni identifica de manera única todos los grupos.

## Control desordenado
Permutamos recorridos completos entre palabras de la misma frase con semilla estable derivada del ID, igual procedimiento en ajuste, desarrollo y reserva. Texto y POS permanecen idénticos. Se conserva el multiconjunto de recorridos por frase a nivel de palabra, aunque la frecuencia a nivel de subtoken puede cambiar. El control elimina la correspondencia local sin eliminar estadísticas globales de sintaxis; por ello no es un control sin ninguna información sintáctica. Arquitectura, inicialización y número de parámetros son idénticos.

## Protocolo y evaluación
Semilla 44, 1.727 originales de ajuste, 432 de desarrollo y 540 de reserva histórica; particiones por prompt. Misma inicialización compartida, POS, receta, muestreo, tasas, CE suavizada y parada por desarrollo que POS. Cada brazo para por su propia meseta; tope 12.000 pasos se etiqueta max_budget_not_converged. Checkpoints con optimizador y RNG. Accuracy y BA, diferencia en puntos porcentuales e IC95 pareado por prompts (5.000 réplicas). La reserva tiene los 18 autores en cada prompt, de modo que accuracy y BA coinciden en estos contrastes. Se informa el efecto adicional frente a POS y el total frente a texto; no se confunden.

Una sola semilla, reserva ya utilizada y varias comparaciones: evidencia exploratoria sin confirmación ni corrección múltiple. Los errores de parsing, la segmentación por reglas, el máximo de cuatro niveles y los dominios de código/fórmulas limitan la interpretación. No lanzar semillas adicionales automáticamente; mantener el umbral vigente +1 pp. Preservar negativos en el archivo completo y filtrar la presentación según la preferencia del usuario.

## Ejecución y fuentes
El lanzador espera la cola POS activa y ejecuta primero extracción y luego entrenamiento, ambos en GPU. Todos los algoritmos están embebidos aquí; el lanzador solo orquesta kernels. Abrir el notebook no entrena: NTL_SYNTAX_PHASE=features o train selecciona la fase. Parser en entorno separado para no modificar el entrenamiento activo.

- [Berkeley Neural Parser](https://github.com/nikitakit/self-attentive-parser)
- [Hou et al., sintaxis de constituyentes en atención](https://aclanthology.org/2022.findings-emnlp.173/)
- [Sachan et al., límites de sintaxis predicha](https://aclanthology.org/2021.eacl-main.228/)

La suma concreta de cuatro niveles es nuestra propuesta experimental; esas referencias no demuestran eficacia para Name That LLM.
'''
def cell(kind,source,id):
    value=dict(cell_type=kind,id=id,metadata={},source=source.splitlines(True))
    if kind=='code':value.update(execution_count=None,outputs=[])
    return value
definitions=f"CORE_SHA256={hashes['core_sha256']!r}\nENGINE_SHA256={hashes['engine_sha256']!r}\nSYNTAX_EXTENSION_SHA256={hashes['extension_sha256']!r}\nPOS_MODEL_SHA256={hashes['pos_model_sha256']!r}\n"
book=dict(nbformat=4,nbformat_minor=5,metadata=dict(kernelspec=dict(name='ntl-syntax',display_name='NTL Syntax',language='python'),name_that_llm=hashes),cells=[
    cell('markdown',intro,'design'),
    cell('code',f"FEATURES_SHA256={hashes['features_sha256']!r}\n"+features,'syntax-features'),
    cell('code',"test_syntax_encoding()\nif os.environ.get('NTL_SYNTAX_PHASE')=='features':\n    prepare_syntax()\n",'extract'),
    cell('code',core,'common-core'),cell('code',definitions+engine,'engine'),
    cell('code','BASE_MODEL=CommonModel\n'+pos_model+extension,'syntax-extension'),
    cell('code',"if os.environ.get('NTL_SYNTAX_PHASE') in ['preflight','train']:\n    LOCKS=[]\n    for p in [CAMPAIGN/'training.lock',ROOT/'outputs/ideas_convergence_v1/training.lock']:\n        lock=p.open('a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB);LOCKS.append(lock)\n    ctx=setup_syntax_context()\n    preflight_syntax(ctx)\n",'preflight'),
    cell('code',"if os.environ.get('NTL_SYNTAX_PHASE')=='train':\n    run_syntax(ctx)\n",'train'),
    cell('code',"path=CAMPAIGN/'sin_empeoramientos.csv'\nif path.exists():\n    display(pd.read_csv(path))\n    print('Contrastes completos e intervalos: outputs/syntax_labels_v1/all_comparisons.csv')\nelse:\n    print('Sin resultados finales todavía.')\n",'results')])
out=ROOT/'outputs/syntax_labels_v1';out.mkdir(parents=True,exist_ok=True)
path=ROOT/'notebooks/convergencia/sintaxis_jerarquica.ipynb'
if path.exists():assert not (out/'execution_state.json').exists(),'Do not rebuild a running notebook'
path.write_text(json.dumps(book,ensure_ascii=False,indent=1)+'\n')
report=dict(status='prepared',new_fits=['syntax','syntax_shuffled'],seed=44,device='GPU',
    baseline='outputs/pos_labels_v1/pos_labels/text_pos_seed44',notebook=str(path.relative_to(ROOT)),hashes=hashes)
(ROOT/'reports/idea_syntax_labels_20261113.json').write_text(json.dumps(report,indent=2)+'\n')
htmlpath=ROOT/'ideas-name-that-llm.html';html=htmlpath.read_text()
if 'id="seccion-30"' not in html:
    html=html.replace('</nav>','<a class="level-1" href="#seccion-30">Sintaxis jerárquica sumada</a></nav>',1)
    anchor='<tr><td>Rasgos lingüísticos y memoria</td>'
    row='<tr><td><a href="#seccion-30">Embeddings sintácticos jerárquicos</a></td><td>Texto + POS + cuatro ancestros, con tipos y límites BIES; suma normalizada y escala aprendida. Seed44.</td><td>Texto + POS y misma arquitectura con recorridos desordenados. Resultado pendiente.</td></tr>\n'
    assert anchor in html;html=html.replace(anchor,row+anchor,1)
    section='''<h1 id="seccion-30">Sintaxis jerárquica sumada a texto + POS</h1>
<p><strong>Autorizado el 13 de noviembre de 2026; pendiente de resultado.</strong> Extraer árboles de constituyentes con benepar_en3 en GPU. Para cada palabra, sumar embeddings distintos por cada uno de sus cuatro ancestros más cercanos, codificando tipo y límite B/I/E/S. Promediar sobre niveles válidos y multiplicar por una escala aprendida inicial 0,1; sumar a texto + POS antes de ModernBERT. Los subtokenes reciben el recorrido alineado y RoPE permanece activo.</p>
<p>Contraste principal frente a texto + POS, y control de igual capacidad con recorridos permutados entre palabras dentro de cada frase. Se preservan las estadísticas por frase a nivel de palabra, pero se rompe su correspondencia local. Comparación adicional con texto solo. Mismos datos, semilla 44, inicialización compartida y parada por desarrollo. No repetir semillas automáticamente. El parser y el resumen de cuatro niveles pueden perder o introducir información; la reserva histórica solo permite conclusiones exploratorias.</p>
<p><a href="notebooks/convergencia/sintaxis_jerarquica.ipynb">Notebook autosuficiente</a> · <a href="reports/syntax_labels_execution_20261113.json">Estado y resultados</a>. Se extrae y entrena en GPU después de la cola POS activa, sin interrumpirla.</p>
'''
    html=html.replace('<footer>',section+'\n<footer>',1);htmlpath.write_text(html)
comparison='''# Hierarchical syntax: pending runs are not results.
syntax_status=[]
for arm,label in [('syntax','Texto + POS + sintaxis jerárquica'),('syntax_shuffled','Texto + POS + sintaxis desordenada')]:
 p=f'outputs/syntax_labels_v1/syntax_labels/{arm}_seed44/comparison_vs_pos.json'
 if not (ROOT/p).exists():
  syntax_status.append(dict(variante=label,estado='Pendiente de resultado final'));continue
 x=read(p);protocol='540 originales; seed44; parada por desarrollo; control texto + POS'
 add('Sintaxis jerárquica',label+' — control POS',x['control_balanced_accuracy'],p,protocol,x['control_accuracy'],'una semilla')
 add('Sintaxis jerárquica',label,x['variant_balanced_accuracy'],p,protocol,x['variant_accuracy'],'una semilla')
 contrast('Sintaxis jerárquica',label,x['control_balanced_accuracy'],x['variant_balanced_accuracy'],p,protocol,np.asarray(x['paired_prompt_95_interval_pp'])/100,x['control_accuracy'],x['variant_accuracy'],note='Cuatro niveles; etiquetas y límites; reserva histórica exploratoria')
 syntax_status.append(dict(variante=label,estado='Completo: '+x['variant_stop_reason']))
display(pd.DataFrame(syntax_status))
'''
(HERE/'comparison_cell.py').write_text(comparison)
nbpath=ROOT/'notebooks/comparacion_todos_los_experimentos.ipynb';nb=json.loads(nbpath.read_text())
if not any(c.get('id')=='syntax-labels-results-20261113' for c in nb['cells']):
    index=next(i for i,c in enumerate(nb['cells']) if c['cell_type']=='markdown' and '## Historial completo:' in ''.join(c['source']))
    nb['cells'][index:index]=[cell('markdown','## Sintaxis jerárquica: comparación adicional frente a POS','syntax-labels-title-20261113'),cell('code',comparison,'syntax-labels-results-20261113')]
    nbpath.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
sourcepath=ROOT/'research/20261110/comparison_all/report_cells.py';source=sourcepath.read_text()
marker='# %% Sintaxis jerárquica: comparación adicional frente a POS'
if marker not in source:
    anchor='# %% Historial completo: baselines, generaciones y primeras arquitecturas'
    assert anchor in source;sourcepath.write_text(source.replace(anchor,marker+'\n'+comparison+'\n'+anchor,1))
print(json.dumps(report,indent=2))
