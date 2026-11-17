"""Build an independent notebook, private Kaggle scripts and scientific memo."""
import ast
import hashlib
import html
import json
from pathlib import Path
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'outputs/style_adapter_memory_20261108'
DOC=ROOT/'docs/research_20261108/style_adapter_memory'
OUT.mkdir(parents=True,exist_ok=True);DOC.mkdir(parents=True,exist_ok=True)
source=ROOT/'notebooks/stylometry_tfidf.ipynb'
book=json.loads(source.read_text())
cell=next(''.join(c['source']) for c in book['cells'] if c['cell_type']=='code' and 'def extract_style' in ''.join(c['source']))
tree=ast.parse(cell);keep={'TOKEN_RE','FUNCTION_WORDS','CONNECTORS','PUNCTUATION'}
nodes=[n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in {'mattr','extract_style'} or
 isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id in keep for t in n.targets)]
style=ast.unparse(ast.Module(body=nodes,type_ignores=[]))
implementation=(HERE/'core.py').read_text()+'\nSTYLE_CODE = '+repr(style)+'\n'
compile(implementation,'implementation.py','exec')
(HERE/'implementation.py').write_text(implementation)

train=ROOT/'notebooks/kaggle/style_adapter_memory_train'
infer=ROOT/'notebooks/kaggle/style_adapter_memory_inference'
for p in [train,infer]:p.mkdir(parents=True,exist_ok=True)
runner=(HERE/'train_runner.py').read_text()
(train/'train.py').write_text('IMPLEMENTATION_SOURCE = '+repr(implementation)+'\n'+runner)
(infer/'inference.py').write_text((HERE/'inference_runner.py').read_text())
common=dict(language='python',kernel_type='script',is_private=True,enable_gpu=True,enable_tpu=False,
 competition_sources=['name-that-llm'],dataset_sources=[],
 model_sources=['qwen-lm/qwen-3/Transformers/14b-base/1'],machine_shape='NvidiaTeslaT4')
train_meta=dict(common,id='shengkaizhu/ntl-qwen-linguistic-branch-and-memory-training-v1',title='NTL Qwen Linguistic Branch and Memory Training v1',
 code_file='train.py',enable_internet=True,kernel_sources=['shengkaizhu/ntl-qwen14b-augmentation-v005-low-reasoning'])
infer_meta=dict(common,id='shengkaizhu/ntl-qwen-linguistic-memory-offline-inference-v1',title='NTL Qwen Linguistic Memory Offline Inference v1',
 code_file='inference.py',enable_internet=False,kernel_sources=['shengkaizhu/ntl-qwen-linguistic-branch-and-memory-training-v1'])
for p,m in [(train,train_meta),(infer,infer_meta)]:
 (p/'kernel-metadata.json').write_text(json.dumps(m,indent=2)+'\n')

intro='''# Transformer con rama lingüística y memoria de estilo

**Informe experimental y notebook autónomo · 8 de noviembre de 2026.**

**Pregunta.** ¿Un encoder lingüístico entrenable y una memoria de prototipos añaden señal al componente Qwen3-14B con LoRA para atribuir respuestas de prompts nuevos?

La primera implementación mantiene **Qwen y su LoRA congelados**. Se ajustan conjuntamente la rama lingüística, la memoria y la cabeza; no se entrena de nuevo el transformer completo. Las cifras se incorporarán desde ejecuciones reales. No se afirma novedad global ni mejora del ensemble histórico.
'''
method=r'''## Arquitectura y notación

La entrada es un texto; la salida tiene 18 clases. El Qwen3-14B truncado a 27 bloques usa estados de las capas 2,4,6,9,13,17,22,27, pooling con máscara y LayerNorm conservados del checkpoint. Produce $h\in\mathbb R^{40960}$ y logits congelados $b\in\mathbb R^{18}$. Se excluye la primera posición del pooling, como en la ejecución de origen.

La rama recibe $s\in\mathbb R^{129}$, estandarizado con medias y escalas de ajuste. También una secuencia de hasta 384 palabras de TreebankWordTokenizer, con tres índices alineados: POS de NLTK, forma del token y palabra funcional. **No usa árboles de dependencias.** Sus embeddings tienen 16,8,8 dimensiones. Conv1d de anchos 1,2,3,5 y 32 filtros por ancho se resume con media y máximo sobre ventanas totalmente válidas. Esos 256 valores y una proyección numérica de 64 forman 320 entradas; una MLP genera $z\in\mathbb R^{128}$.

La memoria es $M\in\mathbb R^{18\times2\times128}$, inicializada aleatoriamente y aprendida por gradiente. Tiene igual número de slots por clase; las dimensiones no tienen significados lingüísticos individuales asignados. Con temperatura $\tau=0.2$:

$$m_c(z)=\log\sum_{k=1}^{2}\exp(\cos(z,M_{c,k})/\tau)-\log2.$$

La cabeza contextual proyecta $h$ a 64 dimensiones. Sus logits residuales $r(h)$ se suman a $b/T$, con $T$ aprendido y limitado a $[0.5,5]$. El control es $b/T+0.25r(h)$. En las variantes se añade $g(h,z,b)a(z)$, donde $g\in(0,0.5)$ es una puerta entrenable que recibe contexto, estilo, entropía y margen del Qwen. Sin memoria, $a$ es lineal; con memoria añade los scores centrados de slots, ponderados por una sigmoide entrenable. Las tres semillas promedian probabilidades en la entrega final.

La pérdida incluye entropía cruzada balanceada; las dos variantes añaden contraste de estilo con peso 0.1. Los positivos son mismo modelo y distinto prompt; los negativos, modelos distintos del mismo prompt. La variante de memoria añade CE de sus 18 scores con peso 0.1. Los lotes contienen normalmente tres prompts completos. No se usa etiqueta ni ID de prompt en predicción. La memoria no se actualiza con el test.
'''
protocol='''## Datos, controles y selección

Solo se usan los 2.699 originales. El Qwen reutilizado se entrenó anteriormente con 2.159 respuestas; sus 540 originales de 30 prompts reservados constituyen la comparación exterior. Se verifica hash del CSV, IDs, separación por prompt, pesos y reproducción de logits. Los pesos finales publicados que ya vieron todos los originales no se usan para validar.

Dentro de los 2.159 se reserva el 20% de prompts para desarrollo de la cabeza. **Ese desarrollo interior sí fue visto por el Qwen congelado en su ajuste anterior.** Es selección de una cabeza sobre un backbone fijo, no validación completamente anidada del entrenamiento del transformer. La reserva exterior no fue vista por Qwen ni por las cabezas.

Se comparan control, rama lingüística y rama con memoria, con semillas 42,43,44, inicializaciones compartidas, AdamW, máximo 18 épocas y misma regla de selección. Desarrollo escoge época. Se reajusta cada receta sobre los 2.159 y se evalúan una vez las 540 filas. Entre las dos arquitecturas nuevas se elige por media de BA interior, con empate a favor de no añadir memoria. El control se conserva para medir el efecto. Después se reajustan las cabezas elegidas con los 2.699 originales; Qwen sigue fijo sobre sus 2.159 de origen.

Se informa media de BA entre semillas, BA del promedio de probabilidades, diferencia e intervalo de bootstrap pareado por prompt con 5.000 remuestras. El intervalo es condicional y no incluye toda la variación de entrenamiento ni la selección histórica. La reserva ya fue observada en investigación; no es un test intocable. El nuevo envío es un componente experimental, distinto del ensemble histórico con score público 0.632.

## Coste y alcance

Kaggle extrae una vez el contexto congelado y permite entrenar cabezas sin repetir Qwen por época. Se usan GPUs gratuitas disponibles, sin compras. El notebook de entrega tiene Internet desactivado, usa el etiquetador y dependencias adjuntas, procesa cada texto sin etiquetas y produce submission.parquet con columnas id, model. El test oculto se procesa en la ejecución de Kaggle; el CSV local de ejemplo no mide su rendimiento.

## Resultados

Pendientes hasta ejecutar. La tabla se debe leer desde comparison.json y los registros del concurso. No se sustituye una métrica por una expectativa.
'''
sources='''## Antecedentes y límites

- [Syntax Encoding, 2018](https://aclanthology.org/D18-1294/): antecedente de señal sintáctica; nuestro POS+Conv1d no reproduce sus árboles.
- [Prototypical Networks, 2017](https://arxiv.org/abs/1703.05175): antecedente de clasificación con prototipos; aquí los slots son parámetros aprendidos, no medias episódicas.
- [Supervised Contrastive Learning](https://arxiv.org/abs/2004.11362): antecedente de pérdida contrastiva; nuestras restricciones por prompt son una adaptación.
- [Same Author or Just Same Topic?, 2022](https://aclanthology.org/2022.repl4nlp-1.26/): motiva controlar contenido, no garantiza independencia temática.
- [Interpretable Predictability-Based AI Text Detection, 2026](https://aclanthology.org/2026.findings-emnlp.2049/): antecedente híbrido cercano; impide presentar la combinación genérica de rasgos y modelos como invención nueva.

La memoria puede colapsar o capturar tema; POS tiene errores en fórmulas y código. Añadir parámetros y pérdidas es parte de la receta: una mejora no aislaría por sí sola un mecanismo causal ni el efecto sobre todo el ensemble. El notebook anterior style_memory congelaba otro encoder y no mejoró su control; ese resultado se conserva.
'''
nb=nbf.v4.new_notebook()
nb.cells=[nbf.v4.new_markdown_cell(intro),nbf.v4.new_markdown_cell(method),nbf.v4.new_markdown_cell(protocol),
 nbf.v4.new_markdown_cell('## Implementación editable\n\nEjecutar en Kaggle con GPU, competencia y Qwen14B adjuntos, más la salida privada del experimento v005 como indica kernel-metadata.json. La celda escribe el código completo visible, sin importar otro notebook.'),
 nbf.v4.new_code_cell('from pathlib import Path\nPath("/kaggle/working/style_memory_bundle").mkdir(parents=True,exist_ok=True)'),
 nbf.v4.new_code_cell('%%writefile /kaggle/working/style_memory_bundle/implementation.py\n'+implementation),
 nbf.v4.new_markdown_cell('## Ejecución\n\nInstala dependencias en entrenamiento, verifica procedencia, extrae Qwen, compara y reajusta. Esta celda inicia el trabajo completo; sus resultados no se simulan.'),
 nbf.v4.new_code_cell('IMPLEMENTATION_SOURCE = Path("/kaggle/working/style_memory_bundle/implementation.py").read_text()\n'+runner),
 nbf.v4.new_markdown_cell(sources)]
nb.metadata=dict(kernelspec=dict(name='python3',display_name='Python 3',language='python'),language_info=dict(name='python',version='3.11'))
nbf.write(nb,ROOT/'notebooks/research_20261108/transformer_style_memory.ipynb')

# HTML is a local scientific document, with code kept in the notebook.
import mistune
body=mistune.create_markdown(plugins=['table','math'])('\n\n'.join([intro,method,protocol,sources]))
css='body{font:15px/1.6 system-ui;color:#172b40;max-width:1000px;margin:30px auto;padding:20px}h1,h2{color:#174a78}code{font-size:12px}a{color:#1556a4}p,li{overflow-wrap:anywhere}@media print{body{font-size:11px;margin:0}h2{break-after:avoid}}'
(DOC/'arquitectura.html').write_text('<!doctype html><html lang="es"><meta charset="utf-8"><title>Transformer con rama lingüística y memoria de estilo</title><style>'+css+'</style>'+body+'<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-mml-chtml.js"></script></html>')
report=dict(created_utc='2026-11-08',status='prepared_not_executed',authorization='User requested document, implementation, Kaggle execution and competition submission.',
 train_kernel=train_meta['id'],inference_kernel=infer_meta['id'],
 scope='Frozen own Qwen-LoRA with trainable linguistic encoder, class-slot memory and classifier. Originals only; private kernels.',
 payload_sha256={str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in [train/'train.py',infer/'inference.py',HERE/'implementation.py',source]})
(OUT/'protocol.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(report,indent=2))
