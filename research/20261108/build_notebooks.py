from pathlib import Path
import hashlib,json
import nbformat as nbf

ROOT=Path(__file__).resolve().parents[2]
source=(ROOT/'research/20261108/methods.py').read_text()
source_hash=hashlib.sha256(source.encode()).hexdigest()
def md(t):return nbf.v4.new_markdown_cell(t)
def code(t):return nbf.v4.new_code_cell(t)
shared=r'''## Datos y protocolo común

Usamos únicamente los **2.699 textos oficiales, 150 prompts y 18 clases**. Las seis áreas del concurso son filosofía, física, matemáticas, biología, informática y prosa creativa. Área, subtema e instrucción no son equivalentes. El test oculto utiliza prompts nuevos y la evaluación es balanced accuracy. [Overview oficial](https://www.kaggle.com/competitions/name-that-llm/overview/abstract), [datos oficiales](https://www.kaggle.com/competitions/name-that-llm/data).

Dos semillas de **partición**, 20261108 y 20261109, con cinco folds exteriores cada una. Cada entrenamiento exterior reserva un 20 % de sus prompts para seleccionar C y la intensidad. Vocabularios, IDF, fiabilidad y SVM se reajustan dentro de cada entrenamiento. El fold exterior no selecciona parámetros. C pertenece a {0.5, 2}; los empates favorecen no intervenir y regularizar más. Se incluyen todos los originales en el clasificador, incluso la respuesta ausente en p002; el cálculo de estabilidad usa solo prompts con las 18 clases completas.

El resultado principal es la **media de dos BA OOF**, cada BA calculada sobre 2.699 predicciones. No es la media no ponderada de los folds ni un ensemble de probabilidades. El bootstrap pareado remuestrea los 150 prompts completos y promedia la corrección de las dos particiones. Su intervalo es condicional a los modelos; no mide por sí solo toda la variación de entrenamiento o la selección histórica. Este train ya ha intervenido en investigación del proyecto.

La prueba externa separada usa una copia congelada de **2.160 respuestas v006**, nueve modelos CLI con 240 instrucciones cada uno, 60 subtemas y seis áreas. Sus etiquetas y límites de identidad se conservan. Se predice entre las 18 clases, pero la BA externa promedia solo las nueve presentes: **no es la métrica de 18 clases del concurso**. No se ajustan parámetros con esta copia. El ensemble externo promedia rangos de diez modelos y su bootstrap agrupa las cuatro longitudes de cada subtema.
'''
method_stability=r'''## Pregunta e hipótesis

¿Ponderar un rasgo por la estabilidad de su contraste entre autores a través de distintos prompts mejora frente al mismo TF-IDF y SVM? Es una propuesta del proyecto; esta revisión no demuestra originalidad científica global.

### Notación y método

Sea $x_{g,a,j}$ el TF-IDF normalizado del rasgo $j$ de la respuesta del autor $a$ al prompt $g$. Los bloques son caracteres 3–5 y palabras 1–2. En prompts completos definimos $r_{g,a,j}=x_{g,a,j}-\frac{1}{18}\sum_bx_{g,b,j}$. Se dividen exclusivamente los prompts de entrenamiento en mitades $H_1,H_2$ y se estima $d^{(h)}_{a,j}=|H_h|^{-1}\sum_{g\in H_h}r_{g,a,j}$.

La similitud de los vectores de autor de cada rasgo es

$$c_j=\frac{\sum_a d^{(1)}_{a,j}d^{(2)}_{a,j}}{\sqrt{\sum_a(d^{(1)}_{a,j})^2\sum_a(d^{(2)}_{a,j})^2}}.$$

Cuando el denominador es cero se usa cero. Se promedian cuatro particiones de entrenamiento y se trunca a $q_j=\max(0,\bar c_j)$. Con intensidad $\lambda\in\{0,.5,1\}$:

$$z_j(x)=\frac{x_j[(1-\lambda)+\lambda q_j]}{\|x\odot[(1-\lambda)+\lambda q]\|_2}.$$

Un vector nulo permanece nulo. Con $\lambda=0$ se recupera exactamente el control. Para prompts completos, el contraste equivale a centrar las medias por autor: no se afirma eliminar causalmente el tema. Las cuatro particiones de estabilidad no son muestras independientes. La transformación modifica la regularización efectiva por rasgo y puede eliminar preferencias reales asociadas a un área.

Ambos brazos usan LinearSVC con pesos de clase equilibrados; el vocabulario, C y la normalización son comunes. La variante puede elegir el control si la intervención no ayuda en desarrollo.
'''
method_distortion=r'''## Pregunta e hipótesis

¿Una vista que reduce la identidad léxica de palabras de contenido añade señal complementaria al texto original? El antecedente es la distorsión de texto de Stamatatos; aquí se adapta con un léxico fijo de palabras funcionales y marcadores discursivos, dos resoluciones y selección de su peso. No se presenta la distorsión como invento del proyecto.

### Método y notación

Las palabras del léxico fijo conservan su forma y mayúsculas. En la vista corta, cada palabra restante se sustituye por `x` o `X` según su inicial; los números por `#`. En la vista larga cada letra restante se sustituye por `x` o `X` conservando longitud y caja; cada dígito por `#`. Se preservan espacios y puntuación. No se utiliza un etiquetador POS ni se afirma haber recuperado un árbol sintáctico.

Sea $u(x)$ el bloque TF-IDF original normalizado y $v(x)$ la concatenación normalizada de n-gramas de palabras de la vista corta y caracteres de la larga. La entrada es

$$z_\eta(x)=\operatorname{normalize}([\sqrt{1-\eta}\,u(x);\sqrt\eta\,v(x)]),\qquad\eta\in\{0,.25,.5\}.$$

Con $\eta=0$ se usa el control exacto. La raíz controla la contribución al producto escalar. La lista de palabras es fija y se imprime en el código; los dos IDF se aprenden solo en entrenamiento. El enmascaramiento pierde información potencialmente útil; longitud y puntuación también pueden depender del tema. Se evalúa la receta completa, no una separación perfecta de estilo y contenido.

Referencias: [Stamatatos, EACL 2017](https://aclanthology.org/E17-1107/), [Sundararajan y Woodard, COLING 2018](https://aclanthology.org/C18-1238/).
'''
fusion=r'''## Pregunta, control y límites

¿Una vista lingüística elegida dentro del entrenamiento corrige errores del componente Qwen3-14B con LoRA? Se reutilizan **solo** sus logits previamente guardados sobre 540 originales excluidos de su ajuste. Se verifica el hash de train, el orden de clases e IDs y que los 2.159 originales de ajuste tengan prompts distintos. Estos 540 textos ya han sido observados en investigación; la comparación es secundaria y no equivale al ensemble de Kaggle.

Dentro de esos 2.159 textos se elige entre raw, estabilidad y distorsión. Una temperatura positiva de la cabeza auxiliar se ajusta únicamente en su desarrollo interior. Se conserva un control de fusión con TF-IDF raw para distinguir el efecto de añadir cualquier clasificador del de la nueva representación.

Sea $p_Q(c|x)$ la probabilidad del Qwen congelado, $p_A(c|x)=\operatorname{softmax}(s_A(x)/T)$ la del clasificador auxiliar y $m=p_{Q,(1)}-p_{Q,(2)}$ el margen entre sus dos clases superiores. La regla fija, declarada antes de consultar esta comparación, es

$$g(x)=0.20\max(0,1-m/0.40),\qquad p(c|x)=(1-g(x))p_Q(c|x)+g(x)p_A(c|x).$$

Los valores 0.20 y 0.40 no se buscan sobre la reserva exterior. Se comparan Qwen, Qwen + raw y Qwen + auxiliar seleccionado. El bootstrap agrupa los 30 prompts reservados. El clasificador auxiliar y su vocabulario se guardan; usar los logits cacheados sirve para evaluar estas mismas filas, **no permite predecir un texto nuevo sin ejecutar Qwen**.

La combinación de fuentes de evidencia tiene precedentes, incluidos [ATLAS](https://arxiv.org/abs/2610.19583) y el ensemble histórico del proyecto. La contribución que se explora aquí es la vista lingüística seleccionada, no inventar la mezcla de probabilidades.
'''
for mode,title,method in [('stability','Estabilidad entre prompts para ponderar rasgos de autoría',method_stability),('distortion','Dos vistas de distorsión para atribuir modelos',method_distortion),('fusion','Fusión controlada de Qwen con vistas lingüísticas',fusion)]:
 n=nbf.v4.new_notebook()
 n['metadata']={'kernelspec':{'display_name':'Name That LLM research','language':'python','name':'ntl-research'},'language_info':{'name':'python'},'research_implementation_sha256':source_hash}
 n.cells=[md('# '+title+'\n\n**Informe experimental reproducible · 8 de noviembre de 2026.** Las métricas se calculan al ejecutar las celdas; una hipótesis o cita no constituye un resultado del concurso.'),md(method),md(shared if mode!='fusion' else '## Datos y alcance\n\nSolo originales de entrenamiento en el ajuste. La reserva histórica contiene 540 textos de 30 prompts y 18 clases; el control local fue entrenado con los otros 2.159 textos. La selección de características usa únicamente esos 2.159. No se utiliza v006 para seleccionar parámetros ni se modifica el conjunto evaluado de v005.'),md('## 1. Configuración y procedencia\n\nFijar estos parámetros antes de ver resultados. Los archivos del experimento tienen guardas de versión y hashes; las copias históricas permanecen separadas.'),code("from pathlib import Path\nPROJECT = next(p for p in [Path.cwd(), *Path.cwd().parents] if (p/'data/train.csv').exists())\nMODE = "+repr(mode)+"\nRUN_EXPERIMENT = True\nNOTEBOOK_IMPLEMENTATION_SHA256 = "+repr(source_hash)+"\nprint('Proyecto:', PROJECT, 'método:', MODE)"),md('## 2. Implementación completa\n\nLas funciones siguientes están contenidas en este notebook: no importan módulos de `tools/` ni otro notebook. `Views` ajusta vocabulario e IDF; `cross_prompt_reliability` usa solo prompts completos de ajuste; `select_recipe` reserva desarrollo por grupos; `run_nested` predice cada fold exterior una vez. `run_anchor` implementa la comparación secundaria contra Qwen. Las guardas de partición, identidad de entradas y valores finitos forman parte de la implementación.'),code(source),md('## 3. Ejecutar el contraste\n\nSe guardan las particiones por ID, candidatos interiores, predicciones exteriores y modelos. El archivo `protocol.json` queda escrito antes de predecir el primer fold exterior. Los contadores y salidas siguientes corresponden a una ejecución real, no a valores ilustrativos.'),code("if RUN_EXPERIMENT:\n    result = run_anchor(PROJECT)" if mode=='fusion' else "if RUN_EXPERIMENT:\n    result = run_nested(PROJECT, MODE)"),md('## 4. Resultados e incertidumbre\n\nInterpretar el signo de la diferencia junto con su intervalo, las elecciones interiores y los resultados por clase. Una variante que seleccione intensidad cero coincide con el control; no se fuerza una intervención para obtener un resultado distinto.'),code("if RUN_EXPERIMENT:\n    display(pd.DataFrame([result]))\n    plot_comparison(result, PROJECT/'outputs/research_20261108'/MODE)\n    "+("display(pd.read_csv(PROJECT/'outputs/research_20261108'/MODE/'predictions.csv').head())" if mode=='fusion' else "display(pd.read_csv(PROJECT/'outputs/research_20261108'/MODE/'per_class.csv'))"))]
 if mode!='fusion':n.cells += [md('## 5. Diagnóstico externo separado\n\nEsta celda se ejecuta después de terminar y fijar la receta anidada. El resultado externo no cambia la rejilla, la intensidad ni la combinación. Se distingue BA de nueve clases representadas de BA oficial de dieciocho; se conserva toda la información de procedencia y esfuerzo.'),code("if RUN_EXPERIMENT:\n    external_result = evaluate_external(PROJECT, MODE)\n    display(pd.DataFrame([external_result]))\n    display(pd.read_csv(PROJECT/'outputs/research_20261108'/MODE/'external_by_area.csv'))")]
 n.cells += [md('## Discusión y referencias\n\nUna señal consistente puede proceder tanto de estilo como de preferencias léxicas o conocimientos. La estabilidad entre prompts no demuestra invariancia entre áreas; la distorsión puede descartar información útil. Las dos semillas cambian particiones, no crean más documentos independientes. Los intervalos son condicionales; el train tiene exposición histórica y cualquier selección posterior de la mejor idea debe confirmarse en una evaluación adicional. Ningún valor de estos notebooks es una puntuación del leaderboard.\n\n1. [Kaggle, overview oficial](https://www.kaggle.com/competitions/name-that-llm/overview/abstract).\n2. [Kaggle, descripción de datos](https://www.kaggle.com/competitions/name-that-llm/data).\n3. [Stamatatos, 2017, Authorship Attribution Using Text Distortion](https://aclanthology.org/E17-1107/).\n4. [Sundararajan y Woodard, 2018, What represents style in authorship attribution](https://aclanthology.org/C18-1238/).\n5. [Segarra, Eisen y Ribeiro, Function Word Adjacency Networks](https://arxiv.org/abs/1406.4469). Antecedente de relaciones locales, no implementación literal aquí.\n6. [Ko et al., 2026, ATLAS](https://arxiv.org/abs/2610.19583). Su puntuación por familias no se transfiere a este concurso de 18 modelos.\n\n**Reproducibilidad:** versiones, fecha, hash de datos, código embebido y protocolos quedan en `outputs/research_20261108/`. Los objetos serializados solo se deben cargar desde esta ejecución propia; ejecutar antes las definiciones de clases del notebook.')]
 target=ROOT/'notebooks/research_20261108'/f'{mode}.ipynb';nbf.write(n,target);print(target)
