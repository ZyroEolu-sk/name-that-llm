"""Build the requested read-only EDA, preserving the previous notebook verbatim."""
from pathlib import Path
import json, shutil
import nbformat as nb

ROOT=Path(__file__).resolve().parents[2]
BOOK=ROOT/'notebooks/datos/01_auditoria_datos.ipynb'
REPORT=ROOT/'reports/datos/eda/por_fuente_20261118'
REPORT.mkdir(parents=True,exist_ok=True)
backup=REPORT/'notebook_anterior.ipynb'
if not backup.exists():shutil.copy2(BOOK,backup)
old=nb.read(backup,as_version=4)
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s.strip()))
def original(i):return ''.join(old.cells[i].source)
md('''# EDA de los datos, fuente por fuente

Queremos entender **qué contiene cada fuente, en qué se parece al concurso y qué dudas plantea**.
Este notebook solo lee datos y calcula estadísticas. No elimina rechazos, vacíos, duplicados,
frases ni valores extremos; tampoco exporta datasets, entrena o publica nada.

Las 116 tablas se leen desde las copias estables de `auditoria_completa_v003`, **anteriores a la
limpieza**. Los datos actuales de los colectores pueden haber crecido después de esa captura.
Las versiones y copias se conservan separadas. Una fila contada varias veces no es una generación nueva.

La única separación es metodológica: no examinamos los textos oficiales de desarrollo/reserva
ni sus derivados conocidos. Las 20.000 frases se mantienen en el EDA; sigue vigente la decisión
previa de no usarlas para entrenar.

**Recorrido:** inventario → carga y particiones → cobertura y formato → duplicados y señales de ruido
→ ficha individual de cada fuente → dudas pendientes. Las fichas de la sección 9 incluyen todos
los archivos de cada fuente, ejemplos y observaciones. El EDA no demuestra una mejora del modelo.''')
md('## 1. Preparación\nUsamos pandas y matplotlib. Los nombres de las variables describen su contenido.')
code(original(2).replace("data/catalog.csv", "data/interim/catalog.csv").replace('from IPython.display import display','from IPython.display import display, Markdown') + '\n# Usamos cadenas de Python para que las reglas de texto admitan la misma sintaxis.\npd.set_option("mode.string_storage", "python")')
code('''# Estos informes describen las entradas congeladas; no cargamos los archivos de data/cleaned.
carpeta_informe = raiz / "reports/datos/limpieza/auditoria_completa_v003"
fuentes = pd.read_csv(raiz / "data/interim/sources.csv", keep_default_na=False)
inventario = pd.read_csv(carpeta_informe / "archivos.csv", keep_default_na=False)
recursos = pd.read_csv(carpeta_informe / "recursos.csv", keep_default_na=False)
fichas = pd.read_csv(carpeta_informe / "fichas_externas.csv", keep_default_na=False)
def grupo_inventario(fila):
    if fila.categoria == "Externo":
        return fila.archivo.split("/")[2]
    if fila.categoria in ("Generado", "Derivado"):
        return fila.categoria + " / " + fila.dataset
    return fila.categoria


fuentes["grupo_inventario"] = [grupo_inventario(fila) for fila in fuentes.itertuples()]
fuentes[["archivo", "categoria", "filas_archivo", "licencia_declarada"]].head()''')
md('''## 2. Inventario completo
La tabla siguiente muestra **los 116 archivos sin truncar filas**, agrupados después en fichas
para facilitar la lectura. `filas_archivo` cuenta filas físicas: el formato ancho de Oleg contiene
varias respuestas por fila. La columna de licencia recoge la declaración del inventario;
las aclaraciones de los README aparecen en las fichas.''')
code('''with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(fuentes[["archivo", "categoria", "filas_archivo", "licencia_declarada"]])''')
code('''display(pd.crosstab(inventario["categoria"], inventario["estado"]))
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(recursos[["recurso", "contenido", "archivos_analizados"]])
    display(fichas[["referencia", "disponibilidad"]])''')
md('''**Cómo interpretarlo.** Los 13 recursos y las 38 fichas incluyen notebooks, documentación,
modelos y referencias sin respuestas descargadas. No son 51 datasets adicionales. Los inventarios
JSON y ZIP auxiliares figuran en `archivos.csv`. Las tablas de evaluación y matrices de métricas
no se cargan como nuevos textos. Los enlaces al mismo archivo físico se cuentan una sola vez.''')
md('''## 3. Particiones existentes
Conservamos la división por prompt. Usamos IDs y ancestros para delimitar el EDA; no inspeccionamos
resultados de reserva para decidir qué datos convienen.''')
code(original(10))
md('''## 4. Carga y procedencia
Unificamos los nombres de las columnas para comparar fuentes. No se modifica el texto.
En Oleg, una celda nula significa ausencia de respuesta; `melt` convierte las celdas ocupadas en filas.
Las cadenas vacías sí se conservan. Tells obtiene las etiquetas de su mapping local; la procedencia
de prvsiyan recupera `source_prompt_id` por `call_id` para identificar ancestros reservados.

Una etiqueta válida del concurso no confirma por sí misma qué modelo produjo el texto.''')
code(original(13))
loading=original(14).replace('    tabla["categoria"] = fuente.categoria','''    tabla["categoria"] = fuente.categoria
    # Fuente lógica: agrupamos sus versiones, manteniendo el archivo de cada fila.
    if fuente.categoria == "Externo":
        tabla["fuente"] = fuente.archivo.split("/")[2]
    elif fuente.categoria in ["Generado", "Derivado"]:
        tabla["fuente"] = fuente.categoria + " / " + fuente.dataset
    else:
        tabla["fuente"] = fuente.categoria''')
code(loading)
code(original(15))
md('''**Observación de la captura.** Las 116 tablas suman 1.498.285 apariciones, con 521.384 textos
exactos distintos no vacíos y 2.537 filas vacías. Es un inventario de apariciones, no el tamaño
de un entrenamiento. Los JSONL públicos incluyen intentos y pruebas que también aparecen en CSV.''')
md('''### Ámbito del EDA: FIT y fuentes externas
La máscara siguiente aparta únicamente relaciones conocidas con desarrollo/reserva. No retira
ruido ni aplica una limpieza. Los IDs de prompts externos no se equiparan a los oficiales por
parecerse en el nombre. Esta comprobación tampoco descarta paráfrasis ni todo parentesco semántico.''')
code(original(18))
code(original(19))
md('''**Observación.** Se apartan 18.210 apariciones relacionadas con la evaluación y se exploran
1.480.075 filas. Las repeticiones explican que haya más apariciones apartadas que IDs oficiales.
Los vacíos, rechazos y frases siguen presentes en las filas exploradas.''')
md('''## 5. Cobertura, longitudes y formato
Contamos palabras por espacios, de forma consistente entre fuentes. El intervalo de 40–250
palabras es una referencia del concurso, **no un filtro**. Los textos fuera de ese intervalo
siguen en el análisis. Los indicadores de código, enlaces o caracteres son orientativos.''')
code('''# Características descriptivas; el texto original permanece intacto.
datos["fuente"] = datos["fuente"].astype("category")
datos["palabras"] = datos["text"].fillna("").str.split().str.len()
datos["caracteres"] = datos["text"].fillna("").str.len()
datos["vacio"] = datos["text"].fillna("").str.strip().eq("")
datos["fuera_40_250"] = ~datos["palabras"].between(40, 250)
datos["contiene_codigo"] = datos["text"].fillna("").str.contains(r"```|(?m:^\\s*(?:def |class |import |#include|SELECT ))", regex=True)
datos["contiene_enlace"] = datos["text"].fillna("").str.contains(r"https?://", regex=True)
datos["contiene_cjk"] = datos["text"].fillna("").str.contains(r"[\\u4e00-\\u9fff\\u3040-\\u30ff\\uac00-\\ud7af]", regex=True)
datos["texto_no_vacio"] = datos["text"].where(~datos["vacio"])
datos[["archivo", "model", "text", "palabras", "vacio"]].head()''')
code('''resumen_categorias = datos.groupby("categoria", observed=True).agg(
    apariciones=("text", "size"), textos_distintos=("texto_no_vacio", "nunique"),
    modelos=("model", "nunique"), mediana_palabras=("palabras", "median"),
    vacios=("vacio", "sum"), fuera_40_250=("fuera_40_250", "sum"),
)
display(resumen_categorias)
display(pd.crosstab(datos["model"], datos["categoria"]))''')
code('''# Esta vista evita que las copias del mismo texto y etiqueta dominen el gráfico.
# Es una vista estadística en memoria: no se deduplica ningún archivo.
textos_para_grafico = datos.loc[~datos["vacio"]].drop_duplicates(["text", "model"])
textos_para_grafico["model"].value_counts().reindex(modelos_oficiales).plot.barh(figsize=(10, 7))
plt.xlabel("Pares distintos de texto y etiqueta declarada")
plt.title("Cobertura de las 18 clases, sin repetir copias exactas")
plt.tight_layout()
plt.show()''')
code('''display(datos.groupby("unidad")["palabras"].describe().round(1))
figura, ejes = plt.subplots(1, 2, figsize=(12, 4))
for eje, unidad in zip(ejes, ["Pasaje", "Frase"]):
    datos.loc[datos["unidad"].eq(unidad), "palabras"].plot.hist(bins=40, ax=eje)
    eje.set(title=unidad, xlabel="Palabras", ylabel="Apariciones")
plt.tight_layout()
plt.show()''')
md('''**Lectura.** Las frases y pasajes no representan la misma unidad. Las 20.000 frases proceden
de 3.946 artículos; su mediana es de 21 palabras frente a 99 en los artículos correspondientes.
Una diferencia de longitud o formato ayuda a detectar un cambio de distribución, pero no demuestra
que una fuente empeore el modelo. Tampoco el idioma queda identificado por una expresión regular:
la marca CJK solo señala caracteres para revisar.''')
md('''## 6. Datos ausentes, duplicados y etiquetas contradictorias
Medimos repeticiones exactas, sin corregirlas. Agrupar por texto permite localizar etiquetas
incompatibles para una misma respuesta. No resolvemos los conflictos por mayoría de copias.''')
code('''campos_vacios = pd.DataFrame({columna: datos[columna].fillna("").str.strip().eq("")
                              for columna in ["id", "model", "text"]})
display(campos_vacios.groupby(datos["categoria"], observed=True).sum())
etiquetas_desconocidas = datos.loc[datos["model"].notna() & ~datos["model"].isin(modelos_oficiales), "model"]
display(etiquetas_desconocidas.value_counts().rename("apariciones").to_frame())

textos_validos = datos.loc[~datos["vacio"], ["text", "model", "fuente"]]
etiquetas_por_texto = textos_validos.groupby("text")["model"].nunique()
fuentes_por_texto = textos_validos.groupby("text", observed=True)["fuente"].nunique()
datos["conflicto_etiqueta"] = datos["text"].map(etiquetas_por_texto).fillna(0).gt(1)
datos["compartido_entre_fuentes"] = datos["text"].map(fuentes_por_texto).fillna(0).gt(1)
display(pd.Series({
    "Textos no vacíos distintos": len(etiquetas_por_texto),
    "Textos con etiquetas contradictorias": etiquetas_por_texto.gt(1).sum(),
    "Textos presentes en más de una fuente": fuentes_por_texto.gt(1).sum(),
    "Apariciones no vacías repetidas": textos_validos.duplicated("text").sum(),
}, name="cantidad").to_frame())''')
code('''conflictos = datos.loc[datos["conflicto_etiqueta"], ["fuente", "archivo", "model", "text"]]
with pd.option_context("display.max_colwidth", 220):
    display(conflictos.drop_duplicates(["text", "model"]).head(12))''')
md('''**Observación.** Después de apartar evaluación hay 518.864 textos exactos distintos no vacíos,
958.674 repeticiones adicionales y 15 textos con etiquetas diferentes. Las etiquetas están dentro
de las 18 clases, pero eso no certifica su identidad. El solapamiento con copias históricas suele
ser esperable; se distingue del solapamiento entre datasets externos en la tabla siguiente.''')
code('''# Cuántos textos comparte cada par de datasets externos, sin contar versiones dos veces.
externos = datos.loc[datos["categoria"].eq("Externo") & ~datos["vacio"], ["text", "fuente"]].drop_duplicates()
presencia = pd.crosstab(externos["text"], externos["fuente"])
solapamientos = presencia.T.dot(presencia)
with pd.option_context("display.max_columns", None):
    display(solapamientos)
# La diagonal es el número de textos distintos de cada dataset.
del presencia''')
md('''## 7. Señales de ruido y respuestas ajenas al encargo
Buscamos rechazos, presentaciones del asistente, solicitudes de instrucciones y errores de servicio.
**Solo los marcamos**. Una coincidencia puede ser un falso positivo y una ausencia no garantiza
que el texto sea pertinente. No usamos palabras sueltas como «sorry» o «AI» para descartarlo.''')
code(original(37))
code(original(38)+'\n\n# Se aplican sobre una vista para comparar; no reescribimos datos["text"].\n'+original(39))
code('''# La marca del autor se conserva aparte: ya apareció un relato válido marcado como rechazo.
indicadores_textuales = list(patrones)
datos["aviso_textual"] = coincidencias[indicadores_textuales].any(axis=1)
datos["aviso_servicio"] = coincidencias["bloqueo_o_error_declarado"]
datos["aviso_del_autor"] = coincidencias["rechazo_declarado_por_fuente"]
datos["senales_ruido"] = datos["aviso_textual"] | datos["aviso_servicio"]
display(coincidencias.groupby(datos["categoria"], observed=True).sum().T)
# Ninguna de estas marcas se usa para retirar filas.''')
code('''# Ejemplos legibles de cada señal para contrastar las reglas con el texto real.
for senal in ["presentacion_como_ia", "rechazo_directo", "pide_instrucciones", "error_servicio", "bloqueo_o_error_declarado"]:
    display(Markdown("**" + senal.replace("_", " ") + "**"))
    ejemplos = datos.loc[coincidencias[senal], ["fuente", "model", "text"]].drop_duplicates("text")
    with pd.option_context("display.max_colwidth", 450):
        display(ejemplos.head(2))''')
md('''**Observación.** Estas reglas señalan 8.805 apariciones en esta captura; aquí todas permanecen
en el EDA. Oleg y Tells `all` concentran muchas de ellas, pero con motivos diferentes.
La marca del autor no basta para interpretar un rechazo: prvsiyan marcó el relato «The Postcards».
Las explicaciones que empiezan por «HTTP 429 means…» tampoco son errores de servicio por sí mismas.''')
md("""### 7.1. Proporción de respuestas potencialmente inválidas
Estimamos la proporción de **vacíos, rechazos, mensajes de asistente ajenos al encargo y errores
/bloqueos de servicio** con las reglas anteriores. No contamos una respuesta como inválida solo
por estar duplicada, por su longitud, por contener código o por una marca `is_refusal` del autor.

Son **candidatas a inválidas**, no errores confirmados mediante revisión humana completa.
Pueden existir falsos positivos y omisiones. El denominador excluye únicamente las apariciones
reservadas para evaluación. Ninguna fila marcada se elimina.""")
code("""# any evita contar dos veces una fila que activa varias reglas.
resumen_invalidez = datos.groupby("fuente", observed=True).agg(
    respuestas=("text", "size"), posibles_invalidas=("senales_ruido", "sum"),
    vacias=("vacio", "sum"), avisos_textuales=("aviso_textual", "sum"),
    errores_servicio=("aviso_servicio", "sum"),
)
resumen_invalidez["porcentaje"] = (100 * resumen_invalidez["posibles_invalidas"] / resumen_invalidez["respuestas"]).round(2)

# Vista estadística por texto exacto: no se deduplica ningún archivo.
# Si una copia declara un error, ese texto queda marcado para revisar.
invalidez_por_texto = datos.assign(texto_revision=datos["text"].fillna(""))
invalidez_por_texto = invalidez_por_texto.groupby("texto_revision")["senales_ruido"].any()
resumen_global = pd.DataFrame({
    "total": [len(datos), len(invalidez_por_texto)],
    "posibles_invalidas": [datos["senales_ruido"].sum(), invalidez_por_texto.sum()],
}, index=["Apariciones en los archivos", "Textos exactos distintos; vacíos agrupados"])
resumen_global["porcentaje"] = (100 * resumen_global["posibles_invalidas"] / resumen_global["total"]).round(2)
display(resumen_global)
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(resumen_invalidez.sort_values("porcentaje", ascending=False))""")
code("""# Las versiones de una fuente pueden tener proporciones muy diferentes.
invalidez_archivos = datos.groupby("archivo", observed=True).agg(
    respuestas=("text", "size"), posibles_invalidas=("senales_ruido", "sum"),
).reindex(fuentes["archivo"]).fillna(0).astype(int)
invalidez_archivos["porcentaje"] = (
    100 * invalidez_archivos["posibles_invalidas"] / invalidez_archivos["respuestas"].replace(0, float("nan"))
).round(2)
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(invalidez_archivos.sort_values("porcentaje", ascending=False))
# Una tabla vacía tiene porcentaje indefinido, no una tasa de cero.
resumen_invalidez.sort_values("porcentaje")["porcentaje"].plot.barh(figsize=(10, 10))
plt.xlabel("Respuestas potencialmente inválidas (%)")
plt.title("Señales de invalidez por fuente; sin eliminar filas")
plt.tight_layout()
plt.show()""")
code("""display(Markdown(
    f"**Observación:** se señalan {int(resumen_global.iloc[0]['posibles_invalidas']):,} de "
    f"{int(resumen_global.iloc[0]['total']):,} apariciones "
    f"({resumen_global.iloc[0]['porcentaje']:.2f}%). "
    f"Contando textos exactos una sola vez, la proporción es "
    f"{resumen_global.iloc[1]['porcentaje']:.2f}%. "
    "Las tasas responden a preguntas diferentes. Los motivos se solapan: "
    "no se suman las columnas de vacíos, avisos y errores. "
    "Una tasa baja no demuestra utilidad ni identidad correcta de las etiquetas."
))""")

md('''## 8. Procedencia, identidad y temática
Los campos de identidad, área y prompt son declaraciones de cada fuente. No asignamos a un texto
un área oficial por contener una palabra. Revisamos los valores disponibles y ejemplos de cada fuente;
la cobertura semántica completa sigue siendo una tarea de revisión, no una conclusión automática.

El concurso describe seis áreas: filosofía, física, matemáticas, biología, informática y prosa creativa.
Una fuente con 40 etiquetas de dominio no tiene «40 áreas del concurso».''')
code('''for columna in ["label_status", "source_label_status", "domain", "source_license"]:
    valores = datos.loc[datos[columna].fillna("").ne(""), ["fuente", columna]]
    display(Markdown("**" + columna + "**"))
    display(valores.groupby(["fuente", columna], observed=True).size().rename("apariciones").to_frame())''')
md('''## 9. Revisión individual de las fuentes
Cada ficha muestra todas sus versiones, cobertura por modelo, longitudes, vacíos, señales de ruido,
solapamientos y ejemplos. Los porcentajes se calculan sobre las apariciones del archivo;
los textos distintos se cuentan sin vacíos. «Candidata» significa que merece una prueba posterior,
**no que el EDA haya demostrado una mejora**.

Las copias históricas y publicaciones se agrupan para navegar, con cada archivo visible en su tabla.
Los diagnósticos no modifican ni seleccionan los datos para un entrenamiento.''')
code('''resumen_archivos = datos.groupby("archivo", observed=True).agg(
    apariciones=("text", "size"), textos_distintos=("texto_no_vacio", "nunique"),
    modelos=("model", "nunique"), mediana_palabras=("palabras", "median"),
    minimo_palabras=("palabras", "min"), maximo_palabras=("palabras", "max"),
    vacios=("vacio", "sum"), avisos=("senales_ruido", "sum"),
    conflictos=("conflicto_etiqueta", "sum"), compartidos=("compartido_entre_fuentes", "sum"),
    fuera_40_250=("fuera_40_250", "sum"), con_codigo=("contiene_codigo", "sum"), con_enlace=("contiene_enlace", "sum"), con_cjk=("contiene_cjk", "sum"),
)
# El reindex mantiene visibles las tablas vacías, que no aparecen en groupby.
resumen_archivos = resumen_archivos.reindex(fuentes["archivo"])
for columna in ["apariciones", "textos_distintos", "modelos", "vacios", "avisos", "conflictos", "compartidos", "fuera_40_250", "con_codigo", "con_enlace", "con_cjk"]:
    resumen_archivos[columna] = resumen_archivos[columna].fillna(0).astype(int)
resumen_archivos["avisos_pct"] = (100 * resumen_archivos["avisos"] / resumen_archivos["apariciones"].replace(0, float("nan"))).round(2)
resumen_archivos = resumen_archivos.join(resumen_particion)
''')
import csv
rows=list(csv.DictReader((ROOT/'reports/datos/limpieza/auditoria_completa_v003/fuentes.csv').open()))
groups={}
for r in rows:
 if r['categoria']=='Externo':g=r['archivo'].split('/')[2]
 elif r['categoria'] in ['Generado','Derivado']:g=r['categoria']+' / '+r['dataset']
 else:g=r['categoria']
 groups.setdefault(g,[]).append(r['archivo'])
contexts={
'alperen5252525__ntl-vertex-gemini-proxy-gpt-generations':('Vertex Gemini y proxy GPT','Candidata como complemento. Cubre parte de las clases; el acceso por proxy y la etiqueta declarada no prueban equivalencia con el modelo servido en el concurso.'),
'crtproduction__name-that-llm-open-pool':('Open Pool','Candidata amplia, con fuerte solapamiento con otras fuentes. Las dos capturas son versiones, no lotes independientes. `gemini37_unverified` se conserva para examinar su identidad incierta; no debe confundirse con respuestas verificadas.'),
'danielandresmiranda__ntl-openrouter-glm-kimi':('OpenRouter GLM y Kimi','Complemento específico de GLM/Kimi. Su cobertura parcial puede ser útil para clases escasas, pero el EDA no demuestra mejora ni autentica cada ruta de OpenRouter.'),
'elliotthankinson__ntl-tells-v4':('Tells v4','Comparar `all`, `filtered` y `pass`: la selección cambia la cobertura de clases. Las entradas teacher son vistas de respuestas existentes. Un discriminador del autor no equivale a verdad sobre identidad o utilidad.'),
'enaimaan__ntl-openai-generated-responses':('Respuestas OpenAI de enaimaan','Requiere aclaración de permisos antes de decidir su uso. El LICENSE local dice que la revisión de derechos de las respuestas no está terminada; el CC BY de metadatos no basta para resolverla. Tiene bloques de prompts compartidos y etiquetas de servicio declaradas.'),
'keisukefujiwara__nlm-extra-gen':('Generaciones extra de keisukefujiwara','Candidata complementaria, con licencia declarada CC0. Revisar las clases cubiertas y la ruta proxy; una licencia abierta no verifica la identidad del modelo.'),
'kilupy__ntl-18-model-corpus':('Corpus de 18 modelos de kilupy','Candidata para estudiar diferencias entre autores sobre prompts compartidos. Tiene bloques de Claude y otros modelos con distinto número de prompts; emparejamiento dentro de cada bloque, no necesariamente entre ellos. El README declara CC BY 4.0 aunque el inventario dice unknown.'),
'kilupy__ntl-claude-family-passages':('Familia Claude de kilupy','Complemento centrado en cinco Claude, con solapamiento con el corpus de 18 modelos. No sumar ambos como generaciones independientes. El README declara CC BY 4.0. Sus dominios propios no son automáticamente las seis áreas oficiales.'),
'liuyihuileo__ntl-external-training-candidates-18':('Candidatos externos de liuyihuileo','Distinguir pasajes, subconjunto de artículos y frases extraídas. Las frases siguen fuera de futuros entrenamientos por tu decisión, pero se analizan aquí. Artículos y frases comparten ancestros; no son 20.000 generaciones independientes.'),
'nuridudak__ntl-130k-clean-passages':('NTL 130k Clean Passages','Candidata como mezcla amplia. La versión de 122k y la combinación de 130k se solapan, y reúnen otras fuentes públicas. El nombre clean no demuestra ausencia de ruido, conflictos o parentesco con otras tablas.'),
'olegzholobov__name-that-llm-response-corpus':('Corpus de respuestas de Oleg','Requiere revisión de procedencia y licencias por celda. Incluye tareas y formatos heterogéneos; que una respuesta tenga 40–250 palabras no confirma pertinencia. La licencia Other es una mezcla de condiciones originales, no un permiso global.'),
'prvsiyan__prvsiyans-extended-name-that-llm-dataset':('Dataset ampliado de prvsiyan','Candidata conservando source_prompt_id y los ancestros. Las versiones y provenance se solapan. El JSONL contiene una llamada fallida adicional frente al CSV: la mantenemos como observación del EDA. is_refusal no es una clasificación infalible.'),
'willrice__name-that-llm-openrouter-harvest':('OpenRouter Harvest','Candidata en su tabla de pasajes. Calls, pilot, trials y setting_trials sirven para estudiar procedencia y cambios de configuración; no asumir que todos los intentos son muestras nuevas de una misma distribución.'),
'zakirkhanaleemi__name-that-llm-benchmarks-proxy-generations':('Generaciones proxy de benchmarks','Complemento pequeño y parcial. Revisar tareas y rutas de servicio; etiquetas de benchmarks/proxy no certifican que la distribución coincida con los párrafos del concurso.'),
'zeminglii__ntl-own-exact-route-generations':('Generaciones de ruta declarada de zeminglii','Candidata complementaria. La fuente declara una ruta de generación concreta; mantener esa procedencia y revisar los modelos ausentes y el solapamiento con pools.'),
}
order=sorted(groups,key=lambda g:(0 if g=='Original' else 1 if '__' in g else 2 if g.startswith('Generado') else 3,g))
for number,g in enumerate(order,1):
 title,note=contexts.get(g,(g,''))
 if not note:
  if g=='Original':note='Referencia de distribución y etiquetas del concurso. Solo se muestran los 1.727 ejemplos FIT; no se inspeccionan textos de desarrollo o reserva.'
  elif g=='Histórico':note='Copias de datos usadas por campañas anteriores. Son evidencia de qué se utilizó, no nuevas generaciones. Cada archivo conserva su campaña en la ruta; no tocar los snapshots históricos.'
  elif g=='Publicación':note='Releases y copias de los publicadores. Repetir un paquete en tres checkouts no aumenta la diversidad. El EDA lee la captura estable y no interfiere con los publicadores.'
  elif g=='Recurso':note='Textos oficiales con rasgos de estilo. Aporta variables descriptivas, pero no respuestas nuevas; solo se inspecciona FIT.'
  elif 'perturbations' in g:note='Transformaciones de textos existentes. Cambiar orden u omitir palabras puede modificar la señal de autoría; conservar el parentesco. Su utilidad requiere una ablación posterior, no se deduce del volumen.'
  elif 'splice' in g:note='Originales, fragmentos y combinaciones de pasajes. Conservar todos los ancestros; no interpretar las mezclas como respuestas auténticas nuevas.'
  elif g.startswith('Derivado'):note='Pools o vistas construidos a partir de fuentes ya disponibles. Examinar qué añaden frente a sus originales; no tratarlos como evidencia independiente.'
  elif 'poe' in g:note='Generaciones con identidad experimental basada en un bot seleccionado. Esa selección no autentica el modelo subyacente. Se muestran para revisar, sin promoverlas a identidad verificada.'
  elif 'pilot_v003' in g:note='Lote experimental que incluye sustitutos de modelo. Comparar model y training_target; un sustituto no cuenta como muestra auténtica del autor objetivo.'
  elif 'pilot_v004' in g:note='Lote concentrado inicialmente en cinco grupos del train, con añadidos posteriores. Esos cinco asuntos no son cinco áreas oficiales. Examinar cobertura real sin inferir equilibrio a partir del nombre del lote.'
  elif 'pilot_v009' in g:note='Generaciones a partir de prompts reconstruidos de grupos FIT. Son reconstrucciones, no instrucciones originales confirmadas. source_prompt_group conserva el parentesco; las longitudes y autores pueden estar desequilibrados.'
  elif 'six_areas' in g:note='Prompts diseñados para seis áreas, con cobertura observada dependiente del modelo y la disponibilidad. Verificar conteos y estados de identidad; la planificación equilibrada no garantiza respuestas aceptadas equilibradas.'
  else:note='Lote propio con estados de identidad que deben conservarse. Las tablas responses, verified y train pueden describir las mismas respuestas. El recuento de apariciones no equivale a generaciones independientes.'
 md(f'### 9.{number}. {title}\n\n{note}')
 code(f'''fuente_actual = {g!r}
archivos_actuales = fuentes.loc[fuentes["grupo_inventario"].eq(fuente_actual), "archivo"].tolist()
muestra = datos.loc[datos["fuente"].eq(fuente_actual)]
# Todas las versiones visibles, incluso las que no contienen filas explorables.
with pd.option_context("display.max_rows", None, "display.max_columns", None, "display.max_colwidth", None):
    display(resumen_archivos.loc[archivos_actuales])
# Cobertura por modelo y distribución de longitudes para esta fuente.
display(muestra.groupby("model").agg(
    apariciones=("text", "size"), textos_distintos=("texto_no_vacio", "nunique"),
    mediana_palabras=("palabras", "median"), avisos=("senales_ruido", "sum"),
))
display(muestra["palabras"].describe(percentiles=[.05, .25, .5, .75, .95]).round(1).to_frame())
# Ejemplos reproducibles; la muestra no certifica la calidad de todo el corpus.
ejemplos = muestra.loc[~muestra["vacio"], ["archivo", "model", "text"]].drop_duplicates("text")
with pd.option_context("display.max_colwidth", 500):
    display(ejemplos.sample(n=min(3, len(ejemplos)), random_state=44))''')
 code('''# Vista por texto distinto para que las copias no multipliquen la misma longitud.
if len(muestra):
    textos_fuente = muestra.loc[~muestra["vacio"]].drop_duplicates(["text", "model"])
    if len(textos_fuente):
        figura, ejes = plt.subplots(1, 2, figsize=(12, 4))
        textos_fuente["model"].value_counts().plot.barh(ax=ejes[0])
        ejes[0].set(xlabel="Pares texto/etiqueta distintos", title="Cobertura")
        textos_fuente["palabras"].plot.hist(bins=30, ax=ejes[1])
        ejes[1].axvline(40, color="grey", linestyle="--")
        ejes[1].axvline(250, color="grey", linestyle="--")
        ejes[1].set(xlabel="Palabras", ylabel="Textos", title="Longitudes; referencia 40–250")
        plt.tight_layout()
        plt.show()
# Disponibilidad de metadatos: una casilla vacía no significa identidad verificada.
campos = ["prompt_id", "source_prompt_group", "domain", "label_status", "source_license"]
display(muestra[campos].fillna("").ne("").sum().rename("filas_con_dato").to_frame())
''')
 code('''# Observación calculada para esta fuente; no depende de valores escritos a mano.
if len(muestra):
    display(Markdown(
        f"**Observación:** {len(muestra):,} apariciones; "
        f"{muestra['texto_no_vacio'].nunique():,} textos no vacíos distintos; "
        f"{muestra['model'].nunique()} clases. "
        f"{muestra['vacio'].sum():,} vacíos y {muestra['senales_ruido'].sum():,} apariciones con señales de ruido. "
        f"El {100 * muestra['fuera_40_250'].mean():.1f}% queda fuera de 40–250 palabras. "
        f"El {100 * muestra['compartido_entre_fuentes'].mean():.1f}% aparece también en otra fuente lógica "
        "(incluidas copias históricas/publicadas). Estas cifras describen datos; no miden mejora del modelo."
    ))
else:
    display(Markdown("**Observación:** esta fuente no tiene filas explorables en la captura. No se omite del inventario."))''')
md('''## 10. Qué podemos concluir y qué sigue pendiente

- El inventario permite localizar fuentes con cobertura parcial, copias repetidas, vacíos, rechazos y formatos distintos.
- Las fichas distinguen potencial de uso y dudas de procedencia; no clasifican automáticamente una fuente como buena o mala para el modelo.
- La distribución de temas no queda validada por nombres de dominio ni por tres ejemplos. Hace falta revisar prompts y una muestra temática más amplia si se quiere certificar esa cobertura.
- Los duplicados exactos se cuantifican. Paráfrasis, duplicados aproximados y parentescos no declarados siguen sin una comprobación exhaustiva.
- No hemos resuelto etiquetas contradictorias, eliminado respuestas, seleccionado versiones o construido una mezcla de entrenamiento.
- Las frases se conservan en el EDA y siguen excluidas de futuros entrenamientos según tu decisión anterior.

**Documentación consultada:** [overview oficial](https://www.kaggle.com/competitions/name-that-llm/overview/abstract)
y [descripción de datos](https://www.kaggle.com/competitions/name-that-llm/data), con copias locales en
`reports/augmentation/seguimiento/augmentation_resume_20261113/`; README/metadata de cada fuente en `data/raw/external/`.
[CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) y
[CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) admiten usos comerciales bajo sus
condiciones. Esto no resuelve derechos indefinidos de una fuente ni autoriza por sí solo todos sus componentes.

La auditoría de Claude enlazada en los informes anteriores corresponde a la versión anterior del notebook.
**No se presenta como una revisión de esta nueva versión de EDA.**''')
book=nb.v4.new_notebook(cells=cells,metadata=old.metadata)
nb.validate(book)
nb.write(book,BOOK)
(REPORT/'build.json').write_text(json.dumps({'notebook':str(BOOK.relative_to(ROOT)),'groups':len(groups),'files':len(rows),'cells':len(cells),'previous_notebook':str(backup.relative_to(ROOT)),'scope':'read-only EDA; no data cleaning or training'},indent=2)+'\n')
print('EDA built:',len(groups),'source groups;',len(cells),'cells')
