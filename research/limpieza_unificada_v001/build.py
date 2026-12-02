"""Notebook de limpieza explicada, desde un maestro inmutable, sin entrenar."""
from pathlib import Path
import shutil
import nbformat as nb

ROOT = Path(__file__).resolve().parents[2]
BOOK = ROOT / 'notebooks/datos/02_limpieza_versionada.ipynb'
REPORT = ROOT / 'reports/datos/limpieza/limpieza_unificada_v001'
BACKUP = REPORT / 'notebook_anterior.ipynb'
if not BACKUP.exists():
    shutil.copy2(BOOK, BACKUP)
old = nb.read(BACKUP, as_version=4)
cells = []
def md(text): cells.append(nb.v4.new_markdown_cell(text.strip()))
def code(text): cells.append(nb.v4.new_code_cell(text.strip()))
def previous(index): return old.cells[index].source

md('''# Limpieza de todos los datos: contenido, copias y longitud

Partimos de **un único archivo maestro sin limpiar**, construido con las mismas 116 tablas
congeladas del EDA. Incluye datos oficiales, fuentes externas, aumentos propios, versiones y
copias históricas. Cada fila es una **aparición en un archivo**, no necesariamente una generación nueva.

El objetivo es reducir repeticiones y contenido inválido de forma explicable. En cada paso vemos
qué hacemos, algunos ejemplos y cuántas filas quedan. Conservamos el texto exacto, las etiquetas
originalmente declaradas y la procedencia; no corregimos el estilo del modelo.

**Recorrido:** entrada y particiones → respuestas inválidas → frases excluidas → etiquetas en
conflicto → duplicados exactos → longitud → revisiones pendientes → balance y exportación.

El entrenamiento Qwen está **detenido por petición del usuario**. Este notebook no entrena ni
reanuda procesos. La ejecución guardada es una **vista previa** (`guardar = False`): el maestro
sí existe en disco, pero las nuevas salidas limpias solo se exportan al activar la última sección.''')
md('''## 1. Preparación
Usamos pandas para las tablas y matplotlib para los gráficos. El código se organiza en pasos cortos,
sin funciones auxiliares en el notebook. Las observaciones numéricas se calculan con los resultados
de esta ejecución, para que no se queden desactualizadas al cambiar una regla.''')
code(previous(2).replace("data/catalog.csv", "data/interim/catalog.csv"))
code('''version = "limpieza_unificada_v001"
guardar = False
carpeta_maestro = raiz / "data/derived/unificado_v001"
carpeta_limpios = raiz / "data/cleaned" / version
carpeta_cuarentena = raiz / "data/quarantine" / version
carpeta_informe = raiz / "reports/datos/limpieza" / version
fuentes = pd.read_csv(carpeta_maestro / "fuentes.csv", keep_default_na=False)
fuentes[["archivo", "categoria", "licencia_declarada"]].head()''')
md('''## 2. Leer el archivo unificado
`data/derived/unificado_v001/datos.parquet` reúne las **1.498.285 apariciones** de la captura del EDA.
Su preparación se hizo por archivo para no mantener todas las fuentes cargadas a la vez. El generador
reproducible está en `research/limpieza_unificada_v001/prepare.py`.

Aquí leemos el maestro ya construido. Las columnas de las distintas fuentes se conservan; los
metadatos heterogéneos se almacenan como cadenas. `ruta_snapshot` apunta al original congelado,
`archivo` y `fila_origen` localizan la aparición, e `id_registro` es un número consecutivo **de esta versión**.
No es un identificador del autor ni del prompt.

La captura no incorpora futuras generaciones de los colectores. Las filas vacías, las frases y los
duplicados siguen presentes en el maestro: la limpieza empieza en las secciones siguientes.''')
code('''# Arrow reduce la memoria de las numerosas columnas de metadatos.
datos = pd.read_parquet(carpeta_maestro / "datos.parquet", dtype_backend="pyarrow")
# El motor de Python admite todas las expresiones regulares de las reglas de contenido.
datos["text"] = datos["text"].astype("string[python]")
datos["model"] = datos["model"].astype("string[python]")
filas_maestro = len(datos)
filas_por_archivo = datos.groupby("archivo", observed=True).size().rename("filas_cargadas")
datos[["id_registro", "archivo", "fila_origen", "model", "text"]].head()''')
code('''display(pd.Series({
    "Archivos del inventario": len(fuentes),
    "Apariciones cargadas": len(datos),
    "Textos no vacíos distintos": datos.loc[datos["text"].fillna("").str.strip().ne(""), "text"].nunique(),
    "Vacíos o ausentes": datos["text"].fillna("").str.strip().eq("").sum(),
}, name="cantidad").to_frame())''')
md('''**Cómo leer el recuento.** Una respuesta puede aparecer en un dataset original, en un pool externo
y en varias versiones. Sumarlas describe el almacenamiento, pero no la cantidad de información nueva.
No eliminamos archivos originales para corregir esa repetición.''')
md('''## 3. Mantener fuera el desarrollo y la reserva
Reutilizamos la partición histórica por prompt, sin crear cortes nuevos. Aislamos los IDs y ancestros
reservados conocidos, así como las copias exactas de esos textos. Si una aparición revela que un texto
está reservado, apartamos también sus copias exactas aunque les falte ese metadato.

Esta protección no demuestra ausencia de paráfrasis o relaciones no documentadas. No utilizamos
resultados de desarrollo ni de reserva para elegir reglas, longitudes o ejemplos de limpieza.''')
code(previous(5))
code('''ids_reservados = set(desarrollo["id"]) | set(reserva["id"])
grupos_reservados = set(desarrollo["prompt_id"]) | set(reserva["prompt_id"])
textos_reservados = originales.loc[originales["id"].isin(ids_reservados), "text"]
fuera_fit = datos["id"].isin(ids_reservados) | datos["text"].isin(textos_reservados)
for columna in ["source_id", "source_id_a", "source_id_b", "article_id"]:
    fuera_fit |= datos[columna].isin(ids_reservados)
for columna in ["source_prompt_group", "source_prompt_group_a", "source_prompt_group_b", "source_prompt_id"]:
    fuera_fit |= datos[columna].isin(grupos_reservados)

# Propagamos la reserva a todas las copias exactas de un texto no vacío.
textos_apartados = datos.loc[fuera_fit & datos["text"].fillna("").str.strip().ne(""), "text"]
fuera_fit |= datos["text"].isin(textos_apartados)
apartados = datos.loc[fuera_fit].copy()
apartados["motivo_retirada"] = "relacion_con_evaluacion"
datos = datos.loc[~fuera_fit].copy()
filas_analizadas = len(datos)
datos[["id_registro", "archivo", "model", "text"]].head()''')
code('''display(Markdown(
    f"**Resultado:** apartamos {len(apartados):,} apariciones por relaciones conocidas con evaluación. "
    f"Revisamos las {len(datos):,} restantes. Los textos apartados no se muestran como ejemplos de limpieza."
))''')
md('''## 4. Detectar respuestas inválidas
Buscamos vacíos, rechazos explícitos al comienzo del mensaje, peticiones de instrucciones y errores
de servicio. No basta con encontrar palabras como *sorry*, *AI* o *error* en cualquier parte.

La copia en minúsculas sirve exclusivamente para detectar patrones: `text` permanece intacto.
Una respuesta que comienza rechazando el encargo se aparta completa aunque después dé una alternativa,
según el criterio acordado. La marca `is_refusal` de un dataset se trata solo como aviso, porque puede
etiquetar como rechazo una respuesta válida.''')
code(previous(14))
code(previous(15))
code(previous(16))
code(previous(17))
md('''### Revisar ejemplos antes de interpretar el resultado
Los motivos pueden solaparse, por lo que la suma de coincidencias puede superar el número de filas
retiradas. Mostramos textos completos para poder detectar falsos positivos. Son reglas heurísticas:
no afirmamos que encuentren todo el ruido ni que todas las coincidencias sean inequívocas.''')
code(previous(19))
md('''**Dos excepciones útiles.** El relato «The Postcards» no se retira solo por la marca de rechazo del
autor. Tampoco se elimina una explicación que empieza con «HTTP 429 means…»: la regla de error exige
un formato explícito como `HTTP 429: ...`. La temática o una palabra aislada no bastan.''')
code(previous(22))
code(previous(23))
md('''## 5. Separar las frases sueltas
Mantenemos la decisión de excluir el archivo de 20.000 frases del entrenamiento. Esto no significa
que toda respuesta corta sea inválida: aquí usamos la **procedencia del archivo**, no un corte por
longitud. Los artículos completos de esa misma fuente siguen disponibles.''')
code(previous(25))
code(previous(26))
md('''## 6. Etiquetas ausentes o contradictorias
Primero apartamos etiquetas que no pertenecen a las 18 clases oficiales. Después buscamos textos
**exactamente iguales** atribuidos a varios modelos. No elegimos por mayoría: cinco copias de una
etiqueta no son cinco pruebas independientes de autoría. Los grupos conflictivos quedan para revisión.

Tener una etiqueta reconocida no verifica el modelo generador. La información de proveedor e identidad
sigue en las columnas originales y deberá revisarse al seleccionar las fuentes para entrenar.''')
code('''etiquetas_pendientes = limpios.loc[~limpios["model"].isin(modelos_oficiales)].copy()
etiquetas_pendientes["motivo_retirada"] = "etiqueta_ausente_o_no_oficial"
limpios = limpios.loc[limpios["model"].isin(modelos_oficiales)].copy()

etiquetas_por_texto = limpios.groupby("text", sort=False)["model"].nunique()
textos_conflictivos = etiquetas_por_texto.loc[etiquetas_por_texto.gt(1)].index
conflictos = limpios.loc[limpios["text"].isin(textos_conflictivos)].copy()
conflictos["motivo_retirada"] = "texto_exacto_con_etiquetas_distintas"
limpios = limpios.loc[~limpios["text"].isin(textos_conflictivos)].copy()
display(conflictos[["id_registro", "archivo", "model", "text"]].head())
limpios[["id_registro", "archivo", "model", "text"]].head()''')
code('''display(Markdown(
    f"**Resultado:** {len(etiquetas_pendientes):,} filas con etiqueta pendiente y "
    f"{len(conflictos):,} apariciones de {len(textos_conflictivos):,} textos con etiquetas contradictorias. "
    "Se apartan para revisión; no se relabelan automáticamente."
))''')
md('''## 7. Consolidar duplicados exactos sin perder procedencia
Una vez apartados los conflictos, conservamos una fila por texto exacto. Si existe una aparición en
el archivo oficial FIT, la preferimos como representante; en los demás casos se usa la primera fila
según el orden fijo del maestro. Esta elección no certifica la licencia ni la identidad de otra copia.

**Todas las apariciones quedan enlazadas** con `id_representante`: conservamos sus IDs, archivos,
licencias y ancestros en `procedencias`. Así podemos reconstruir de dónde salió cada texto y comprobar
la unión de sus restricciones antes de entrenar. No basta con mirar solo la fila representante.

No normalizamos espacios ni puntuación y no fusionamos paráfrasis. Esas diferencias pueden contener
señales útiles del modelo. Este paso reduce repeticiones exactas, no garantiza independencia entre prompts.''')
code('''# Guardamos el tamaño anterior para medir la reducción de este paso.
filas_antes_duplicados = len(limpios)
limpios["es_original_fit"] = limpios["categoria"].eq("Original") & limpios["id"].isin(set(fit["id"]))
representantes = (
    limpios.sort_values(["es_original_fit", "id_registro"], ascending=[False, True], kind="stable")
    .drop_duplicates("text")
    .set_index("text")["id_registro"]
)
limpios["id_representante"] = limpios["text"].map(representantes).astype("int64")
procedencias = limpios.copy()
duplicados = limpios.loc[limpios["id_registro"].ne(limpios["id_representante"])].copy()
duplicados["motivo_retirada"] = "copia_exacta_consolidada"
limpios = limpios.loc[limpios["id_registro"].eq(limpios["id_representante"])].copy()
display(duplicados[["id_registro", "id_representante", "archivo", "model", "text"]].head())
limpios[["id_registro", "archivo", "model", "text"]].head()''')
code('''display(Markdown(
    f"**Resultado:** consolidamos {len(duplicados):,} copias exactas "
    f"({100 * len(duplicados) / max(filas_antes_duplicados, 1):.2f}% de este paso). "
    f"Quedan **{len(limpios):,} pasajes distintos** para seguir revisando. "
    "No son todavía una mezcla aprobada para entrenamiento."
))''')
md('''### Qué modelos conservamos
Comparamos el número de apariciones antes de consolidar con el de textos distintos después. Una
reducción desigual puede deberse a que un modelo se repite en más pools, no a que sus respuestas sean peores.''')
code('''balance_modelos = pd.DataFrame({
    "apariciones_antes": procedencias.groupby("model").size(),
    "textos_distintos": limpios.groupby("model").size(),
}).reindex(modelos_oficiales).fillna(0).astype(int)
balance_modelos["copias_consolidadas"] = balance_modelos["apariciones_antes"] - balance_modelos["textos_distintos"]
balance_modelos''')
md('''## 8. Longitud de los pasajes: observar antes de recortar
Medimos **palabras separadas por espacios** y caracteres. No son tokens del modelo: fórmulas, código
y signos pueden hacer que ambas medidas se comporten de forma distinta.

Analizamos pasajes completos, no la longitud de cada oración. Comparamos las fuentes externas con
los originales **FIT**, sin consultar desarrollo o reserva. En esta versión **no se elimina ninguna
fila solo por longitud**: primero veremos distribuciones, posibles cortes y ejemplos.''')
code(r'''limpios["palabras"] = limpios["text"].str.count(r"\S+").astype(int)
limpios["caracteres"] = limpios["text"].str.len().astype(int)
limpios[["id_registro", "model", "palabras", "caracteres", "text"]].head()''')
code(r'''longitudes_fit = originales.loc[originales["id"].isin(fit["id"]), "text"].str.count(r"\S+")
display(pd.DataFrame({
    "Originales FIT": longitudes_fit.describe(percentiles=[.01, .05, .5, .95, .99]),
    "Candidatos distintos": limpios["palabras"].describe(percentiles=[.01, .05, .5, .95, .99]),
}).round(1))''')
md('''### Distribución y cola de textos largos
El primer gráfico muestra todos los pasajes mediante intervalos; el segundo compara el cuerpo de la
distribución con FIT. Limitamos solo el eje del segundo gráfico al percentil 99 de los candidatos para
que se vea la zona habitual. Los textos fuera del gráfico permanecen en los datos y en el resumen.''')
code('''intervalos = [0, 10, 20, 40, 80, 150, 250, 500, 1000, float("inf")]
tramos = pd.cut(limpios["palabras"], bins=intervalos, right=False)
resumen_longitud = tramos.value_counts(sort=False).rename("pasajes").to_frame()
resumen_longitud["porcentaje"] = (100 * resumen_longitud["pasajes"] / len(limpios)).round(2)
display(resumen_longitud)

fig, ejes = plt.subplots(1, 2, figsize=(14, 4))
resumen_longitud["pasajes"].plot.bar(ax=ejes[0], color="steelblue")
ejes[0].set(title="Pasajes distintos por longitud", xlabel="Palabras [desde, hasta)", ylabel="Pasajes")
limite_grafico = max(100, int(limpios["palabras"].quantile(.99)))
ejes[1].hist(limpios["palabras"], bins=50, range=(0, limite_grafico), density=True, alpha=.5, label="Candidatos")
ejes[1].hist(longitudes_fit, bins=50, range=(0, limite_grafico), density=True, alpha=.5, label="Originales FIT")
ejes[1].set(title="Zona central: densidad dentro del intervalo visible", xlabel="Palabras", ylabel="Densidad")
ejes[1].legend()
plt.tight_layout()
plt.show()''')
md('''### Longitud por fuente y modelo
Para comparar fuentes contamos cada texto una vez dentro de cada dataset, aunque aparezca en varios
archivos de ese dataset. Un mismo texto puede figurar en más de una fuente: **esta tabla no se suma**
para obtener el tamaño de la mezcla. Evitamos atribuir todo el texto al archivo elegido como representante.''')
code('''por_fuente = procedencias[["dataset_inventario", "text", "model", "id_representante"]].drop_duplicates(["dataset_inventario", "text"])
por_fuente["palabras"] = por_fuente["id_representante"].map(limpios.set_index("id_registro")["palabras"])
longitud_fuentes = por_fuente.groupby("dataset_inventario")["palabras"].describe(percentiles=[.05, .5, .95])
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(longitud_fuentes.round(1))
display(limpios.groupby("model")["palabras"].describe(percentiles=[.05, .5, .95]).round(1))''')
md('''### Cuánto perderíamos con distintos cortes
Los límites siguientes son **escenarios para comparar**, no reglas aprobadas ni límites oficiales del
concurso. La tabla muestra cuántos candidatos se apartarían y cuántos originales FIT quedarían fuera.
Una reducción grande no equivale a una mejora del modelo; puede eliminar respuestas válidas o cambiar
la distribución de clases.''')
code('''escenarios = []
for minimo, maximo in [(1, None), (10, None), (20, None), (40, None), (1, 250), (40, 250), (20, 500)]:
    conservar = limpios["palabras"].ge(minimo)
    conservar_fit = longitudes_fit.ge(minimo)
    if maximo is not None:
        conservar &= limpios["palabras"].le(maximo)
        conservar_fit &= longitudes_fit.le(maximo)
    escenarios.append({
        "mínimo": minimo, "máximo": "sin límite" if maximo is None else str(maximo),
        "conservaríamos": int(conservar.sum()), "retiraríamos": int((~conservar).sum()),
        "retirada_pct": round(100 * (~conservar).mean(), 2),
        "originales_FIT_fuera": int((~conservar_fit).sum()),
    })
impacto_longitud = pd.DataFrame(escenarios)
impacto_longitud''')
md('''### Leer los extremos
Mostramos ejemplos cortos completos y una vista inicial de los largos. El texto completo de estos
últimos sigue accesible mediante `id_registro` en `limpios` o en el maestro. No confundimos la
abreviación visual de pandas con una respuesta realmente truncada.''')
code('''with pd.option_context("display.max_colwidth", None):
    display(limpios.nsmallest(6, "palabras")[["id_registro", "archivo", "model", "palabras", "text"]])
with pd.option_context("display.max_colwidth", 500):
    display(limpios.nlargest(6, "palabras")[["id_registro", "archivo", "model", "palabras", "text"]])''')
code('''display(Markdown(
    f"**Observación:** la mediana es {limpios['palabras'].median():.0f} palabras en los candidatos y "
    f"{longitudes_fit.median():.0f} en FIT. Hay {limpios['palabras'].lt(20).sum():,} candidatos con menos "
    f"de 20 palabras y {limpios['palabras'].gt(500).sum():,} con más de 500. "
    "Estas cifras señalan qué revisar; no son motivos automáticos de retirada."
))''')
md('''## 9. Revisiones que no resolvemos con un filtro de longitud
Una respuesta larga puede ser una conversación, un volcado de API o una salida repetitiva; una corta
puede ser válida. En esta sección marcamos **avisos para revisar**, sin nuevas retiradas:

- Derivados de mezclas de fragmentos, permutaciones u omisiones: no son generaciones independientes.
- Finalización por límite de tokens: puede indicar truncamiento, pero el metadato no demuestra por sí
  solo que el texto sea inutilizable.
- Procedencia o permisos pendientes: los datos de enaimaan y Oleg ya estaban apartados de la mezcla
  de Qwen por revisiones pendientes. Que un texto aparezca además en otro pool no resuelve sus derechos.

El tema ajeno al concurso requiere revisión del pasaje. No eliminamos por palabras clave como
*code* o por tener fórmulas: informática y matemáticas forman parte del concurso. Tampoco aplicamos
un clasificador temático sin comprobar primero sus errores.''')
code('''# Los avisos se calculan sobre TODAS las procedencias de cada texto, no solo su representante.
procedencias["aviso_transformacion"] = procedencias["archivo"].astype("string[python]").str.contains(
    r"splice_originals|word_perturbations|sentence_perturbations", regex=True, na=False
)
procedencias["aviso_truncamiento"] = False
for columna in ["finish_reason", "finish_reason_norm", "finish", "stop_reason"]:
    procedencias["aviso_truncamiento"] |= procedencias[columna].fillna("").str.lower().isin(["length", "max_tokens", "max_output_tokens"])
procedencias["aviso_permisos_pendientes"] = procedencias["archivo"].astype("string[python]").str.contains(
    r"enaimaan__|olegzholobov__", regex=True, na=False
)
columnas_avisos = ["aviso_transformacion", "aviso_truncamiento", "aviso_permisos_pendientes"]
avisos_por_texto = procedencias.groupby("id_representante")[columnas_avisos].any()
for columna in columnas_avisos:
    limpios[columna] = limpios["id_representante"].map(avisos_por_texto[columna])
display(limpios[columnas_avisos].sum().rename("textos_para_revisar").to_frame())
limpios.loc[limpios[columnas_avisos].any(axis=1), ["id_registro", "model", "text"] + columnas_avisos].head()''')
md('''**Interpretación.** Los avisos pueden solaparse. No eliminarlos aquí no significa que estén aprobados
para entrenar. Antes de preparar una mezcla habrá que elegir fuentes, resolver permisos e identidad,
y decidir explícitamente si se incorporan transformaciones artificiales. La limpieza de contenido
no sustituye esas decisiones ni una evaluación del efecto de cada fuente.''')
md('''## 10. Balance final de la limpieza
El balance separa pasos excluyentes: cada aparición termina en una sola categoría de salida. Las
copias consolidadas se distinguen del ruido; no son respuestas incorrectas. La reserva tampoco es
ruido y se registra aparte.''')
code('''cuarentena = pd.concat([retiradas, frases, etiquetas_pendientes, conflictos, duplicados], ignore_index=True)
cuarentena[["id_registro", "archivo", "model", "motivo_retirada", "text"]].head()''')
code('''balance = filas_por_archivo.to_frame()
for nombre, tabla in [
    ("apartadas_evaluacion", apartados), ("retiradas_contenido", retiradas),
    ("frases_separadas", frases), ("etiquetas_pendientes", etiquetas_pendientes),
    ("conflictos", conflictos), ("copias_consolidadas", duplicados), ("candidatos", limpios),
]:
    balance[nombre] = tabla.groupby("archivo", observed=True).size()
balance = balance.reindex(fuentes["archivo"]).fillna(0).astype(int)
balance["diferencia_recuento"] = balance["filas_cargadas"] - balance.drop(columns="filas_cargadas").sum(axis=1)
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(balance)
display(balance.sum().to_frame("apariciones"))''')
code('''pasos = pd.DataFrame({
    "paso": ["Maestro completo", "Fuera evaluación", "Sin contenido inválido", "Sin frases sueltas", "Etiquetas revisables apartadas", "Sin copias exactas"],
    "filas_restantes": [filas_maestro, filas_analizadas, filas_analizadas - len(retiradas),
        filas_analizadas - len(retiradas) - len(frases), filas_antes_duplicados, len(limpios)],
})
pasos["retiradas_en_paso"] = pasos["filas_restantes"].shift().sub(pasos["filas_restantes"]).fillna(0).astype(int)
display(pasos)
pasos.plot.barh(x="paso", y="filas_restantes", legend=False, color="steelblue", figsize=(10, 4))
plt.xlabel("Apariciones o representantes restantes")
plt.ylabel("")
plt.gca().invert_yaxis()
plt.tight_layout()
plt.show()''')
code('''display(Markdown(
    f"**Conclusión de esta ejecución:** de {filas_maestro:,} apariciones del maestro quedan "
    f"**{len(limpios):,} pasajes distintos candidatos**, tras apartar evaluación, contenido inválido, "
    "frases y conflictos y consolidar copias. "
    f"La consolidación explica {len(duplicados):,} de las filas retiradas de la vista de candidatos. "
    "No hemos aplicado cortes de longitud ni eliminado automáticamente temas o estilos. "
    "Los candidatos conservan avisos pendientes; no equivalen todavía a datos aprobados para entrenar."
))''')
md('''## 11. Exportar una versión nueva
`guardar = False` mantiene la ejecución en vista previa. Al activarlo guardamos:

- `data/cleaned/limpieza_unificada_v001/datos.parquet`: representantes candidatos con texto exacto y metadatos.
- `procedencias.parquet`, en esa misma carpeta: todas las apariciones que representan esos candidatos,
  incluidos sus ancestros y licencias. **Debe acompañar al archivo de candidatos.**
- `data/quarantine/limpieza_unificada_v001/decisiones.parquet`: exclusiones con texto, origen y motivo.
- Balance, escenarios de longitud y apartados por evaluación en la carpeta de informes.

No se sobrescriben versiones existentes. Esta escritura no modifica el maestro, las fuentes,
los checkpoints ni los datos congelados del entrenamiento detenido. No publica datos.''')
code('''if guardar:
    if carpeta_limpios.exists() or carpeta_cuarentena.exists():
        raise FileExistsError("La versión ya existe. Cambia el nombre para conservar el historial.")
    carpeta_limpios.mkdir(parents=True)
    carpeta_cuarentena.mkdir(parents=True)
    carpeta_informe.mkdir(parents=True, exist_ok=True)
    limpios.to_parquet(carpeta_limpios / "datos.parquet", index=False)
    procedencias.to_parquet(carpeta_limpios / "procedencias.parquet", index=False)
    cuarentena.to_parquet(carpeta_cuarentena / "decisiones.parquet", index=False)
    apartados.to_parquet(carpeta_informe / "apartados_evaluacion.parquet", index=False)
    balance.to_csv(carpeta_informe / "balance.csv")
    pasos.to_csv(carpeta_informe / "pasos.csv", index=False)
    impacto_longitud.to_csv(carpeta_informe / "escenarios_longitud.csv", index=False)
    fuentes.to_csv(carpeta_informe / "fuentes.csv", index=False)
    pd.Series(patrones, name="patron").to_csv(carpeta_informe / "reglas_textuales.csv")''')
md('''## 12. Decisiones que dejamos abiertas
Después de revisar este notebook podremos decidir si aplicar algún corte de longitud, cómo resolver
las etiquetas contradictorias y qué fuentes o transformaciones incluir. Revisaremos ejemplos antes
de ampliar reglas y mantendremos el balance por fuente y modelo para ver qué población cambia.

Hasta entonces, la reducción demostrada corresponde a contenido marcado, frases previamente excluidas,
conflictos y copias exactas. **Menos filas no implica automáticamente mejor precisión**: eso requerirá
un experimento posterior comparable, cuando se autorice volver a entrenar.''')
book = nb.v4.new_notebook(cells=cells, metadata=old.metadata)
nb.validate(book)
for cell in book.cells:
    if cell.cell_type == 'code': compile(cell.source, '<cell>', 'exec')
nb.write(book, BOOK)
print(f'Notebook: {len(cells)} celdas, {sum(c.cell_type == "markdown" for c in cells)} Markdown', flush=True)
