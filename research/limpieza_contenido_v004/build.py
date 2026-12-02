"""Readable versioned content-cleaning notebook; default execution is a preview."""
from pathlib import Path
import nbformat as nb
ROOT=Path(__file__).resolve().parents[2]
old=nb.read(ROOT/'reports/datos/eda/por_fuente_20261118/notebook_anterior.ipynb',as_version=4)
BOOK=ROOT/'notebooks/datos/02_limpieza_versionada.ipynb'
cells=[]
def md(s):cells.append(nb.v4.new_markdown_cell(s))
def code(s):cells.append(nb.v4.new_code_cell(s.strip()))
def src(i):return old.cells[i].source
md('''# Limpieza versionada de respuestas

Aplicamos el criterio que acordamos: retirar **vacíos, rechazos explícitos, mensajes del asistente
ajenos al encargo y errores/bloqueos de servicio**. Una respuesta que empieza rechazando el encargo
se retira completa aunque después ofrezca una alternativa. Las frases sueltas se separan según
la decisión previa de no usarlas para entrenar.

Cada retirada conserva archivo, fila, ID, etiqueta, texto y motivo. Los datos originales permanecen
intactos. No reescribimos puntuación, espacios, mayúsculas o estilo de las respuestas conservadas.

**Esta ejecución es una vista previa:** `guardar = False`. Al activarlo, la última sección escribe
una versión nueva por fuente en `data/cleaned/` y sus exclusiones en `data/quarantine/`.
La copia fija del entrenamiento Qwen de tres épocas es independiente y no cambia con este notebook.

Los duplicados entre fuentes, conflictos de etiquetas y permisos se documentan para preparar la
mezcla posterior; la limpieza de contenido no los resuelve ni certifica que todo lo conservado
esté listo para entrenar.''')
md('## 1. Preparación\nUsamos las mismas entradas congeladas que el EDA para poder comparar recuentos.')
code(src(2).replace("data/catalog.csv", "data/interim/catalog.csv").replace('from IPython.display import display','from IPython.display import display, Markdown')+'\n# Mismo motor de expresiones regulares para todas las columnas de texto.\npd.set_option("mode.string_storage", "python")')
code('''version = "limpieza_contenido_v004"
guardar = False
carpeta_inventario = raiz / "reports/datos/limpieza/auditoria_completa_v003"
carpeta_limpios = raiz / "data/cleaned" / version
carpeta_cuarentena = raiz / "data/quarantine" / version
carpeta_informe = raiz / "reports/datos/limpieza" / version

fuentes = pd.read_csv(carpeta_inventario / "fuentes.csv", keep_default_na=False)
fuentes[["archivo", "categoria", "licencia_declarada"]].head()''')
md('''## 2. Partición oficial
Se mantiene FIT/desarrollo/reserva por prompt. Apartamos relaciones conocidas con evaluación
antes de aplicar reglas de contenido. No usamos sus resultados para elegir los filtros.''')
code(src(10))
md('''## 3. Carga de las 116 tablas
Las fuentes tienen formatos distintos. Los nombres se unifican en memoria y cada fila conserva
su origen. Oleg se convierte de formato ancho a una respuesta por fila; las celdas nulas no son
respuestas. En Tells se recuperan etiquetas del mapping local, y en prvsiyan se recuperan ancestros
por `call_id`. Los metadatos completos permanecen en la entrada congelada.''')
code(src(13))
code(src(14))
md('''### Separación de los casos reservados
Esta separación no significa que los textos sean inválidos. Solo evita utilizarlos para revisar
o preparar el entrenamiento. No se equiparan los nombres de prompts externos con los oficiales.''')
code(src(18))
code(src(19))
md('''**Observación.** Las tablas suman 1.498.285 apariciones. Se apartan 18.210 relacionadas con la
evaluación y quedan 1.480.075 para esta limpieza. Se trata de apariciones en archivos, con copias
y versiones; no de generaciones independientes.''')
md('''## 4. Reglas de contenido
Las reglas buscan formas explícitas de rechazo o error, principalmente al comienzo del mensaje.
No se elimina por contener palabras sueltas como `sorry`, `AI` o `error`.

La versión en minúsculas se usa solo para comprobar las reglas. El campo `text` permanece exacto.
La marca `is_refusal` de la fuente es un aviso para revisar, no una razón suficiente para retirar.''')
code(src(37))
code(src(38))
code(src(39))
code('''# Una fila puede tener varios motivos. El texto original no se modifica.
motivos_de_retirada = coincidencias.columns.drop("rechazo_declarado_por_fuente")
datos["motivo_retirada"] = ""
for motivo in motivos_de_retirada:
    datos.loc[coincidencias[motivo], "motivo_retirada"] += motivo + "; "
datos["motivo_retirada"] = datos["motivo_retirada"].str.rstrip("; ")
datos["retirar_por_contenido"] = coincidencias[motivos_de_retirada].any(axis=1)
datos["aviso_rechazo_fuente"] = coincidencias["rechazo_declarado_por_fuente"]
datos[["archivo", "model", "text", "retirar_por_contenido", "motivo_retirada"]].head()''')
md('''### Revisar lo que vamos a retirar
La tabla de motivos cuenta coincidencias, por lo que sus filas no se suman para obtener el número
de respuestas retiradas. Los ejemplos muestran el texto completo, no solo la parte que coincide.''')
code('''display(coincidencias[motivos_de_retirada].sum().rename("apariciones").to_frame())
for motivo in motivos_de_retirada:
    ejemplos = datos.loc[coincidencias[motivo], ["archivo", "model", "text"]].drop_duplicates("text")
    if len(ejemplos):
        display(Markdown("**" + motivo.replace("_", " ") + "**"))
        with pd.option_context("display.max_colwidth", None):
            display(ejemplos.head(2))''')
md('''**Casos que conviene recordar.** Una marca del autor señaló como rechazo el relato válido
«The Postcards». Se conserva si no activa otra regla. Una explicación que comienza con
«HTTP 429 means…» tampoco es por sí misma un error de servicio; la regla exige un formato explícito
como `HTTP 429: ...`. Los rechazos con una alternativa posterior sí se retiran según el criterio acordado.
Las reglas siguen siendo heurísticas y pueden tener falsos positivos u omisiones.''')
md('''## 5. Retirada de contenido inválido
Creamos dos tablas nuevas en memoria: las respuestas retiradas y las que pasan este paso.
Ambas conservan su texto exacto y su procedencia.''')
code('''retiradas = datos.loc[datos["retirar_por_contenido"]].copy()
limpios = datos.loc[~datos["retirar_por_contenido"]].copy()
display(retiradas[["archivo", "fila_origen", "id", "model", "text", "motivo_retirada"]].head())
display(limpios[["archivo", "fila_origen", "id", "model", "text"]].head())''')
code('''display(Markdown(
    f"**Resultado del paso:** se retiran {len(retiradas):,} de {len(datos):,} apariciones "
    f"({100 * len(retiradas) / len(datos):.2f}%). Quedan {len(limpios):,}. "
    "El porcentaje cuenta apariciones, incluidas versiones y copias."
))''')
md('''## 6. Separación de las frases excluidas del entrenamiento
Estas filas no se consideran malas por ser frases: se separan por tu decisión sobre la unidad
que queremos entrenar. Sus artículos completos no se excluyen por esta razón.''')
code('''frases = limpios.loc[limpios["unidad"].eq("Frase")].copy()
frases["motivo_retirada"] = "frase_excluida_del_entrenamiento_por_usuario"
limpios = limpios.loc[~limpios["unidad"].eq("Frase")].copy()
display(frases[["archivo", "article_id", "model", "text", "motivo_retirada"]].head())
display(limpios[["archivo", "id", "model", "text"]].head())''')
code('''display(Markdown(
    f"**Resultado del paso:** se separan {len(frases):,} frases. "
    f"Permanecen {len(limpios):,} apariciones de pasajes. "
    "Las frases que ya hubieran activado una regla de contenido estarían en la tabla anterior, "
    "sin contarse una segunda vez."
))''')
md('''## 7. Revisión de las respuestas conservadas
Comprobamos las señales después de los pasos aplicados y mostramos casos que ayudan a detectar
falsos positivos. Los duplicados y conflictos que permanecen se cuantifican, sin resolverlos por
mayoría ni escoger una versión a partir de la reserva.''')
code('''# Los indicadores ya calculados permiten revisar el resultado sin reescribir el texto.
display(pd.Series({
    "Apariciones conservadas": len(limpios),
    "Textos exactos distintos": limpios["text"].nunique(),
    "Filas conservadas con señal de retirada": limpios["retirar_por_contenido"].sum(),
    "Frases conservadas": limpios["unidad"].eq("Frase").sum(),
    "Repeticiones exactas adicionales": limpios.duplicated("text").sum(),
    "Textos con etiquetas diferentes": limpios.groupby("text")["model"].nunique().gt(1).sum(),
}, name="cantidad").to_frame())

casos_a_conservar = limpios["text"].fillna("").str.contains("The Postcards", regex=False)
casos_a_conservar |= limpios["text"].fillna("").str.startswith("HTTP 429 means")
with pd.option_context("display.max_colwidth", 350):
    display(limpios.loc[casos_a_conservar, ["archivo", "model", "text", "aviso_rechazo_fuente"]].drop_duplicates("text"))''')
md('''## 8. Balance por archivo y motivo
Cada archivo tiene su propio balance. La tabla incluye también las fuentes vacías y distingue
el aislamiento de evaluación, las retiradas por contenido y las frases separadas.''')
code('''balance = resumen_particion.copy()
balance["retiradas_contenido"] = retiradas.groupby("archivo", observed=True).size()
balance["frases_separadas"] = frases.groupby("archivo", observed=True).size()
balance["conservadas"] = limpios.groupby("archivo", observed=True).size()
balance = balance.reindex(fuentes["archivo"]).fillna(0).astype(int)
balance["retiradas_pct"] = (
    100 * balance["retiradas_contenido"] / balance["filas_analizadas"].replace(0, float("nan"))
).round(2)
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(balance)
display(balance.drop(columns="retiradas_pct").sum().to_frame("apariciones"))''')
code('''# Reunimos las exclusiones sin duplicar las frases ya retiradas por contenido.
cuarentena = pd.concat([retiradas, frases], ignore_index=True)
cuarentena[["archivo", "fila_origen", "id", "model", "motivo_retirada", "text"]].head()''')
md('''## 9. Guardar una versión nueva
La escritura está desactivada para que primero puedas revisar el resultado. Al poner
`guardar = True`, se guardan tablas separadas por archivo, exclusiones con motivo y el balance.
El nombre de versión debe ser nuevo: si ya existe alguna carpeta de datos de salida, la escritura
se detiene para evitar sobrescribir resultados.

Las rutas conservan el nombre original y añaden `.parquet`; así no colisionan versiones CSV y Parquet.
Los IDs, grupos de prompt y ancestros se mantienen. Las fuentes con derechos o identidad pendientes
siguen pendientes: este paso no constituye una aprobación para entrenar o publicar.''')
code('''if guardar:
    if carpeta_limpios.exists() or carpeta_cuarentena.exists():
        raise FileExistsError("La versión ya existe. Usa un nombre nuevo para conservar el historial.")
    carpeta_limpios.mkdir(parents=True)
    carpeta_cuarentena.mkdir(parents=True)
    carpeta_informe.mkdir(parents=True, exist_ok=True)

    for archivo, tabla in limpios.groupby("archivo", observed=True):
        destino = carpeta_limpios / (str(archivo) + ".parquet")
        destino.parent.mkdir(parents=True, exist_ok=True)
        tabla.to_parquet(destino, index=False)

    for archivo, tabla in cuarentena.groupby("archivo", observed=True):
        destino = carpeta_cuarentena / (str(archivo) + ".parquet")
        destino.parent.mkdir(parents=True, exist_ok=True)
        tabla.to_parquet(destino, index=False)

    balance.to_csv(carpeta_informe / "balance.csv")
    fuentes.to_csv(carpeta_informe / "fuentes.csv", index=False)
    apartados.to_parquet(carpeta_informe / "apartados_por_evaluacion.parquet", index=False)
    pd.Series(patrones, name="patron").to_csv(carpeta_informe / "reglas_textuales.csv")
    pd.Series({
        "columnas": "finish_reason, finish_reason_norm, finish, stop_reason, request_status",
        "valores": "content_filter, refusal, error, failed",
        "marca_is_refusal": "aviso; no retira por sí sola",
        "frases": "separadas por decisión del usuario",
    }).to_csv(carpeta_informe / "criterios_adicionales.csv")''')
md('''## 10. Observaciones para preparar el entrenamiento
La vista previa conserva 1.451.270 apariciones de pasajes, con 492.685 textos exactos distintos.
Se retiran 8.805 apariciones por contenido y se separan 20.000 frases. No son 1,45 millones de
muestras independientes: hay versiones, pools y copias con solapamientos.

El siguiente notebook podrá elegir fuentes y versiones, tratar duplicados y conflictos, conservar
procedencia y comprobar permisos antes de formar una mezcla. Esas decisiones serán explícitas;
no se aplican de forma oculta en esta limpieza de contenido.

El entrenamiento Qwen autorizado usa su propia copia fija **sin esta limpieza**. Este notebook
no lo modifica ni lanza entrenamientos al ejecutarse.''')
book=nb.v4.new_notebook(cells=cells,metadata=old.metadata)
nb.validate(book);nb.write(book,BOOK)
print('Cleaning notebook built:',len(cells),'cells; guardar=False')
