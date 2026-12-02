"""Preparar el tercer notebook y su enlace ligero con la limpieza, sin entrenar."""
from pathlib import Path
import gc
import hashlib
import json
import pandas as pd
import pyarrow.parquet as pq
import nbformat as nb
from nbclient import NotebookClient
import IPython.display

ROOT = Path(__file__).resolve().parents[1]
BOOK2 = ROOT / 'notebooks/datos/02_limpieza_versionada.ipynb'
BOOK3 = ROOT / 'notebooks/datos/03_preparacion_entrenamiento.ipynb'
INPUT = ROOT / 'data/derived/preparacion_entrenamiento_v001'
REPORT = ROOT / 'reports/datos/limpieza/preparacion_entrenamiento_v001.json'
before = BOOK2.read_bytes()
second = nb.read(BOOK2, as_version=4)

# La tabla enlaza una versión concreta del segundo notebook; no reutilizar otra política.
if (INPUT / 'decisiones_limpieza.parquet').exists():
    attrs = json.loads(pq.read_metadata(INPUT / 'decisiones_limpieza.parquet').metadata[b'PANDAS_ATTRS'])
    if attrs['source_notebook_sha256'] != hashlib.sha256(before).hexdigest():
        raise RuntimeError('Las decisiones corresponden a otra versión del segundo notebook; preparar una nueva versión.')

# Materializar únicamente decisiones: el maestro conserva textos y metadatos completos.
if not (INPUT / 'decisiones_limpieza.parquet').exists():
    IPython.display.display = lambda *args, **kwargs: None
    scope = {}
    for i, cell in enumerate(second.cells):
        if cell.cell_type == 'code':
            exec(compile(cell.source, f'<limpieza celda {i}>', 'exec'), scope)
            if 'balance_modelos = ' in cell.source:
                break
    parts = []
    for state, key in [('candidato', 'limpios'), ('duplicado', 'duplicados'),
                       ('contenido_invalido', 'retiradas'), ('frase', 'frases'),
                       ('etiqueta_pendiente', 'etiquetas_pendientes'),
                       ('conflicto', 'conflictos'), ('evaluacion', 'apartados')]:
        frame = scope[key]
        part = frame[['id_registro']].copy()
        part['estado_limpieza'] = state
        part['motivo_limpieza'] = frame['motivo_retirada'] if 'motivo_retirada' in frame else state
        parts.append(part)
    decisions = pd.concat(parts, ignore_index=True).sort_values('id_registro').reset_index(drop=True)
    master = pd.read_parquet(ROOT / 'data/derived/unificado_v001/datos.parquet', columns=['id_registro', 'text'])
    representatives = scope['limpios'].set_index('text')['id_registro']
    # También enlazar copias apartadas antes de deduplicar: nunca ocultar sus avisos.
    master['id_representante'] = master['text'].map(representatives).astype('Int64')
    decisions = decisions.merge(master[['id_registro', 'id_representante']], on='id_registro', validate='one_to_one')
    expected = json.loads((ROOT / 'reports/datos/limpieza/limpieza_unificada_v001/preview_check.json').read_text())
    if len(decisions) != expected['master_rows'] or decisions.id_registro.nunique() != len(decisions):
        raise RuntimeError('Las decisiones no cubren cada aparición una sola vez.')
    if decisions.estado_limpieza.eq('candidato').sum() != expected['candidates']:
        raise RuntimeError('El recuento no coincide con la limpieza auditada.')
    decisions.attrs = {'source_notebook': str(BOOK2.relative_to(ROOT)),
                       'source_notebook_sha256': hashlib.sha256(before).hexdigest(),
                       'master': 'data/derived/unificado_v001/datos.parquet',
                       'note': 'Decisiones de la vista previa, sin aplicar avisos ni filtros de longitud.'}
    INPUT.mkdir(parents=True, exist_ok=True)
    decisions.to_parquet(INPUT / 'decisiones_limpieza.parquet', index=False)
    del scope, parts, part, frame, master, representatives, decisions
    gc.collect()

cells = []
def md(text): cells.append(nb.v4.new_markdown_cell(text.strip()))
def code(text): cells.append(nb.v4.new_code_cell(text.strip()))

md('''# Preparación de la mezcla de entrenamiento

Este tercer notebook toma las decisiones del notebook de limpieza y prepara una **propuesta revisable**
de datos. Conserva las particiones históricas y muestra cuánto aporta cada grupo y modelo.

Seguimos este recorrido: decisiones y procedencia → originales FIT → transformaciones y avisos →
selección propuesta → distribución → comprobaciones → exportación opcional.

**No se entrena ningún modelo.** El entrenamiento Qwen sigue detenido. Tampoco cambiamos el EDA ni
el notebook de limpieza. La ejecución guardada usa `guardar = False`.

La limpieza dejó **492.124 textos distintos candidatos**. Algunos contienen fragmentos, trazas de
razonamiento o identidades pendientes. Por tanto, *candidato* no significa *dato aprobado*. Este
notebook no sustituye la revisión de contenido y licencias ni demuestra una mejora del modelo.''')
md('''## 1. Preparación y entradas
Usamos el maestro inmutable y **una tabla ligera de decisiones**, sin guardar otra copia de todos
los textos. La tabla se generó reproduciendo en memoria los pasos del segundo notebook, sin modificarlo.

`id_registro` identifica una aparición dentro de esta versión del maestro. `id_representante` enlaza
las copias de un mismo texto exacto con el candidato elegido. También enlazamos las apariciones
apartadas antes de deduplicar, si existe un candidato con el mismo texto, para no perder sus avisos.
No confundimos estos números con IDs originales ni con grupos de prompt.''')
code('''from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
from IPython.display import display, Markdown

raiz = Path.cwd().resolve()
while not (raiz / "data/interim/catalog.csv").is_file():
    if raiz == raiz.parent:
        raise FileNotFoundError("Abre el notebook desde el proyecto name-that-llm.")
    raiz = raiz.parent

pd.set_option("display.max_colwidth", 100)
pd.set_option("mode.string_storage", "python")
plt.rcParams["figure.figsize"] = (10, 5)
guardar = False
incluir_transformaciones = False
apartar_identidad_por_revisar = False
carpeta_salida = raiz / "data/derived/mezcla_propuesta_v001"''')
code('''decisiones = pd.read_parquet(raiz / "data/derived/preparacion_entrenamiento_v001/decisiones_limpieza.parquet")
decisiones[["id_registro", "estado_limpieza", "motivo_limpieza", "id_representante"]].head()''')
code('''columnas = [
    "id_registro", "id", "text", "model", "archivo", "fila_origen", "categoria", "dataset_inventario",
    "ruta_snapshot", "licencia_inventario", "source_license", "prompt_id", "source_prompt_group",
    "source_prompt_group_a", "source_prompt_group_b", "source_prompt_id", "source_id", "source_id_a",
    "source_id_b", "article_id", "label_status", "source_label_status", "identity_status",
    "identity_limitation", "served_status", "finish_reason", "finish_reason_norm", "finish", "stop_reason",
]
maestro = pd.read_parquet(raiz / "data/derived/unificado_v001/datos.parquet", columns=columnas, dtype_backend="pyarrow")
maestro["text"] = maestro["text"].astype("string[python]")
maestro["model"] = maestro["model"].astype("string[python]")
maestro = maestro.merge(decisiones, on="id_registro", how="left", validate="one_to_one")
maestro[["id_registro", "model", "estado_limpieza", "text"]].head()''')
code('''candidatos = maestro.loc[maestro["estado_limpieza"].eq("candidato")].copy()
procedencias = maestro.loc[maestro["id_representante"].notna()].copy()
procedencias["id_representante"] = procedencias["id_representante"].astype("int64")
display(decisiones["estado_limpieza"].value_counts().rename("apariciones").to_frame())
display(Markdown(
    f"**Entrada:** {len(candidatos):,} candidatos y {len(procedencias):,} apariciones enlazadas. "
    "Todas las columnas adicionales siguen en el maestro; aquí cargamos las necesarias para esta revisión."
))
candidatos[["id_registro", "id", "model", "archivo", "text"]].head()''')
md('''## 2. Mantener FIT, desarrollo y reserva
Reutilizamos la partición de `augmentation_effect_v1`. Los originales de desarrollo y reserva se
recuperan íntegros de la captura oficial y no se someten a la limpieza de entrenamiento.
Solo mostramos sus recuentos; no inspeccionamos sus respuestas ni usamos sus métricas para seleccionar datos.

La columna `es_original_fit` se comprueba contra el archivo oficial y los IDs FIT. Una copia del
original en una carpeta derivada sigue siendo el mismo original, no una muestra artificial nueva.''')
code('''catalogo_particiones = pd.read_csv(raiz / "data/splits/catalog.csv")
carpeta_particion = raiz / catalogo_particiones.loc[
    catalogo_particiones["campaign"].eq("augmentation_effect_v1"), "folder"
].iloc[0]
ids_fit = pd.read_csv(carpeta_particion / "fit_ids.csv", dtype=str)
ids_dev = pd.read_csv(carpeta_particion / "dev_ids.csv", dtype=str)
ids_reserva = pd.read_csv(carpeta_particion / "holdout_ids.csv", dtype=str)
fuentes = pd.read_csv(raiz / "data/derived/unificado_v001/fuentes.csv", keep_default_na=False)
ruta_original = raiz / fuentes.loc[fuentes["categoria"].eq("Original"), "ruta_lectura"].iloc[0]
originales = pd.read_csv(ruta_original, dtype=str, keep_default_na=False)
modelos = originales["model"].unique().tolist()
desarrollo = originales.loc[originales["id"].isin(ids_dev["id"])].copy()
reserva = originales.loc[originales["id"].isin(ids_reserva["id"])].copy()
candidatos["es_original_fit"] = candidatos["categoria"].eq("Original") & candidatos["id"].isin(ids_fit["id"])

display(pd.DataFrame({"filas": [len(ids_fit), len(desarrollo), len(reserva)]}, index=["FIT oficial", "Desarrollo", "Reserva"]))
candidatos.loc[candidatos["es_original_fit"], ["id_registro", "id", "model", "text"]].head()''')
md('''## 3. Corregir la identificación de transformaciones
La auditoría de Claude detectó que el segundo notebook marcaba como transformación cualquier ruta
con `splice_originals`, incluyendo `fit_originals.parquet`, una copia intacta de los **1.727 originales FIT**.
El aviso anterior no había eliminado datos.

Aquí identificamos los archivos que contienen mezclas, permutaciones u omisiones, excluyendo la copia
`fit_originals.parquet`. Un texto oficial FIT se mantiene como original aunque también aparezca en
alguna transformación que haya producido exactamente el mismo texto.

Este cálculo corrige la selección del tercer notebook. El segundo se conserva tal como fue auditado.''')
code('''rutas = procedencias["archivo"].astype("string[python]")
procedencias["transformacion_artificial"] = (
    rutas.str.contains("/splice_originals_v001/", regex=False)
    & rutas.str.endswith(("/synthetic_splices.parquet", "/preview_20.csv"))
) | rutas.str.contains("/word_perturbations_v001/", regex=False) | rutas.str.contains("/sentence_perturbations_v001/", regex=False)

transformaciones = procedencias.groupby("id_representante")["transformacion_artificial"].any()
candidatos["es_transformacion"] = candidatos["id_registro"].map(transformaciones).fillna(False)
candidatos.loc[candidatos["es_original_fit"], "es_transformacion"] = False
candidatos["grupo"] = "Pasajes adicionales"
candidatos.loc[candidatos["es_transformacion"], "grupo"] = "Transformaciones artificiales"
candidatos.loc[candidatos["es_original_fit"], "grupo"] = "Originales FIT"
display(candidatos["grupo"].value_counts().rename("textos").to_frame())
candidatos[["id_registro", "grupo", "model", "text"]].head()''')
code('''display(Markdown(
    f"**Resultado:** {candidatos['es_original_fit'].sum():,} originales FIT y "
    f"{candidatos['es_transformacion'].sum():,} candidatos con procedencia artificial. "
    f"Originales marcados incorrectamente como transformación: "
    f"{(candidatos['es_original_fit'] & candidatos['es_transformacion']).sum():,}."
))''')
md('''## 4. Reunir avisos de todas las procedencias
No basta con revisar la fila representante: puede proceder de un pool que no contiene la licencia
o la advertencia original. Reunimos avisos de todas las apariciones exactas enlazadas.

- **Permisos pendientes conocidos:** textos que aparecen en las fuentes de enaimaan u Oleg, cuya
  revisión seguía pendiente. No es una certificación jurídica de los demás datasets.
- **Identidad por revisar:** marcas explícitas de identidad experimental, ambigua o no verificada,
  y archivos dedicados a muestras no verificadas o bloqueadas. La marca no demuestra autoría incorrecta.
- **Contenido discrepante:** otra aparición idéntica fue apartada por una regla de contenido.
- **Posible truncamiento:** finalización por longitud; es un aviso, no una prueba de texto incompleto.

La ausencia de avisos no equivale a tener todos los permisos o una identidad verificada. No se
excluyen automáticamente datasets públicos solo por haber usado un proxy.''')
code('''procedencias["permisos_pendientes"] = rutas.str.contains(r"enaimaan__|olegzholobov__", regex=True, na=False)
procedencias["identidad_por_revisar"] = rutas.str.contains(r"gemini37_unverified|blocked_model_review_pool", regex=True, na=False)
for columna in ["label_status", "source_label_status", "identity_status", "identity_limitation", "served_status"]:
    marcas = procedencias[columna].fillna("").astype("string[python]").str.lower()
    procedencias["identidad_por_revisar"] |= marcas.str.contains(
        r"unverified|unconfirmed|ambiguous|uncertain|surrogate|experimental|sustitut", regex=True, na=False
    )
procedencias["contenido_discrepante"] = procedencias["estado_limpieza"].eq("contenido_invalido")
procedencias["posible_truncamiento"] = False
for columna in ["finish_reason", "finish_reason_norm", "finish", "stop_reason"]:
    procedencias["posible_truncamiento"] |= procedencias[columna].fillna("").str.lower().isin(["length", "max_tokens", "max_output_tokens"])

columnas_avisos = ["permisos_pendientes", "identidad_por_revisar", "contenido_discrepante", "posible_truncamiento"]
avisos = procedencias.groupby("id_representante")[columnas_avisos].any()
for columna in columnas_avisos:
    candidatos[columna] = candidatos["id_registro"].map(avisos[columna]).fillna(False)
display(candidatos[columnas_avisos].sum().rename("textos_con_aviso").to_frame())
candidatos.loc[candidatos[columnas_avisos].any(axis=1), ["id_registro", "model"] + columnas_avisos].head()''')
md('''### Interpretar los solapamientos
Un texto puede tener varios avisos. Mostramos tanto la unión como los recuentos individuales para
no sumar dos veces el mismo candidato. Los ejemplos ayudan a revisar si una marca de identidad
se aplicó a todo un pool o si corresponde a una generación concreta.''')
code('''candidatos["tiene_aviso"] = candidatos[columnas_avisos].any(axis=1)
display(candidatos.groupby("grupo")[columnas_avisos + ["tiene_aviso"]].sum())
with pd.option_context("display.max_colwidth", 250):
    display(procedencias.loc[procedencias["identidad_por_revisar"], [
        "id_representante", "archivo", "model", "label_status", "identity_status", "identity_limitation"
    ]].head(8))''')
md('''## 5. Una propuesta inicial de selección
Para una primera mezcla de pasajes completos, esta vista propone mantener los originales FIT y
apartar las transformaciones (`incluir_transformaciones = False`) y los avisos de permisos pendientes
conocidos o contenido discrepante. Son **decisiones visibles de esta propuesta**, no conclusiones de
rendimiento. Las filas apartadas se conservan y pueden revisarse.

Las marcas de identidad se muestran, pero no se usan para apartar automáticamente: una etiqueta
como `experimental_publisher_asserted_model` puede describir la prudencia del agregador, no un error
de autoría. `apartar_identidad_por_revisar = True` permite estudiar esa opción más restrictiva.
Mostramos su impacto antes de elegirla. El posible truncamiento tampoco elimina por sí solo.
No añadimos cortes de
longitud, filtros temáticos ni correcciones de texto. Los fragmentos cortos que detectó la auditoría
seguirán pendientes de una decisión de limpieza; preparar una tabla no los vuelve válidos.

Esta selección no certifica las licencias de las filas restantes. Antes de entrenar habrá que resolver
la procedencia de los datasets elegidos y revisar los casos señalados por la auditoría.''')
code('''candidatos["motivo_apartado"] = ""
if not incluir_transformaciones:
    candidatos.loc[candidatos["es_transformacion"], "motivo_apartado"] += "transformacion_artificial; "
for columna in ["permisos_pendientes", "contenido_discrepante"]:
    candidatos.loc[candidatos[columna], "motivo_apartado"] += columna + "; "
if apartar_identidad_por_revisar:
    candidatos.loc[candidatos["identidad_por_revisar"], "motivo_apartado"] += "identidad_por_revisar; "

# Los originales oficiales FIT siguen como referencia; los avisos de sus copias no los sustituyen.
candidatos.loc[candidatos["es_original_fit"], "motivo_apartado"] = ""
candidatos["motivo_apartado"] = candidatos["motivo_apartado"].str.rstrip("; ")
fit_propuesto = candidatos.loc[candidatos["motivo_apartado"].eq("")].copy()
pendientes = candidatos.loc[candidatos["motivo_apartado"].ne("")].copy()
display(fit_propuesto[["id_registro", "id", "grupo", "model", "text"]].head())
pendientes[["id_registro", "model", "motivo_apartado", "text"]].head()''')
code('''display(Markdown(
    f"**Propuesta:** {len(fit_propuesto):,} textos en FIT, de los cuales "
    f"{fit_propuesto['es_original_fit'].sum():,} son originales y "
    f"{(~fit_propuesto['es_original_fit']).sum():,} adicionales. "
    f"Quedan {len(pendientes):,} candidatos apartados de esta propuesta. "
    "No hemos borrado ninguna muestra del maestro ni iniciado un entrenamiento."
))
display(pendientes["motivo_apartado"].value_counts().rename("textos").to_frame())''')
md('''### Comparar la opción más restrictiva
La fila de identidad muestra cuántos textos quedarían si activáramos el filtro general de identidad.
No lo tratamos como un indicador de calidad demostrado. Puede apartar textos que también tienen otra
procedencia válida y perjudicar la cobertura de algún modelo.''')
code('''sin_transformaciones = ~candidatos["es_transformacion"]
sin_pendientes_conocidos = sin_transformaciones & ~candidatos["permisos_pendientes"] & ~candidatos["contenido_discrepante"]
sin_pendientes_conocidos |= candidatos["es_original_fit"]
identidad_restrictiva = sin_pendientes_conocidos & (~candidatos["identidad_por_revisar"] | candidatos["es_original_fit"])
display(pd.Series({
    "Todos los candidatos": len(candidatos),
    "Sin transformaciones artificiales": int(sin_transformaciones.sum()),
    "Además, sin pendientes conocidos de permisos o contenido": int(sin_pendientes_conocidos.sum()),
    "Además, apartando cualquier aviso de identidad": int(identidad_restrictiva.sum()),
    "Propuesta con la configuración actual": len(fit_propuesto),
}, name="textos").to_frame())''')

md('''## 6. Distribución por modelo y grupo
Comparamos los 492.124 candidatos con la propuesta. Los recuentos describen esta selección, no
rendimiento ni identidad verificada. No forzamos equilibrio mediante duplicación o eliminación de
filas: mantenemos la distribución natural y mostramos dónde hay diferencias.''')
code('''distribucion = pd.DataFrame({
    "candidatos": candidatos.groupby("model").size(),
    "originales_FIT": fit_propuesto.loc[fit_propuesto["es_original_fit"]].groupby("model").size(),
    "adicionales_propuestos": fit_propuesto.loc[~fit_propuesto["es_original_fit"]].groupby("model").size(),
    "total_propuesto": fit_propuesto.groupby("model").size(),
}).reindex(modelos).fillna(0).astype(int)
distribucion["porcentaje_propuesto"] = (100 * distribucion["total_propuesto"] / len(fit_propuesto)).round(2)
display(distribucion)
distribucion[["originales_FIT", "adicionales_propuestos"]].plot.bar(stacked=True, figsize=(12, 5))
plt.ylabel("Textos distintos")
plt.xlabel("Modelo declarado")
plt.title("Composición de la propuesta por modelo")
plt.xticks(rotation=60, ha="right")
plt.tight_layout()
plt.show()''')
md('''### Distribución por fuente sin perder las copias
Un texto puede estar documentado en varios datasets. Contamos una vez dentro de cada fuente y
mostramos cuánto de ella aparece en la propuesta. **No se suman las filas de esta tabla**, porque
las fuentes se solapan. La procedencia del representante no sustituye a las demás.''')
code('''cobertura = procedencias[["dataset_inventario", "id_representante"]].drop_duplicates()
cobertura["en_propuesta"] = cobertura["id_representante"].isin(fit_propuesto["id_registro"])
cobertura_fuentes = cobertura.groupby("dataset_inventario").agg(
    candidatos_documentados=("id_representante", "size"),
    textos_en_propuesta=("en_propuesta", "sum"),
)
with pd.option_context("display.max_rows", None, "display.max_colwidth", None):
    display(cobertura_fuentes)''')
md('''## 7. Comprobar la propuesta antes de guardarla
Revisamos unicidad, etiquetas, balance y relaciones conocidas con evaluación. La comprobación de
ancestros usa **todas las procedencias** de los textos propuestos. No cerramos la genealogía completa
ni buscamos paráfrasis: esos límites siguen pendientes y no se ocultan detrás de un resultado positivo.

También comprobamos que los 1.727 originales FIT permanezcan con el mismo texto y etiqueta, y que
ninguno quede marcado como transformación. No ejecutamos inferencia sobre desarrollo o reserva.''')
code('''procedencias_fit = procedencias.loc[procedencias["id_representante"].isin(fit_propuesto["id_registro"])].copy()
ids_reservados = set(ids_dev["id"]) | set(ids_reserva["id"])
grupos_reservados = set(ids_dev["prompt_id"]) | set(ids_reserva["prompt_id"])
relacion_reservada = procedencias_fit["id"].isin(ids_reservados)
for columna in ["source_id", "source_id_a", "source_id_b", "article_id"]:
    relacion_reservada |= procedencias_fit[columna].isin(ids_reservados)
for columna in ["source_prompt_group", "source_prompt_group_a", "source_prompt_group_b", "source_prompt_id"]:
    relacion_reservada |= procedencias_fit[columna].isin(grupos_reservados)

originales_fit = originales.loc[originales["id"].isin(ids_fit["id"]), ["id", "text", "model"]].sort_values("id").reset_index(drop=True)
originales_propuestos = fit_propuesto.loc[fit_propuesto["es_original_fit"], ["id", "text", "model"]].sort_values("id").reset_index(drop=True)
originales_identicos = originales_fit.astype("string[python]").equals(originales_propuestos.astype("string[python]"))
comprobaciones = pd.Series({
    "Cada aparición del maestro tiene una decisión": maestro["estado_limpieza"].notna().all(),
    "Se recuperan los 492.124 candidatos": len(candidatos) == 492124,
    "Propuesta y apartados cubren los candidatos": len(fit_propuesto) + len(pendientes) == len(candidatos),
    "IDs de registro únicos": not fit_propuesto["id_registro"].duplicated().any(),
    "Textos exactos únicos": not fit_propuesto["text"].duplicated().any(),
    "Están las 18 clases": set(fit_propuesto["model"]) == set(modelos),
    "Originales FIT íntegros": originales_identicos,
    "Ningún original marcado como transformación": not (candidatos["es_original_fit"] & candidatos["es_transformacion"]).any(),
    "Sin ancestros reservados conocidos": not relacion_reservada.any(),
    "Sin textos exactos de desarrollo o reserva": not fit_propuesto["text"].isin(pd.concat([desarrollo["text"], reserva["text"]])).any(),
    "La propuesta no incluye apariciones apartadas por evaluación": not procedencias_fit["estado_limpieza"].eq("evaluacion").any(),
}, name="correcto")
display(comprobaciones.to_frame())''')
code('''display(Markdown(
    f"**Resultado:** {int(comprobaciones.sum())} de {len(comprobaciones)} comprobaciones pasan. "
    "Esto verifica balances y relaciones conocidas; no demuestra calidad semántica, permisos completos "
    "ni ausencia de toda contaminación posible. La selección continúa siendo una propuesta."
))''')
md('''## 8. Guardar, si queremos conservar esta propuesta
La escritura está desactivada. Si se activa, se crea una carpeta nueva y se guardan la propuesta FIT,
los originales de desarrollo/reserva y **las decisiones de selección**. El maestro y la tabla de
limpieza siguen siendo necesarios para recuperar todos los metadatos de procedencia.

La exportación no inicia entrenamiento ni tokenización y no publica datos. Para entrenar posteriormente,
se deberán conservar los grupos y ancestros documentados y resolver las revisiones pendientes.
No se sobrescribe una versión existente.''')
code('''if guardar:
    if not comprobaciones.all():
        raise ValueError("Hay comprobaciones pendientes; revisa la tabla antes de exportar.")
    if carpeta_salida.exists():
        raise FileExistsError("La propuesta ya existe. Usa una versión nueva.")
    carpeta_salida.mkdir(parents=True)
    fit_propuesto.to_parquet(carpeta_salida / "fit_candidatos.parquet", index=False)
    desarrollo.to_parquet(carpeta_salida / "dev_original.parquet", index=False)
    reserva.to_parquet(carpeta_salida / "reserva_original.parquet", index=False)
    candidatos[["id_registro", "grupo", "motivo_apartado"] + columnas_avisos].to_parquet(
        carpeta_salida / "seleccion.parquet", index=False
    )
    distribucion.to_csv(carpeta_salida / "distribucion_modelos.csv")''')
md('''## 9. Qué queda por decidir
Tenemos una mezcla propuesta, su distribución y una lista trazable de candidatos apartados.
Antes de volver a entrenar habrá que revisar las fuentes admitidas, los fragmentos y trazas que siguen
entre los pasajes y la forma de combinar originales con externos. No suponemos que más datos ni que
un reparto más uniforme mejoren necesariamente la clasificación.

Los datos de evaluación conservan su partición histórica. La receta de entrenamiento, el modelo y
el presupuesto se decidirán después; ejecutar este notebook no reanuda la campaña anterior.''')
book = nb.v4.new_notebook(cells=cells, metadata=second.metadata)
nb.validate(book)
for cell in book.cells:
    if cell.cell_type == 'code': compile(cell.source, '<third notebook>', 'exec')
nb.write(book, BOOK3)

# Ejecutar con una comprobación temporal que no forma parte del notebook entregado.
n_cells = len(book.cells)
book.cells.append(nb.v4.new_code_cell('''import json
if not comprobaciones.all():
    raise RuntimeError("Comprobaciones fallidas: " + str(comprobaciones.loc[~comprobaciones].index.tolist()))
resumen_ejecucion = {
    "passed": bool(comprobaciones.all()), "candidates": len(candidatos), "proposed_fit": len(fit_propuesto),
    "official_fit": int(fit_propuesto["es_original_fit"].sum()), "additional_proposed": int((~fit_propuesto["es_original_fit"]).sum()),
    "pending_candidates": len(pendientes), "dev": len(desarrollo), "holdout": len(reserva),
    "transformations": int(candidatos["es_transformacion"].sum()),
    "originals_wrongly_marked": int((candidatos["es_original_fit"] & candidatos["es_transformacion"]).sum()),
    "warning_counts": {c: int(candidatos[c].sum()) for c in columnas_avisos},
    "linked_appearances": len(procedencias), "exports_written": bool(guardar),
    "identity_filter_applied": bool(apartar_identidad_por_revisar),
    "classes": int(fit_propuesto["model"].nunique()),
    "distribution": distribucion.reset_index().to_dict(orient="records"),
    "checks": {str(k): bool(v) for k, v in comprobaciones.items()},
}
(raiz / "reports/datos/limpieza/preparacion_entrenamiento_v001.json").write_text(json.dumps(resumen_ejecucion, indent=2, ensure_ascii=False) + "\\n")
'''))
try:
    NotebookClient(book, timeout=1200, kernel_name='ml', resources={'metadata': {'path': str(ROOT)}}).execute()
finally:
    book.cells = book.cells[:n_cells]
    nb.write(book, BOOK3)
if BOOK2.read_bytes() != before:
    raise RuntimeError('El segundo notebook cambió durante el proceso; revisar.')
record = json.loads(REPORT.read_text())
record.update(second_notebook_unchanged=True, second_notebook_sha256=hashlib.sha256(before).hexdigest(),
              notebook_cells=n_cells, markdown_cells=sum(c.cell_type == 'markdown' for c in book.cells))
REPORT.write_text(json.dumps(record, indent=2, ensure_ascii=False)+'\n')
print(json.dumps({k:v for k,v in record.items() if k not in ['distribution','checks']}, indent=2, ensure_ascii=False), flush=True)
