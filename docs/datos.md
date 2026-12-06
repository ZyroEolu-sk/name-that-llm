# Datos del proyecto

Las rutas de esta guía parten de la carpeta local `data/`. Los catálogos, las particiones por ID y los corpus preparados requieren esa copia. El [análisis del paquete de 44.447 pasajes](../notebooks/analisis/seleccion_del_corpus_final.ipynb) permite revisar la selección y sus resultados guardados. Organizamos los archivos en `raw/`, `interim/` y `processed/`.

- `raw/competition/`: archivos oficiales intactos.
- `raw/external/`: descargas externas y versiones de origen.
- En `raw/generated/batches/` guardamos cada lote con sus entradas y respuestas. `registry/` reúne los prompts compartidos y los registros conjuntos, `operations/` las políticas y revisiones, y `releases/` los paquetes distribuidos. Estas tres carpetas también están dentro de `raw/generated/`.
- `interim/unified.parquet`: maestro con 1.498.285 apariciones y su procedencia.
- `interim/sources.csv`: inventario de las 116 entradas, con rutas de lectura actuales.
- `interim/decisions.csv` y `.parquet`: decisiones por aparición, representante y selección final.
- `interim/splits/`: particiones históricas, sin nuevos cortes.
- `interim/history/`: entradas y resultados históricos conservados. El catálogo apunta directamente a los ocho archivos de las cuatro campañas en `outputs/` y a las alternativas de v006 en `raw/external/`. Estas entradas se conservan como evidencia histórica.
- El inventario de fuentes y archivos está en `interim/catalog.csv` e `interim/catalog_files.csv`, con sus manifiestos en `interim/catalog_manifests/`.
- La plantilla de envío del concurso se encuentra en `raw/competition/sample_submission.parquet`.
- Conservamos el catálogo histórico en `interim/history/historical_catalog_v001/all_data.csv`. Si lo reconstruimos en la copia local con `python -m tools.build_dataset`, la salida predeterminada se escribe en `interim/all_data.csv`.
- `processed/train.csv` y `.parquet`: 298.053 textos de la propuesta seleccionada, incluidos 1.727 originales de entrenamiento. Conserva `id_registro`, `text`, `model` y `grupo`, y los metadatos de prompt descritos debajo.
- `processed/validation.csv` y `.parquet` contienen los 432 originales de validación.
- `processed/test.csv` y `.parquet` contienen los 540 originales de test.

Guardamos la asignación de las 2.699 respuestas oficiales en el archivo local `interim/splits/prompt_71e859dab463/filas_oficiales.parquet`. Su columna `particion` contiene `train`, `validation` o `test`. Junto al Parquet, `train_ids.csv`, `validation_ids.csv` y `test_ids.csv` fijan la pertenencia por ID y prompt. Los cuadernos del modelo definitivo filtran directamente esa columna. El archivo `processed/train.parquet` contiene el entrenamiento ampliado. Su campo `grupo` describe la procedencia y conserva la categoría histórica `Originales FIT`. El test interno de 540 respuestas procede de `raw/competition/train.csv`.

El lanzador histórico presenta los nombres antiguos de los archivos de IDs. Los nombres antiguos de evaluación en `processed/` siguen siendo enlaces de compatibilidad. La huella `partition_sha256` identifica el reparto de los protocolos históricos de origen.

El CSV y el Parquet son dos representaciones de las mismas filas. El cuaderno 03 selecciona, comprueba y exporta la mezcla inicial.
La escritura reutiliza los nombres fijos; el archivo temporal se sustituye al terminar, sin backups automáticos.
Las fuentes originales no se limpian en sitio. Los informes y parámetros nuevos permanecen en notebooks.

Los cuadernos de análisis y baselines leen los originales de `raw/competition/`. Las campañas y herramientas que usan nombres antiguos de archivos o carpetas en la raíz de `data/` se ejecutan con la [vista de datos histórica](notebooks/archivo.md#recuperación).

La propuesta aún contiene casos pendientes de revisión de calidad e identidad. Los avisos genéricos de
identidad no se usan como filtro por defecto. Se apartan las transformaciones artificiales y los permisos
pendientes conocidos de enaimaan/Oleg; esto no certifica los derechos de todos los textos restantes.
El entrenamiento Qwen está detenido y ejecutar la preparación no lo reanuda.

## Entrenamiento definitivo

El cuaderno 04 parte de los 298.053 registros de la mezcla inicial. Excluye los textos ya presentes en el paquete de 44.447 pasajes y selecciona 65.664 pasajes adicionales. El 05 reúne ambas entregas, conserva los 1.727 originales de entrenamiento y selecciona pasajes de 36 a 274 palabras hasta alcanzar la misma cuota en los 18 modelos. [04 · Selección de pasajes nuevos](../notebooks/datos/04_pasajes_nuevos_para_qwen32b.ipynb) · [05 · Datos del entrenamiento definitivo](../notebooks/datos/05_datos_del_entrenamiento_definitivo.ipynb)

Para repetir el 05 se necesita el paquete local `outputs/qwen32b_v1/entrenamiento_32b_tres_corpus.zip` (ruta desde la raíz del proyecto), junto con `processed/train_nuevo_32b/train.parquet`, la tabla unificada y los archivos de entrenamiento, validación y test que enumera el cuaderno. La salida se guarda en `processed/entrenamiento_definitivo/train.csv` y `processed/entrenamiento_definitivo/train.parquet`. Cada archivo contiene los mismos **81.864 pasajes, 4.548 por modelo**. El [Parquet equilibrado](../data/processed/entrenamiento_definitivo/train.parquet) está incluido en el repositorio. El notebook 13 lo carga para preparar el ajuste. Los resultados históricos de la entrega proceden de una ejecución con 44.447 pasajes.

## Preparaciones de referencia

El maestro de referencia conserva 1.498.285 apariciones y la propuesta preparada en `processed/train.parquet` contiene 298.053 registros. Cada resultado se remite a su protocolo. Por ejemplo, el modelo propio v1 documenta 16.701 externos admitidos para entrenamiento, y el ensayo de aumento de datos evaluado en test fija sus entradas por huella. Su auditoría se conserva en la copia local del proyecto, en `outputs/augmentation_effect_v1/final_audit.json`. [Cobertura del modelo propio](../reports/experimentos/modelo_propio_v1/cobertura_externa.csv) · [Evidencia del borrador archivado de Qwen3-32B](../paper/archivo/qwen3_32b_2026-12-02/README.md)

Conservamos aparte la integración provisional del 24 de noviembre. Su maestro y su tabla de decisiones tienen 1.531.826 apariciones. Su entrenamiento conserva los textos, modelos y grupos de todos los IDs de la propuesta vigente y añade 1.745 pasajes: 413 de `abdullah1afify/ntl-generations`, 452 de `crtproduction/name-that-llm-open-pool` y 880 de `lucasboesen/ntl-free-proxy-generations`. Archivamos los cinco archivos tal como se escribieron. La preparación vigente y las particiones oficiales conservan sus propios archivos. Las huellas SHA-256 están en el archivo local `interim/history/integracion_kaggle_20261124/SHA256SUMS`.

Para reproducir las evaluaciones se usan las entradas indicadas en cada campaña. El bloque de integración 0,721 del cuaderno 03 prepara una ampliación con cinco fuentes y, con `guardar = True`, puede sustituir el maestro y el entrenamiento al terminar. [Cuaderno de preparación](../notebooks/datos/03_preparacion_de_la_mezcla_de_entrenamiento.ipynb)

Los cuadernos públicos 0,721 declaran además el dataset de prvsiyan. La copia local de la versión 13 (ID 22012644) contiene 15 archivos en un ZIP de 31.131.899 bytes. Se verificaron los CRC de los miembros y la huella SHA-256 del ZIP es `c2d5f6fc1ff7ff4f81e3f556ea0dab4b6df6da605eb59335460823d5c50307f0`. El cuaderno 03 usa otras cinco fuentes para esa ampliación. Inventario de versiones y rutas (inventario de la copia local)

## Prompts de augmentation propio

El bloque «Enlazar los prompts propios» del tercer notebook completa el maestro con los
`prompts.csv` de v004–v009, sin recapturar respuestas ni modificar lotes, releases o snapshots.
Los campos `batch_id`, `prompt_id`, `prompt_text`, `prompt_sha256`, `source_prompt_group`,
`domain`, `subtopic` y `target_words` se conservan también en train y en las decisiones por aparición.
Se mantienen las anotaciones históricas no vacías; las ausentes de v004 se completan con las de
v005 únicamente tras comprobar igualdad exacta de ID y prompt. No son categorías oficiales verificadas.

«Mismo prompt dentro del lote» se identifica por `(batch_id, prompt_id)`; `prompt_group` serializa
esa clave como `batch_id:prompt_id`. `prompt_sha256` identifica el texto exacto UTF-8 entre lotes,
sin normalización y con los sufijos incluidos. Un tema o ancestro puede tener varios prompts:
`source_prompt_group` conserva el ancestro oficial, o `""` si no lo hay, y sigue siendo necesario
para separar derivados de evaluación. Los prompts v009 son reconstrucciones.

La escritura compara filas, orden, textos y valores previos del maestro antes de sustituirlo.
Train conserva su selección y las decisiones sus estados previos. Verificamos las copias preparadas de validación y test contra las respuestas oficiales.
Los recuentos y comprobaciones quedan como salidas del notebook; el constructor histórico
`research/limpieza_unificada_v001/prepare.py` no es la preparación vigente.
