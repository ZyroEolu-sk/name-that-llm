# Name That LLM

Estudiamos si se puede identificar cuál de 18 modelos de lenguaje escribió una respuesta y cuánto cambia la atribución cuando se dispone de otras respuestas al mismo prompt.

| Para | Punto de entrada |
|---|---|
| Leer o editar el artículo | [PDF](paper/overleaf_es/main.pdf) · [Fuente LaTeX](paper/overleaf_es/main.tex) · [Guía del manuscrito y su evidencia](paper/README.md) |
| Consultar las atribuciones | [Autores del artículo, datos, modelos y cuadernos reproducidos](CREDITOS.md) |
| Orientarse entre los notebooks | [Guía de notebooks](notebooks/README.md) · [Experimentos por tema y familia](notebooks/README.md#campañas-de-investigación) |
| Revisar los datos | [Procedencia y particiones](docs/datos.md) · [Notebook de preparación](notebooks/datos/03_preparacion_entrenamiento.ipynb) · [Recursos externos y licencias](recursos_concurso/README.md) |
| Seguir el método | [Modelo contextual Qwen3-14B del artículo](research/modelo_propio_v1/01_entrenamiento.ipynb) |
| Contrastar un resultado con su control | [Registro de campañas](reports/indice.md) · [CSV con rutas a evidencia](reports/indice.csv) · [Comparaciones históricas por baseline](reports/experimentos/por_baseline/README.md) |

El registro enlaza las fichas y tablas que se pueden revisar con el repositorio. Los datos del concurso, pesos, paquetes de ejecución y notebooks de archivo requieren la copia local. [Disponibilidad de la evidencia](reports/README.md#disponibilidad-de-la-evidencia).

## Resultados de referencia

| Evaluación | Resultado registrado | Evidencia |
|---|---|---|
| Desarrollo local, 432 respuestas | El modelo propio v1 acertó 206 respuestas aisladas (47,69 %) y 259 cuando dispuso de las 18 del mismo prompt (59,95 %). | [Métricas originales por receta y escenario](reports/experimentos/modelo_propio_v1/metricas_desarrollo.csv) · [Recuento por escenario](reports/experimentos/pca_kaggle_v1/mejor_modelo_global.csv) · [Desglose por autor](reports/experimentos/pca_kaggle_v1/mejor_modelo_por_autor.csv) |
| Reserva histórica, 540 respuestas | En los pilotos Qwen, la media de ocho capas obtuvo 39,44 % y la atención sobre esas capas, 36,30 %. Con datos sintéticos, la receta natural obtuvo 35,37 % y la equilibrada, 35,74 %, frente al control de 39,44 %. | [Comparación de capas](reports/experimentos/screening_v1/screening_completion_20261116.json) · [Comparación de datos sintéticos](reports/experimentos/augmentation_effect_v1/augmentation_effect_results_20261116.json) |
| Test oculto de Kaggle | Las reproducciones de los notebooks de pengyipeng1 y alexchilton registraron 0,687 y 0,702 en la clasificación pública. El envío del modelo propio v1 registró 0,484. | [Entregas, autores de los notebooks y puntuaciones](reports/kaggle/entregas_kaggle.csv) · [Auditoría de validación del ensemble 0,702](reports/experimentos/estilo_papers_v1/auditoria_0702.csv) |

## Estructura

| Directorio | Contenido |
|---|---|
| [paper/](paper/README.md) | Artículo en español, PDF compilado y paquete para Overleaf. |
| [data/](docs/datos.md), [recursos_concurso/](recursos_concurso/README.md) | Datos originales y preparados, particiones, procedencia y licencias. |
| [notebooks/](notebooks/README.md), [research/](research/README.md) | Análisis, baselines, cuadernos de experimentos e implementaciones por campaña. |
| [models/](models/) | Pesos y bases de los modelos. El [cuaderno del vector temático](docs/arquitectura/vector_tema.ipynb) explica cómo se representa el tema de una respuesta. |
| [reports/](reports/README.md), `outputs/` | Informes y registros de evaluación en la primera carpeta. Artefactos de ejecución, predicciones y checkpoints en la segunda. |
| [tools/](tools/), [config/](config/) | Herramientas de aumento de datos, modelo de referencia y configuración. Las utilidades históricas de `tools/archivo/` y las pruebas de `tests/` se conservan en la copia local. |
| [docs/](docs/README.md) | Documentación de los datos, el método y la bibliografía. |

La [tabla histórica de clasificación](reports/experimentos/sintesis_historicas/classification_results_20261117/resultados_completos.csv) reúne las mediciones de los primeros experimentos.

## Mantenimiento

Tras actualizar `reports/indice.csv`, regenera el índice Markdown desde la raíz con `python3 research/20261117/repository_cleanup/build_registry.py`.

La [guía de la publicación](docs/publicacion_workspace.md) explica qué datos y artefactos requieren la copia local.

## Documentación del equipo y releases publicadas

Proyecto inicial para https://www.kaggle.com/competitions/name-that-llm.
Datos y páginas oficiales consultados el 15 de octubre de 2026.

## Data augmentation v005_low para el equipo

El [paquete documentado](data/augmentation/releases/v005_low/README.md) contiene
**812 respuestas sintéticas activas**, incluidas **504 generaciones nuevas**
de Claude y GPT con razonamiento low solicitado explícitamente. Publica también
la copia de 800 muestras del ensayo v005, las 56 instrucciones compartidas,
procedencia por respuesta, hashes y un cargador autónomo.

El [AGENTS.md del paquete](data/augmentation/releases/v005_low/AGENTS.md) explica
las etiquetas, la evidencia de identidad, el razonamiento y las exclusiones por
grupo oficial. No concatenar los CSV activo y de evaluación: se solapan.
No hay sustitutos de GPT-5.5 ni datos oficiales adicionales en esta publicación.

Para verificarlo desde la raíz del repositorio:

```bash
python -m pip install -r data/augmentation/releases/v005_low/requirements.txt
python data/augmentation/releases/v005_low/load_data.py --verify-only
```

La receta nueva lee los originales oficiales y uno de los CSV del paquete;
`data/all_data.csv` es el catálogo histórico descrito más abajo. El README del
paquete incluye el comando para reproducir la reserva de 540 ejemplos y excluir
las variantes derivadas de sus prompts.

## Estructura del proyecto

```text
tools/                  Código Python: baseline, registro y evaluación
notebooks/
  benchmark.ipynb      Benchmark local: baseline frente a ampliación con Astra
  requirements.txt     Dependencias adicionales de Jupyter y gráficos
  kaggle/              Notebook autónomo y metadatos de Kaggle
config/                Temas de los prompts de ampliación
tests/                 Pruebas del registro de datos
data/                  Catálogo conjunto, datos originales y carpeta augmentation/
reports/
  registry/            Recuentos, historial y solicitudes de generación
  augmentation/        Resúmenes del lote de Astra y su evaluación
  submissions/         Resultados históricos de los envíos a Kaggle
outputs/
  baseline/            Predicciones y métricas originales del baseline
  astra_augmentation/  Resultados históricos de la comparación
  benchmark/           Resultados generados al ejecutar el nuevo notebook
```

Los cinco archivos publicados del lote experimental conservan sus rutas en
`data/augmentation/`. El `.gitignore` permite esos cinco archivos y el catálogo
`data/all_data.csv`; excluye las copias originales separadas del concurso,
las colecciones pendientes, las salidas y las cachés.
Los informes históricos conservan los hashes y las rutas de código de la fecha
original de ejecución; la nueva ejecución registra las rutas actuales.

## Catálogo conjunto de datos

`data/all_data.csv` reúne todas las muestras etiquetadas: los 2.699 ejemplos
originales y las 50 respuestas experimentales de Astra, **2.749 filas en total**.
Las columnas `id`, `prompt_id`, `text` y `model` conservan los datos de cada muestra;
`source`, `batch_id`, `label_status` y `source_file` permiten identificar su origen
y distinguir las etiquetas originales de las experimentales o no verificadas.
Los ejemplos oficiales de test no tienen etiqueta y permanecen separados.

Reconstruir el catálogo desde la raíz del proyecto:

```bash
python -m tools.build_dataset
```

La herramienta admite la ubicación actual de los originales (`data/train.csv`)
y la propuesta (`data/original/train.csv`), pero requiere que exista solo una.
También recoge los registros enriquecidos de Astra y las respuestas aceptadas
del registro actual en `data/augmentation/`.

Para incorporar otro lote, guardar sus muestras en
`data/generated/<nombre_del_lote>/train.csv`, con las cuatro columnas obligatorias
`id,prompt_id,text,model`, y volver a ejecutar el comando. Cada muestra nueva debe
tener un ID único. Se puede añadir `label_status` como columna o declararlo en el
`manifest.json` del lote; cuando falta se registra como `unverified`.
Cada carpeta de lote en `data/generated/` debe contener su `train.csv` canónico.

El catálogo se reconstruye completo: los mismos IDs con exactamente el mismo
contenido se incluyen una sola vez, y los IDs con contenido contradictorio
provocan un error antes de reemplazar el CSV anterior. Se conservan los textos
con IDs distintos, aunque coincidan. Los archivos originales y los lotes son la
fuente de datos; `all_data.csv` es un derivado que no se edita manualmente.

Este catálogo incluye todas las clases sin exigir equilibrio. Cada evaluación
elige qué lotes utiliza; añadir datos aquí no cambia automáticamente el baseline.
El CSV conjunto se versiona en GitHub y contiene los ejemplos originales de
entrenamiento junto a los lotes adicionales, con su procedencia indicada por fila.

## Benchmark en notebook

Abrir [notebooks/benchmark.ipynb](notebooks/benchmark.ipynb) y ejecutar las celdas
por orden. Compara el baseline con el mismo modelo entrenado con los 50 textos
experimentales adicionales, muestra métricas globales, por partición y por clase,
y genera gráficos y un intervalo bootstrap emparejado por prompts.

Desde la raíz del proyecto, con el entorno virtual activado:

```bash
python -m pip install -r notebooks/requirements.txt
python -m jupyterlab notebooks/benchmark.ipynb
```

Se requieren `data/train.csv` y `data/test.csv`, descargados de la competición,
y `data/augmentation/train_extra_astra_experimental.csv`. La celda de configuración
indica las rutas. Cada ejecución entrena los dos modelos en los cinco folds;
las 50 filas adicionales se usan únicamente en entrenamiento. Las salidas se
guardan en `outputs/benchmark/` y no sobrescriben los resultados históricos.

El notebook de Kaggle permanece en `notebooks/kaggle/baseline.ipynb`, junto a
`kernel-metadata.json`; funciona sin importar el paquete local del proyecto.

## Clasificador con transformers

[notebooks/attribution_transformer.ipynb](notebooks/attribution_transformer.ipynb)
entrena DeBERTa con LoRA, DoRA o ajuste del encoder y permite combinarlo con el
clasificador de texto y estilo. El código de entrenamiento e inferencia está en
`tools/transformer_attribution.py` y `tools/classical_attribution.py`.

Usa los datos oficiales de `data/all_data.csv`, conserva los prompts completos
en cada partición y elige épocas y peso de la combinación únicamente en
desarrollo. El holdout de la versión anterior ya se ha observado: su nueva
evaluación se identifica como repetida. Superar el 50 % es un objetivo que debe
comprobarse en los resultados, no una propiedad garantizada del método.

Instalar primero una distribución de PyTorch compatible con la GPU y después
`python -m pip install -r notebooks/requirements-transformer.txt`. La preparación
del modelo base requiere descargar sus pesos una vez; el notebook explica cómo
hacerlo y entrena con archivos locales. La configuración inicial se ha preparado
para una GPU de 8 GB. Las cachés verifican datos, configuración y procedencia del
modelo para evitar reutilizar entrenamientos incompatibles.

Las ejecuciones se guardan en `outputs/transformer_attribution/`, con métricas,
predicciones, checkpoints y un modelo final exportable sin conexión. Se puede
clasificar texto nuevo sin reentrenar; `submission.parquet` se genera cuando
existe `test.csv`. El notebook clásico anterior permanece en
`notebooks/attribution_model.ipynb` como referencia.

Para comprobar el registro de datos:

```bash
python -m unittest discover -s tests -v
```

## Concurso

- Atribuir cada párrafo a uno de 18 modelos de lenguaje.
- Entrenamiento: 2.699 textos de 150 prompts. No hay textos duplicados ni valores nulos.
- Métrica: balanced accuracy, media del recall de las 18 clases.
- Test público de ejemplo: 3 filas. Kaggle lo sustituye por unos 4.000 textos al evaluar.
- Los prompts del test no aparecen en entrenamiento. Validamos agrupando por `prompt_id`.
- Envío mediante notebook, sin Internet, hasta 9 horas CPU o GPU.
- Resultado: `submission.parquet`, columnas `id` y `model`.
- Máximo 5 envíos al día y 2 seleccionados para la evaluación final; equipos de hasta 5.
- Premios: 5.000 USD para cada uno de los 10 primeros puestos.
- Fecha por confirmar: la API devuelve 2027-01-14 23:59 UTC, pero Timeline indica
  2027-01-13 23:59 UTC. Usar el 13 de enero como límite conservador.

Fuentes: [datos](https://www.kaggle.com/competitions/name-that-llm/data),
[evaluación](https://www.kaggle.com/competitions/name-that-llm/overview/evaluation),
[reglas](https://www.kaggle.com/competitions/name-that-llm/rules),
[calendario](https://www.kaggle.com/competitions/name-that-llm/overview/timeline),
[requisitos de código](https://www.kaggle.com/competitions/name-that-llm/overview/code-requirements).

## Ejecutar localmente

El entorno existente `/home/sheng/venvs/ml/bin/python` tiene las dependencias.

```bash
cd /home/sheng/proyectos/name-that-llm
/home/sheng/venvs/ml/bin/python -m tools.baseline
```

Alternativamente, instalar `requirements.txt` en un entorno virtual propio.
El baseline combina TF-IDF de palabras y caracteres con un SVM lineal.
Usa 5 particiones agrupadas por prompt y ajusta el vocabulario exclusivamente
con el entrenamiento de cada partición. No utiliza IDs como variables.

Primera ejecución: **0,3071 de balanced accuracy OOF**; resultados por partición:
0,2890 / 0,3148 / 0,3093 / 0,2944 / 0,3278. Referencia de azar: 0,0556.
Estos resultados son de validación local, no del leaderboard.

Resultados locales en `outputs/baseline/metrics.json`, predicciones de validación en
`outputs/baseline/oof.csv` y predicciones de las tres filas de ejemplo en
`outputs/baseline/submission.parquet`. Este archivo local no constituye un envío evaluado.

## Ejecutar en Kaggle

Importar `notebooks/kaggle/baseline.ipynb` a un notebook de la competición, adjuntar sus datos,
desactivar Internet y guardar una versión ejecutada. El notebook es autónomo:
entrena con `train.csv` y predice todas las filas del `test.csv` que recibe.
Seleccionar `submission.parquet` para enviar esa versión a evaluación.

## Siguientes experimentos

1. Examinar la confusión entre modelos y familias usando las predicciones OOF.
2. Comparar rasgos de puntuación, vocabulario funcional y estructura de frases.
3. Comparar representaciones de modelos públicos y ajuste supervisado, manteniendo
   la misma separación por prompts y revisando sus licencias y disponibilidad.
4. Combinar únicamente modelos que mejoren la validación agrupada.

El baseline es un punto de partida; su validación local no garantiza un resultado
en el leaderboard.

## Primer envío

- Notebook privado: https://www.kaggle.com/code/shengkaizhu/name-that-llm-tfidf-baseline
- Versión 1, ejecutada correctamente en Kaggle con CPU y sin Internet.
- Envío `57226819`, registrado el 15 de octubre de 2026 a las 10:35 UTC.
- Archivo: `submission.parquet`.
- Estado: completado. **Puntuación pública: 0,302 (30,2 % balanced accuracy)**.
- Validación local OOF: 0,3071; diferencia con el público: -0,51 puntos porcentuales.

Reenvío solicitado el 15 de octubre de 2026 a las 10:45 UTC: envío `57227136`,
misma versión 1 y datos originales, completado con **0,302** de puntuación pública.
Tras este reenvío, Kaggle indicó 3 envíos disponibles ese día.

## Ampliación de datos y registro de clases

Objetivo del primer lote: **200 textos por modelo, 3.600 en total**. Se necesitan
50 nuevos de cada modelo, excepto `claude-fable-5`, que necesita 51: **901 nuevos**.
Registro estricto de proveedores: 0 respuestas nuevas aceptadas y 0 añadidas al
entrenamiento del baseline. Existe además un lote experimental de **50 respuestas
nuevas**, generado mediante un agente configurado como `gpt-6-astra`; véase abajo.
No hay claves de proveedores de generación configuradas en las variables de entorno
comprobadas. El script del registro no realiza llamadas a APIs.

`config/prompt_topics.json` contiene 51 instrucciones nuevas. Los primeros 50 prompts
se comparten entre los 18 modelos; el último compensa la fila que falta a Fable.
Se piden párrafos en inglés con longitudes variadas, dentro del intervalo de
40–250 palabras, sobre física, biología, matemáticas, informática, filosofía,
ciencias de la Tierra y prosa creativa. Es una aproximación al formato descrito
por el concurso; no conocemos sus instrucciones originales ni sus parámetros de generación.

Archivos del registro:

- `reports/registry/class_counts.csv`: originales, nuevos aceptados, registros rechazados,
  nuevos seleccionados, pendientes de equilibrio, total de entrenamiento y objetivo por modelo.
- `reports/registry/count_history.jsonl`: historial fechado de los cambios, con hashes
  del entrenamiento original y de la colección externa.
- `reports/registry/generation_jobs.csv`: las 901 solicitudes previstas y su estado.
- `data/augmentation/prompts.csv`: prompts completos y longitud objetivo.
- `data/augmentation/accepted.jsonl`: respuestas recibidas con procedencia.
- `data/augmentation/train_extra.csv`: solamente las filas adicionales que pueden
  incorporarse sin ampliar el desequilibrio entre las clases.

Actualizar el recuento:

```bash
/home/sheng/venvs/ml/bin/python -m tools.data_registry
```

Importar respuestas reales de un recolector en formato JSONL:

```bash
/home/sheng/venvs/ml/bin/python -m tools.data_registry --ingest /ruta/respuestas.jsonl
```

Cada registro debe incluir `id`, `model`, `response_model`, `provider`,
`response_id`, `generated_at` (con zona horaria), `generation_parameters`,
`prompt_id`, `prompt` y `text`. El nombre devuelto por el proveedor debe coincidir
con la etiqueta; las equivalencias entre alias/versiones requieren revisión antes
de admitirlas. Los metadatos del recolector se conservan, pero este script no
autentica por sí mismo que una respuesta proceda del proveedor declarado.
Se rechazan duplicados de texto normalizado, IDs o pares modelo/prompt,
prompts distintos de los previstos y longitudes fuera del intervalo.

Los textos de la conversación no se atribuyen automáticamente a `gpt-6-astra`:
el nombre declarado en el chat no certifica la versión exacta usada para generar
las etiquetas del concurso. Tampoco se atribuye una paráfrasis al modelo original.

Las muestras pueden recogerse por separado, pero el exportador solo las libera
cuando permite igualar el total de todas las clases, conservando todos los
originales. Si solo llegan respuestas de Astra, quedan contabilizadas y en espera.
La inclusión en entrenamiento requerirá comparar con el baseline usando los
mismos folds originales; los ejemplos externos no se usarán como validación.
El notebook enviado y su puntuación de 0,302 permanecen como referencia.

### Lote experimental de Astra mediante agente

El 15 de octubre de 2026 se generaron 50 respuestas originales a los prompts
`aug_v1_001`–`aug_v1_050` mediante `collaboration.spawn_agent`, con selección
explícita de `model="gpt-6-astra"` y `fork_turns="none"`. La tarea registrada es
`/root/astra_augmentation`. El agente no recibió el historial de esta conversación
ni utilizó los textos originales como ejemplos.

Las 50 respuestas tienen entre 47 y 206 palabras y un único párrafo. Se comprobó
la cobertura de los prompts y la ausencia de textos normalizados duplicados dentro
del lote y frente al entrenamiento original, test de ejemplo y registro aceptado.

- `data/augmentation/astra_agent_raw.jsonl`: salida original del agente.
- `data/augmentation/astra_agent_experimental.jsonl`: textos, prompts, etiqueta
  provisional, tarea de origen, fecha de recogida y hashes.
- `data/augmentation/train_extra_astra_experimental.csv`: las 50 filas en formato
  de entrenamiento, con `model=gpt-6-astra` basado en la configuración del agente.
- `data/augmentation/astra_agent_manifest.json`: configuración e instrucción de
  generación, limitaciones de procedencia y resultado de las comprobaciones.
- `reports/augmentation/astra_agent_batch.json`: resumen del lote.

Son respuestas reales del agente configurado con Astra, pero no se dispone del
identificador de modelo o snapshot devuelto por el proveedor. Las 50 se generaron
en un mismo contexto de agente, bajo instrucciones de Codex; no representan 50
sesiones aisladas ni una reproducción conocida de las condiciones del concurso.
La etiqueta se marca como `experimental_configured_model`. Este lote se conserva
separado del registro estricto y no se incorpora automáticamente al baseline ni
al archivo equilibrado `train_extra.csv`. Su utilidad debe evaluarse manteniendo
la validación sobre los mismos prompts originales y añadiendo los textos externos
solo a la parte de entrenamiento de cada partición.

### Evaluación del lote de 50 textos de Astra

Se compararon el baseline y el mismo modelo con las 50 filas experimentales
añadidas al entrenamiento de cada una de las cinco particiones originales.
Los textos externos no se usaron como validación. El control volvió a producir
exactamente las 2.699 predicciones OOF guardadas del baseline.

| Métrica sobre los originales | Baseline | Con 50 textos de Astra |
| --- | ---: | ---: |
| Balanced accuracy OOF | 30,706 % | 30,336 % |
| Recall de Astra | 46,667 % | 64,667 % |
| Precisión de la etiqueta Astra | 35,000 % | 23,206 % |

La diferencia global es **−0,370 puntos porcentuales**: se corrigen 42 errores
del control, pero se pierden 52 aciertos. Hay tres particiones peores, una
igual y una mejor. El recall aumenta para Astra mientras cae especialmente para
Luna y Terra. La ponderación `class_weight="balanced"` se conserva y se recalcula
sobre el conjunto de entrenamiento real de cada modelo.

Un bootstrap emparejado de 5.000 remuestreos de prompts da un intervalo percentil
del 95 % para la diferencia de **[−1,037; +0,259] puntos porcentuales**. Este
intervalo describe estas predicciones OOF; no incluye variación por reentrenamiento
ni cambios entre las distribuciones de validación y test. No hay evidencia de
mejora con este lote y configuración; tampoco se concluye una pérdida definitiva.
Se mantiene el baseline original. No se hizo un nuevo envío a Kaggle.

Reproducir:

```bash
OPENBLAS_NUM_THREADS=4 OMP_NUM_THREADS=4 /home/sheng/venvs/ml/bin/python -m tools.evaluate_augmentation \
  --extra data/augmentation/train_extra_astra_experimental.csv
```

Resultados completos en `outputs/astra_augmentation/metrics.json`, con hashes
de entradas y código, versiones de librerías, métricas por partición y por clase.
Las predicciones emparejadas están en `outputs/astra_augmentation/oof.csv`.

## Ensemble privado Target60

Notebook: [Name That LLM Target60 Private Ensemble](https://www.kaggle.com/code/kai0806dr/name-that-llm-target60-private-ensemble).
Código autónomo y constructor en [notebooks/kaggle/target60](notebooks/kaggle/target60).

Entrena un nuevo SVC con cuatro vistas TF-IDF usando las 2.699 filas oficiales
y 75.783 textos públicos. Combina sus predicciones con checkpoints públicos de
Qwen3-14B, Qwen2.5-14B, DeBERTa-v3-large, ModernBERT y Desklib. Los modelos
neuronales se reutilizan; no se reentrenan en este notebook. La configuración
procede de la [receta pública de 0,627](https://www.kaggle.com/code/mrpicklerick/ntl-0-627-encoder-ratio-6-to-1).
Las atribuciones y licencias de los checkpoints y corpus se conservan en el notebook
y en `source_credits.json`.

El **SVC por separado** alcanzó **47,22 % de balanced accuracy** (255/540)
en 30 prompts reservados, con semilla `20261023`. Para esta comprobación se
excluyeron 855 textos externos cuya similitud TF-IDF de contenido con algún texto
oficial era al menos 0,30. El filtro reduce contaminación, pero no certifica la
independencia de los prompts externos. El ajuste final restaura el corpus público
completo y usa las 78.482 filas, siguiendo la receta original.

**El 62,7 % es una referencia publicada por otro autor, no una puntuación propia.**
Los checkpoints neuronales han visto todo el entrenamiento oficial, por lo que
no se atribuye al ensemble una validación independiente sobre esos datos.
El objetivo propio de superar el 60 % queda pendiente de una evaluación autorizada
en Kaggle. Este notebook es privado y funciona sin Internet; genera los archivos
de predicciones y el envío a la competición se realiza por separado.

Las salidas de Kaggle se guardan bajo `target60/`: clasificador entrenado y
verificado mediante recarga en `svc/svc_model.joblib`, scores individuales en
`neural/`, predicciones en `predictions.parquet` e informe en `run_summary.json`.
Desde la versión 5 se copia también la predicción a `/kaggle/working/submission.parquet`,
el nombre exacto que exige la competición para aceptar un envío.
La prueba ejecuta todos los modelos también sobre las tres filas visibles;
no utiliza la predicción ficticia que incorporaba el notebook público de referencia.

El SVC se entrenó en la versión 1. Las versiones posteriores lo recuperan desde
un [dataset de artefactos privado](https://www.kaggle.com/datasets/kai0806dr/name-that-llm-target60-trained-artifacts),
verificando los hashes del modelo y de sus datos de entrenamiento. Las predicciones
de Qwen guardadas solo se reutilizan cuando coincide el SHA256 del CSV completo;
un test distinto obliga a calcularlas nuevamente. El SVC siempre predice el test
actual a partir del modelo guardado.

La adaptación del tokenizer de DeBERTa conserva su vocabulario e IDs. La advertencia
de Transformers 4.57.6 sobre una expresión regular de Mistral en Desklib es un falso
positivo: su tokenizer es Unigram/Metaspace. La comprobación sobre los 2.699 textos
oficiales dio cero diferencias respecto de `tokenizer.json`; activar
`fix_mistral_regex=True` cambiaba los 2.699 textos y no debe aplicarse a este checkpoint.

El envío autorizado `57571546`, de la versión 5, quedó registrado el 23 de octubre
de 2026. Su estado y puntuación se guardan en
[reports/submissions/target60-result.json](reports/submissions/target60-result.json).

Para reconstruir el notebook local, conservando sus fuentes y atribuciones:

```bash
conda run -n kaggle python notebooks/kaggle/target60/build_notebook.py
```

## Reliable Ensemble privado

Notebook: [Name That LLM Reliable Private Ensemble](https://www.kaggle.com/code/kai0806dr/name-that-llm-reliable-private-ensemble).
Fuentes y constructor en [notebooks/kaggle/reliable_ensemble](notebooks/kaggle/reliable_ensemble).
Todos los nuevos entrenamientos, validaciones e inferencias se ejecutan en
notebooks privados de Kaggle; el código se prepara y empaqueta localmente.

La versión 1 parte del Target60 propio, cuya mejor submission obtuvo **0,626**,
y añade ATLAS con una mezcla propia dependiente de la incertidumbre. Para márgenes
entre las dos primeras clases inferiores a 0,4, el peso de ATLAS es
`0.18 * (1 - margen / 0.4)`. Se mantiene el balanceo global histórico. ATLAS
reutiliza el adaptador público de Joseph Adamski, con atribuciones, licencias y
hashes verificados; no se incorpora su notebook ni un ensemble público completo.

La ejecución de comprobación completó las tres filas visibles en 198,8 segundos,
con todos los componentes disponibles y ATLAS procesando las tres filas. Esto
verifica compatibilidad, no accuracy. La submission **57709617**, versión 1,
se envió el 27 de octubre de 2026. Su estado y puntuación se registran en
[reports/submissions/reliable-ensemble-result.json](reports/submissions/reliable-ensemble-result.json).

Un experimento privado separado compara ponderaciones del corpus oficial y
público para el SVC, en tres particiones agrupadas por prompt. Su incorporación
requiere una mejora media de al menos 0,003 y ganar al menos dos particiones.
Los checkpoints neuronales y ATLAS han visto todo el entrenamiento oficial;
no se presenta una validación independiente del ensemble completo.

Para empaquetar la versión sin el SVC experimental, sin ejecutar modelos:

```bash
conda run -n kaggle python notebooks/kaggle/reliable_ensemble/build_notebook.py
```

La opción `--with-domain` adjunta el experimento SVC privado terminado y activa
la verificación de su criterio de aceptación antes de utilizar sus pesos.

La **versión 2** incorpora al 50 % el nuevo SVC `official12`: las muestras
oficiales reciben peso 12 y se mantienen las 74.928 muestras públicas filtradas.
Su balanced accuracy media en los tres splits fue **0,473627**, frente a
**0,464325** del control, con mejora en los tres. El intervalo bootstrap por
78 prompts del incremento fue **[+0,072; +1,726] puntos porcentuales**;
está condicionado a los modelos evaluados y no ajustado por selección.
La comparación es del SVC, no del ensemble completo.

El ajuste final se ejecutó en el
[notebook CPU privado](https://www.kaggle.com/code/kai0806dr/name-that-llm-private-domain-svc),
con 77.627 textos y verificación de recarga. Informe en
[reports/experiments/domain-svc-result.json](reports/experiments/domain-svc-result.json).
La versión 2 del ensemble completó la comprobación de las tres filas en
231,5 segundos y se envió como **57711301**. Su evaluación se registra en
[reports/submissions/reliable-domain-ensemble-result.json](reports/submissions/reliable-domain-ensemble-result.json).

```bash
conda run -n kaggle python notebooks/kaggle/reliable_ensemble/build_notebook.py --with-domain --domain-version 1
```
