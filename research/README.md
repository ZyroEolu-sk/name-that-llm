# Guía de las implementaciones

En esta carpeta conservamos el código, los cuadernos y los materiales con los que preparamos cada investigación. Para encontrar una implementación a partir de un resultado, buscamos primero la campaña en el [registro de informes](../reports/indice.md). Todas las campañas con cuaderno propio se consultan por tema en la [guía de experimentos](../notebooks/README.md#campañas-de-investigación).

| Para revisar | Implementación | Evidencia |
|---|---|---|
| Cómo cambia la atribución al disponer de otras respuestas al mismo prompt | [Entrenamiento del modelo propio v1](../notebooks/experimentos/qwen/modelo_propio_v1/01_entrenamiento.ipynb) | [Métricas por receta en desarrollo](../reports/experimentos/modelo_propio_v1/metricas_desarrollo.csv) · [Aciertos con una y con 18 respuestas](../reports/experimentos/pca_kaggle_v1/mejor_modelo_global.csv) |
| Cómo pasamos de los tokens a una predicción de autor y qué componentes del 32B llegaron a evaluarse | [Entrada y particiones de Qwen](../notebooks/experimentos/qwen/qwen32b_v1/01_entrada.ipynb) | [Controles y evaluaciones guardados](../reports/experimentos/qwen32b_v1/README.md) |
| Cómo comparamos señales de estilo, desde pérdidas por autor hasta agregación por token | [Campaña de pilotos de estilo](../notebooks/experimentos/comparaciones_entre_modelos/estilo_papers_v1/) | [Controles y diferencias en desarrollo](../reports/experimentos/estilo_papers_v1/README.md) |
| Cómo adaptamos seis propuestas de la literatura y qué resultados dieron | [Cuaderno de resultados de los seis pilotos](../notebooks/experimentos/comparaciones_entre_modelos/seis_papers_v1/07_resultados.ipynb) | [Comparaciones de los seis pilotos](../reports/experimentos/seis_papers_v1/comparaciones.csv) |

## Cómo encontrar una campaña

Las carpetas con nombre identifican una campaña o un trabajo de preparación. Por ejemplo, `research/modelo_propio_v1/` contiene el procedimiento y `reports/experimentos/modelo_propio_v1/` reúne sus métricas. Los artefactos de ejecución se guardan bajo `outputs/` en la copia local. Los cuadernos del modelo propio, PCA, variantes de 27B, Qwen-Embedding y atención de tokens están en `notebooks/experimentos/qwen/`. Sus rutas anteriores en esta carpeta apuntan al mismo archivo para que los lanzadores sigan encontrándolos. Las demás campañas conservan sus rutas de ejecución. En `notebooks/experimentos/` hay accesos directos y, cuando se necesita adaptar un enlace relativo o la versión del formato Jupyter, copias de lectura. Para reproducir una ejecución histórica usamos la fuente de su campaña.

La preparación de datos tiene sus propias implementaciones de [EDA por fuente](eda_por_fuente_20261118/), [revisión de datasets](ranking_datasets_20261118/), [limpieza unificada](limpieza_unificada_v001/) y [limpieza de contenido](limpieza_contenido_v004/). Los cuadernos de lectura están en [análisis](../notebooks/analisis/) y [datos](../notebooks/datos/).

Las ocho carpetas con fecha, de [20261108](20261108/) a [20261117](20261117/), agrupan implementaciones y herramientas históricas. Conservamos esas rutas porque aparecen en protocolos, manifiestos y lanzadores. Por ejemplo, el [generador del registro de informes](20261117/repository_cleanup/build_registry.py) sigue en la carpeta del 17 de noviembre.

El archivo [preparacion_entrenamiento_v001.py](preparacion_entrenamiento_v001.py) es el generador histórico de un cuaderno: al ejecutarlo, escribe y ejecuta el notebook de preparación. Para revisar los datos y las decisiones aplicadas, abrimos directamente el [cuaderno de preparación del entrenamiento](../notebooks/datos/03_preparacion_de_la_mezcla_de_entrenamiento.ipynb).
