# Informes y auditorías

Para comprobar una cifra del artículo, busca la campaña en el [registro central](indice.md) y abre su ficha. El [CSV del registro](indice.csv) conserva las rutas a los cuadernos y a la evidencia.

| Carpeta | Qué consultamos |
|---|---|
| [Experimentos](experimentos/) | Controles, métricas y predicciones de cada campaña, incluidos los resultados negativos. Para comparar familias de modelos usamos el [índice por baseline](experimentos/por_baseline/README.md). |
| [Datos](datos/) | Análisis exploratorio, fuentes externas, particiones y decisiones de limpieza. |
| [Aumento de datos](augmentation/) | Generación de textos, cobertura por autor, incidencias y seguimiento de los lotes. La [evaluación con y sin textos adicionales](experimentos/augmentation_effect_v1/README.md) está en la campaña que hizo la comparación. |
| [Kaggle](kaggle/) | Entregas al concurso, puntuaciones públicas y recibos históricos. |
| [Archivo](archivo/) | Traspasos de trabajo, auditorías de organización y versiones anteriores. |

Para consultar una puntuación pública, abrimos el [registro de entregas de Kaggle](kaggle/entregas_kaggle.csv). Para las pruebas de estilo ejecutadas en Kaggle sobre desarrollo local, abrimos la [comparación de los tres pilotos](experimentos/estilo_papers_v1/README.md).

El registro conserva resultados favorables, negativos e inconclusos. Agrupa comparaciones históricas y seguimientos; no cuenta ensayos independientes.

- [Resultados de clasificación](experimentos/sintesis_historicas/classification_results_20261117/resultados_completos.csv).
- [Diagnóstico de métricas Qwen](archivo/entrenamiento_y_evaluacion/qwen_metric_diagnostics_20261115.json).
- [Pilotos reducidos completados](experimentos/screening_v1/screening_completion_20261116.json).
- [Efecto del augmentation](experimentos/augmentation_effect_v1/augmentation_effect_results_20261116.json).
- [Reproducción privada 0,702](kaggle/public_notebook_submission_0702_20261117.json).
- [Limpieza y movimientos](archivo/organizacion/repository_cleanup_20261117/completed.json).

## Disponibilidad de la evidencia

En el [registro central](indice.md), el nombre de cada campaña abre una ficha, una tabla o una verificación conservada en el proyecto. La columna «Cuaderno» identifica las implementaciones que requieren la copia local. El [CSV](indice.csv) conserva las rutas de reproducción, incluidas las de `outputs/` y el archivo de notebooks. Los paquetes de Kaggle, los pesos y los textos del multilector también requieren los archivos locales. La columna «Comparaciones» cuenta los contrastes de la evidencia indicada, incluidos los desgloses por escenario o semilla. Una celda vacía indica que no se ha documentado un recuento. Algunos cuadernos conservan vistas previas de textos en sus salidas. Las fichas y tablas agregadas permiten revisar las cifras por separado. Para consultar las puntuaciones públicas se puede abrir el [registro de entregas](kaggle/entregas_kaggle.csv).

## Archivo de trabajo

Si un protocolo cita una ubicación anterior, el [mapa de rutas de informes](archivo/rutas_de_informes.csv) indica el destino actual. Para abrir cuadernos y lanzadores congelados en la copia local, usamos `tools/con_datos_historicos.sh`, que presenta las rutas antiguas durante esa ejecución. Las capturas históricas conservan los nombres registrados en su fecha.

Para consultar las fuentes y verificaciones desde el editor, abre el [cuaderno vigente de auditoría](../notebooks/datos/01_exploracion_de_las_fuentes.ipynb).

Los registros históricos están agrupados en [datos sintéticos](archivo/datos_sinteticos/) y [entrenamiento y evaluación](archivo/entrenamiento_y_evaluacion/). El [mapa de movimientos](archivo/ubicaciones.csv) recoge las rutas anteriores, los destinos y las huellas SHA-256 en el momento del traslado. El [cuaderno del vector temático](../docs/arquitectura/vector_tema.ipynb) recibió una revisión posterior de su Markdown.

La [guía de notebooks](../notebooks/README.md) permite localizar los cuadernos de cada campaña.
