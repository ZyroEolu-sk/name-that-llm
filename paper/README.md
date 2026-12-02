# Atribución de textos a modelos de lenguaje con respuestas individuales y contexto compartido

Artículo de Shengkai Zhu y Kaihao Wang sobre la atribución individual y contextual con Qwen3-14B. El artículo describe la representación de cada respuesta, el agrupamiento por prompt y la combinación de las dos cabezas. Incluye la comparación pareada del contexto, el desglose por modelo de origen y los límites de la evaluación pública. [Leer el PDF](overleaf_es/main.pdf) · [Editar la fuente LaTeX](overleaf_es/main.tex).

El artículo y sus materiales identifican a los autores del concurso, de los datos externos y de los métodos reproducidos. [Créditos y fuentes originales](../CREDITOS.md).

## Edición

El artículo se compila desde `overleaf_es/main.tex`, que incluye las referencias en el propio documento. Para abrir esta versión en Overleaf, importa el ZIP y selecciona `main.tex` como documento principal. El archivo BibTeX sirve de copia para un futuro cambio de plantilla. [Paquete de Overleaf](name_that_llm_overleaf_es.zip) · [Instrucciones de compilación](overleaf_es/LEEME.txt) · [Validación del PDF y de las citas](overleaf_es/validation.json).

## Evidencia del artículo

| Pregunta | Dónde comprobarla |
|---|---|
| ¿Cómo se repartieron las respuestas? | Las 2.699 respuestas oficiales se distribuyeron por prompt entre entrenamiento (1.727), desarrollo (432) y reserva histórica (540). La reserva procede del train oficial del concurso. [Procedencia y preparación](../docs/datos.md) · IDs y grupos en la copia local, bajo `data/interim/splits/prompt_71e859dab463/` |
| ¿Qué información recibe el clasificador? | El cuaderno implementa el encoder congelado Qwen3-14B, la proyección temática, el agrupamiento y las dos cabezas. [Entrenamiento y controles](../research/modelo_propio_v1/01_entrenamiento.ipynb) · [Inferencia del envío](../research/modelo_propio_v1/03_inferencia_kaggle.ipynb) |
| ¿Qué cambia al disponer de respuestas al mismo prompt? | El modelo propio v1 se evaluó sobre las mismas 432 respuestas, aisladas y en grupos de 18. Las tablas dan el total y los aciertos por autor en cada escenario. [Métricas de la campaña](../reports/experimentos/modelo_propio_v1/metricas_desarrollo.csv) · [Resultados globales](../reports/experimentos/pca_kaggle_v1/mejor_modelo_global.csv) · [Resultados por autor](../reports/experimentos/pca_kaggle_v1/mejor_modelo_por_autor.csv) |
| ¿Qué muestran los pilotos complementarios de huellas gramaticales? | En desarrollo, el clasificador gramatical acertó la familia en 262/432 casos y el control léxico en 207/432. Para autor exacto, la variante integrada acertó 213 y el control de fusión 214. La tabla incluye el contraste externo por familia y los intervalos pareados por prompt. [Comparaciones](../reports/experimentos/seis_papers_v1/comparaciones.csv) · [Predicciones de desarrollo](../reports/experimentos/seis_papers_v1/predicciones_dev.parquet) |
| ¿Qué evidencia hay en la reserva y en Kaggle? | El ensayo de datos sintéticos compara sus dos recetas con el mismo control en la reserva histórica. Para el test oculto del concurso, el registro identifica cada entrega y su puntuación pública. [Ensayo de datos sintéticos](../reports/experimentos/augmentation_effect_v1/augmentation_effect_results_20261116.json) · [Entregas de Kaggle](../reports/kaggle/entregas_kaggle.csv) |

Desarrollo se reutilizó para seleccionar variantes en varios pilotos. Al citar una cifra, conviene identificar el control, la partición, si se predice familia o autor exacto y cuántas respuestas podía ver el clasificador. El registro reúne también los resultados desfavorables e inconclusos. [Registro completo de campañas](../reports/indice.md).

La [tabla de las dos recetas y cuatro tamaños de contexto](../reports/experimentos/modelo_propio_v1/metricas_desarrollo.csv) reproduce las dieciséis cifras de la tabla principal. Los [24 recuentos pareados por instrucción](../reports/experimentos/modelo_propio_v1/aciertos_pareados_contexto_18.csv) reproducen el contraste de 12,27 puntos con la misma preparación y su intervalo descriptivo de 7,87 a 16,44. Los [intervalos remuestreados por prompt](../reports/experimentos/modelo_propio_v1/diferencias_desarrollo.csv) corresponden al contraste del sistema seleccionado frente al control individual entrenado solo con originales. El [manifiesto de evidencia](overleaf_es/evidence_manifest.json) identifica la versión de cada fuente. El conjunto de [44.447 pasajes](../notebooks/analisis/seleccion_del_corpus_final.ipynb) corresponde al paquete de Qwen3-32B.

## Material anterior

La versión previa del artículo y los borradores por sección se conservan para consulta. Los auxiliares de LaTeX de las compilaciones de noviembre están archivados por separado. [Versión anterior](version_anterior_20261114_171937/) · [Borradores por sección](overleaf_es/sections/).
