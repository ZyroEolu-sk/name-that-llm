# Atribución de textos a modelos de lenguaje con Qwen3-32B: arquitectura, corpus y evaluación de componentes

Borrador técnico archivado el 2 de diciembre de 2026. Manuscrito de Shengkai Zhu y Kaihao Wang sobre la arquitectura final del paquete de 44.447 pasajes. Explicamos el lector LoRA, el agrupamiento temático, la fusión de estilo y POS, los expertos y la decisión final. Las ablaciones verificadas usan lecturas precalculadas del 14B. La medición del sistema completo de 32B sigue pendiente. [Leer el PDF](overleaf_es/main.pdf) · [Fuente LaTeX](overleaf_es/main.tex) · [Paquete de Overleaf con código y tablas](name_that_llm_overleaf_es.zip).

## Evidencia del borrador

| Material | Qué permite comprobar |
|---|---|
| [Selección del corpus](../../../notebooks/analisis/seleccion_del_corpus_final.ipynb) · [Créditos por fuente](../../../CREDITOS.md) | Origen de los 1.727 oficiales y 42.720 externos, intersecciones entre compilaciones y distribución de longitudes. |
| [Guía de la campaña](../../../reports/experimentos/qwen32b_v1/README.md) · [Selección y ablación](../../../research/qwen32b_v1/12_seleccion_y_ablacion_final.ipynb) | Diseño del clasificador, alternativas y alcance de las mediciones con el lector auxiliar. |
| [Métricas de decisión](../../../reports/experimentos/qwen32b_v1/12_decision_final_metricas.csv) · [Predicciones](../../../reports/experimentos/qwen32b_v1/12_decision_final_validation.parquet) | Comparación de la gaussiana y los vetos sobre 432 textos. |
| [Métricas POS](../../../reports/experimentos/qwen32b_v1/12_fusion_pos_metricas.csv) · [Predicciones POS](../../../reports/experimentos/qwen32b_v1/12_fusion_pos_validation.parquet) | Aciertos, ganancias, pérdidas e intervalos en cuatro tamaños de contexto. |
| [Manifiesto de evidencia](overleaf_es/evidence_manifest.json) · [Validación](overleaf_es/validation.json) | Versiones del lanzador y de los módulos del paquete, comprobaciones de datos y de la compilación. |

En el ZIP de Overleaf, selecciona `main.tex` y compila con XeLaTeX. La carpeta `codigo/` contiene el programa de una época y los módulos exactos del paquete de tres corpus. Para ejecutar ese programa hacen falta los archivos de `datos/` del ZIP de entrenamiento y los pesos de la revisión indicada. El lanzador descargado posteriormente añade `--epocas` y requiere módulos compatibles de esa revisión. [Instrucciones](overleaf_es/LEEME.txt).

La comparación individual y contextual de la campaña independiente de Qwen3-14B se conserva con sus cifras y su bibliografía en la [versión histórica del manuscrito](https://github.com/ZyroEolu-sk/name-that-llm/tree/b50a4d30f7c13a77f9e148bf17885565efd015ac/paper).

Los archivos del manuscrito corresponden a la [revisión original](https://github.com/ZyroEolu-sk/name-that-llm/tree/51547fff5a09dc324a0cc36a68692cc4bf403f1e).
