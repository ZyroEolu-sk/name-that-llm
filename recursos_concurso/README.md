# Recursos externos seleccionados

Material aprobado para conservar y estudiar. La aprobación para guardarlo no equivale a incorporarlo al entrenamiento ni a verificar toda la cadena de licencias.

El registro de créditos identifica a los autores de cada recurso y las aportaciones que reconocen los cuadernos reproducidos. [Créditos y fuentes originales](../CREDITOS.md).

| Carpeta | Contenido |
|---|---|
| [01_read_the_fingerprints](01_read_the_fingerprints/) | Notebook público de referencia y análisis de señales de estilo. |
| [02_external_training_candidates](02_external_training_candidates/) | Selección de datos externos; mezcla textos completos y frases derivadas. |
| [03_vertex_gemini_proxy_gpt](03_vertex_gemini_proxy_gpt/) | Generaciones Gemini y GPT con procedencia y comparación temática. |
| [04_openrouter_harvest](04_openrouter_harvest/) | Generaciones OpenRouter, prompts y pruebas de configuración. |
| [05_all_public_what_failed](05_all_public_what_failed/) | Reproducción pública 0,702, experimentos fallidos e inventario de dependencias. |
| [06_prvsiyan_extended](06_prvsiyan_extended/) | Textos adicionales de 18 modelos, prompts y subconjuntos de limpieza. |
| [07_open_pool](07_open_pool/) | Compilación de fuentes públicas, filtros, cobertura y procedencia. |
| [08_tells_v4](08_tells_v4/) | Datos orientados a señales de estilo y scripts de filtrado. |
| [09_validacion_ensemble](09_validacion_ensemble/) | Por qué mejorar un miembro no garantiza mejorar su combinación. |
| [10_keisuke_extra_gen](10_keisuke_extra_gen/) | 3.840 textos de 12 modelos, incluidos 320 GPT-5.5. |
| [11_mapa_errores_llm](11_mapa_errores_llm/) | Prioridad alta: confusiones, truncado, especialistas y calidad de agrupaciones. |
| [12_equilibrio_predicciones](12_equilibrio_predicciones/) | Robustez de Sinkhorn ante mezclas de autores desiguales. |
| [13_ntl_130k_clean](13_ntl_130k_clean/) | 130.863 textos depurados, selección de 122.425 y particiones del autor. |

[Conclusiones prácticas](conclusiones_practicas_20261117.md) · [Seguimiento de decisiones](seguimiento_revision.json) · [Criterio de licencias](criterio_licencias.json).

La carpeta local `revision/`, excluida de Git, contiene material inspeccionado, incluidas propuestas descartadas o pendientes. No es una selección de datos aptos para entrenar. Algunas copias históricas son enlaces a los recursos anteriores; realizar nuevas descargas en carpetas nuevas.

Los corpus se solapan: deduplicar por texto y procedencia antes de combinarlos, conservando las restricciones de grupos de cada experimento. Las particiones de un autor externo no sustituyen las particiones congeladas del proyecto.

## Ubicación de datasets

Las fichas y la documentación de procedencia se pueden consultar desde las carpetas de la tabla. En los recursos 02, 03, 04, 06, 07, 08, 10 y 13, los accesos a archivos CSV, JSONL y Parquet apuntan a datasets de la copia local, bajo `data/raw/external/<fuente>/<snapshot>/raw/`. Para revisar la selección sin los corpus, consulta las [conclusiones por recurso](conclusiones_practicas_20261117.md) y la [guía de datos](../docs/datos.md). El [catálogo de archivos](../data/interim/catalog.csv) requiere la copia local.
