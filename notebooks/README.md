# Guía de los notebooks

Estudiamos cómo identificar el modelo de lenguaje que escribió un texto. Para seguir el trabajo del artículo, recomendamos empezar por los datos, revisar cómo escogimos el corpus y después comparar los modelos con sus referencias.

| Paso | Qué revisar | Por dónde empezar |
|---|---|---|
| 1. Conocer los datos | Comparamos la cobertura por autor y las longitudes de los textos oficiales con las de las fuentes adicionales. | [EDA de los datos oficiales](analisis/eda_datos_oficiales.ipynb) · [EDA de todas las fuentes](analisis/eda_fuentes_de_datos.ipynb) |
| 2. Revisar la preparación | Los cuadernos 01 y 02 describen las fuentes y reúnen las copias exactas. El 03 prepara la mezcla inicial de 298.053 pasajes. | [01 · Fuentes](datos/01_exploracion_de_las_fuentes.ipynb) · [02 · Limpieza](datos/02_limpieza_y_deduplicacion.ipynb) · [03 · Mezcla inicial](datos/03_preparacion_de_la_mezcla_de_entrenamiento.ipynb) |
| 3. Reconstruir el entrenamiento definitivo | El 04 selecciona 65.664 pasajes distintos de los 44.447 del paquete anterior. El 05 reúne ambos conjuntos, conserva los originales de entrenamiento y aplica los criterios de longitud y equilibrio. Quedan 81.864 pasajes, 4.548 por modelo. | [Composición del paquete de 44.447 pasajes](analisis/seleccion_del_corpus_final.ipynb) · [04 · Pasajes nuevos](datos/04_pasajes_nuevos_para_qwen32b.ipynb) · [05 · Datos del entrenamiento definitivo](datos/05_datos_del_entrenamiento_definitivo.ipynb) |
| 4. Entender las referencias | Comparamos TF-IDF/SVM con y sin los 50 textos adicionales de Astra. En los demás cuadernos estudiamos el ajuste de TF-IDF, BERT y ModernBERT. | [Comparación con datos adicionales](baselines/benchmark_ampliacion_datos.ipynb) · [Todos los baselines](baselines/) |
| 5. Contrastar un resultado | Localizamos el experimento, su control, la evaluación utilizada y la evidencia guardada. | [Registro de campañas](../reports/indice.md) · [Comparaciones por baseline](../reports/experimentos/por_baseline/README.md) |

Los resultados guardados pueden consultarse en GitHub. Para ejecutar el 05 hacen falta el ZIP de 44.447 pasajes y el Parquet generado por el 04. También se necesitan los archivos de procedencia y particiones indicados en la primera celda del 05. [Rutas de los datos](../docs/datos.md#entrenamiento-definitivo)

## Experimentos por familia

En [experimentos/](experimentos/) agrupamos los cuadernos por familia y campaña. Para seguir un modelo concreto, abrimos [TF-IDF](experimentos/tfidf/), [BERT, ModernBERT y RoBERTa](experimentos/bert/), [ByT5](experimentos/byt5/), [Qwen](experimentos/qwen/) o [encoders alternativos](experimentos/encoders_alternativos/). Las pruebas que enfrentan varias familias están en [comparaciones entre modelos](experimentos/comparaciones_entre_modelos/). Las comparaciones con métodos de terceros están en [referencias externas](experimentos/referencias_externas/).

### Campañas de investigación

| Qué estudiamos | Cuadernos |
|---|---|
| Atribución con una respuesta o con varias del mismo prompt | [Modelo propio con Qwen](experimentos/qwen/modelo_propio_v1/) · [Fusión contextual](experimentos/qwen/qwen_fusion_contexto_v1/) · [Disponibilidad de respuestas](experimentos/qwen/qwen_fusion_disponibilidad_v1/) |
| Representación del tema | [Extracción del tema](experimentos/comparaciones_entre_modelos/extraccion_de_temas/) · [Dimensión y profundidad](experimentos/qwen/dimension_tematica_v1/) · [Ajuste contrastivo de Qwen-Embedding](experimentos/qwen/qwen_embedding_contrastivo_v1/) |
| Agrupamiento por prompt y efectos sobre el estilo | [Pureza de los grupos](experimentos/qwen/tema_estilo_v1/1_pureza_agrupamiento.ipynb) · [Atribución ponderada por fiabilidad](experimentos/qwen/tema_estilo_robusto_v1/2_tematica_robusta.ipynb) |
| Cómo decide Qwen de 32B | [Guía de los 14 capítulos, en orden](experimentos/qwen/qwen32b_v1/00_guia_de_lectura.ipynb) · [Tema y contexto](experimentos/qwen/qwen32b_v1/04_tema_y_contexto.ipynb) · [Fusión](experimentos/qwen/qwen32b_v1/05_fusion_y_decision.ipynb) · [Controles del contexto](experimentos/qwen/qwen32b_v1/06_controles_del_contexto.ipynb) · [Decisión en dos etapas](experimentos/qwen/qwen32b_v1/09_dos_etapas_y_tema.ipynb) · [Selección y ablación final](experimentos/qwen/qwen32b_v1/12_seleccion_y_ablacion_final.ipynb) |
| Qué señal conservan los tokens y los vectores | [Token de clasificación y atención](experimentos/qwen/qwen_token_atencion_v1/) · [PCA sobre representaciones congeladas](experimentos/qwen/pca_kaggle_v1/) · [Ventanas de bytes con ByT5](experimentos/byt5/byt5_ventanas_candidatos_v1/) |
| Ajuste y evaluación de variantes de Qwen | [Variantes de 27B](experimentos/qwen/qwen27b_variantes/) · [Intercambio entre autores con 14B](experimentos/qwen/qwen14b_intercambio_original_v1/) · [Contexto y LoRA en reserva](experimentos/qwen/qwen_reserva_contexto_lora_v1/) · [Pares y trayectorias en reserva](experimentos/qwen/qwen_reserva_pares_trayectoria_v1/) |
| Evidencia de otras respuestas y de varios lectores | [Ablaciones de contexto](experimentos/qwen/contexto_sibling_odds_v1/) · [Multilector portátil](experimentos/qwen/multilector_portatil_v1/) · [Síntesis de combinaciones](experimentos/qwen/sintesis_combinaciones_20261121/) |
| Clasificación por probabilidad del texto con un adaptador por autor | [Preparación, inferencia y envío](experimentos/qwen/generativo_por_autor_kaggle_v1/) · [Subida y ejecución de la versión evaluada](experimentos/qwen/generativo_por_autor_kaggle_v1/03_subida_y_ejecucion.ipynb) |
| Adaptaciones de métodos de la literatura | [Pilotos de estilo](experimentos/comparaciones_entre_modelos/estilo_papers_v1/) · [Comparación del intercambio entre autores](experimentos/comparaciones_entre_modelos/estilo_papers_v1/06_comparar_intercambio.ipynb) · [Seis propuestas y sus controles](experimentos/comparaciones_entre_modelos/seis_papers_v1/) |
| Cambios en el ensemble público 0,702 | [Proyección contrastiva](experimentos/comparaciones_entre_modelos/public_0702_contrastivo_v1/) · [Contraste y pooling](experimentos/comparaciones_entre_modelos/public_0702_contrastivo_pooling_v1/) · [Ablaciones de los componentes](experimentos/comparaciones_entre_modelos/public_0702_variantes_v1/) |
| Incorporación de expertos al ensemble | [Adaptadores generativos](experimentos/comparaciones_entre_modelos/public_0702_generativos_v1/) · [Rama contextual y generativa](experimentos/comparaciones_entre_modelos/public_0702_rama_completa_v1/) · [Arquitectura completa local](experimentos/comparaciones_entre_modelos/arquitectura_completa_local/) |

En los cuadernos de lectura adaptamos las rutas a capítulos, diagramas, predicciones e informes cuando cambia la ubicación. Los lanzadores históricos siguen usando las [fuentes de cada campaña](../research/README.md). Los experimentos históricos implementados en Python se consultan por familia en el [catálogo de resultados por baseline](../reports/experimentos/por_baseline/README.md). Para la campaña Qwen con todas las fuentes conservamos el [plan y el registro de pausa](../reports/experimentos/qwen_all_sources_v1/). El ZIP con los pesos del experto en bytes requiere la copia local. Para revisar el resultado, abrimos el [cuaderno de evaluación del checkpoint](experimentos/byt5/byt5_ventanas_candidatos_v1/03_checkpoint_entrenado.ipynb).

## Kaggle

Para revisar qué se envió y qué puntuación obtuvo, consultamos el [registro de entregas y puntuaciones](../reports/kaggle/entregas_kaggle.csv). La [ficha de la reproducción 0,687](../reports/experimentos/public_notebook_0687/README.md) enlaza el notebook exacto de esa entrega.

En la copia local, `notebooks/experimentos/kaggle/` reúne los cuadernos de resultados y `notebooks/kaggle/` contiene los paquetes ejecutables. Estos últimos conservan el código y los archivos de configuración de Kaggle. Ambas carpetas están excluidas de Git.

## Procedencia y archivo

Las implementaciones de terceros se consultan en sus fuentes originales. [Ensemble de pengyipeng1](https://www.kaggle.com/code/pengyipeng1/0-687-it-actually-works) · [Sibling Odds](https://www.kaggle.com/code/ranjeet258/name-that-llm-sibling-odds). La [guía del archivo](../docs/notebooks/archivo.md) recoge las rutas y los respaldos de versiones anteriores. Los cuadernos archivados se encuentran en `notebooks/archivo/` en la copia local.

## Archivos guardados al ejecutar los notebooks

En la copia local, `notebooks/artifacts/` es un acceso directo a `outputs/notebook_artifacts/`. Ambas rutas abren los mismos archivos de BERT, ModernBERT y TF-IDF. Por ejemplo, en `bert_lora/full/` guardamos las etiquetas predichas para cada texto en `validation_predictions.csv`, su matriz de confusión en `confusion_matrix.png` y los pesos del modelo en `final_model/`. El código que produjo esos archivos está en el [cuaderno de BERT](baselines/bert_lora.ipynb).
