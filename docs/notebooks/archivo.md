# Archivo de notebooks — 17 de noviembre

La revisión del 17 de noviembre archivó 54 notebooks en `notebooks/archivo/20261117/`. Otra carpeta conserva cuatro cuadernos preparatorios del contraste local. Las copias visibles usan las rutas actuales de datos. La carpeta notebooks/archivo/ está excluida de Git; sigue en el disco local. Archivar separa fuentes históricas de entradas de uso actual: no significa que una idea no funcione. Predicciones, checkpoints e informes permanecen en outputs/ y reports/.

[Manifiesto y hashes](../../reports/archivo/organizacion/repository_cleanup_20261117/archivo_manifest.json) · [Verificación](../../reports/archivo/organizacion/repository_cleanup_20261117/archivo_verificacion.json) · Catálogo anterior de 82 (catálogo de la copia local) · [Respaldo de cinco copias y documentación anterior](../../notebooks/archivo/20261117/copias_y_documentacion_antes.zip)

Los enlaces a cuadernos y respaldos de esta guía se abren en la copia local del proyecto. En una copia distribuida por Git, el [manifiesto del archivo](../../reports/archivo/organizacion/repository_cleanup_20261117/archivo_manifest.json) identifica cada versión por su ruta y su huella SHA-256. El [registro de campañas](../../reports/indice.md) permite consultar los informes.

## Recuperación

Para usar un lanzador histórico que compruebe la ruta y el hash, usar los bytes originales del [respaldo anterior a la migración de rutas](../../notebooks/archivo/originales_antes_migracion_rutas.zip) cuando el cuaderno figure en ese ZIP. Para el resto se usa directamente el cuaderno archivado. Copiar la versión original a la ruta indicada en el manifiesto, creando las carpetas necesarias sin sobrescribir archivos existentes. Restaurar también los metadatos Kaggle indicados en el manifiesto cuando se necesiten. El lanzador histórico presenta los cuadernos del respaldo en sus ubicaciones de trabajo y conserva sus huellas verificables. Para leer o editar la versión actual se abre directamente el archivo visible. Restaurar no autoriza reanudar campañas pausadas. Los notebooks archivados se pueden consultar, pero su ruta nueva no garantiza ejecución directa.

Los cuadernos congelados y las herramientas históricas de `research/` y `tools/` pueden leer `data/train.csv`, `data/test.csv`, `data/name-that-llm.zip` o `data/catalog.csv`. Para abrirlos con el lanzador de la copia local en Linux o WSL, iniciamos Jupyter desde la raíz con `tools/con_datos_historicos.sh jupyter lab`. Para una herramienta de línea de comandos, anteponemos el mismo lanzador a su comando habitual.

El lanzador también presenta los tres nombres antiguos de las listas de IDs, los dos archivos del maestro histórico, las alternativas v006 y los ocho archivos de `frozen_snapshots/` en sus rutas anteriores.

Los once cuadernos de la antigua carpeta de convergencia se consultan en [sus campañas](../../reports/experimentos/por_baseline/README.md#cuadernos-de-campaña). Para trabajar con sus copias actuales y resolver sus referencias antiguas, abrimos Jupyter desde la raíz con `tools/con_datos_historicos.sh --cuadernos-actuales jupyter lab`. En el modo histórico predeterminado, el lanzador presenta las versiones congeladas del ZIP en ambas rutas.

Los nombres anteriores de las fuentes externas y de la generación también están disponibles en esta vista. `data/generated/` muestra los cuatro lotes de su inventario histórico, y `data/experiments/` muestra los tres experimentos originales.

El lanzador usa Bubblewrap (`bwrap`) para presentar las rutas históricas solo al proceso y a sus hijos. Incluye también los directorios `data/original`, `data/derived`, `data/cleaned`, `data/quarantine`, `data/catalog_manifests` y `data/splits`. Las lecturas y escrituras en las subcarpetas existentes del proyecto van a sus destinos habituales. Las entradas nuevas que un programa cree directamente en la raíz de `data/` dentro de esa sesión son temporales.

## Análisis históricos

- [auditoria epocas y parada](../../notebooks/archivo/analisis/auditoria_epocas_y_parada.ipynb).
- [auditoria validacion original](../../notebooks/archivo/analisis/auditoria_validacion_original.ipynb).
- [comparacion todos los experimentos](../../notebooks/archivo/analisis/comparacion_todos_los_experimentos.ipynb).

## Los 54 archivados

| Ruta original | Archivo | Propósito |
|---|---|---|
| notebooks/cnn_embeddings.ipynb | [Abrir](../../notebooks/archivo/20261117/cnn_embeddings.ipynb) | Comparar CNN sobre estados ModernBERT con promedio de tokens. |
| notebooks/conv_transformer.ipynb | [Abrir](../../notebooks/archivo/20261117/conv_transformer.ipynb) | Comparar CNN más atención adicional con el control ModernBERT. |
| notebooks/convergencia/avisos_finalizacion.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/avisos_finalizacion.ipynb) | Observar ajustes terminados y emitir avisos sin entrenar. |
| notebooks/convergencia/boosting_llm_lora.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/boosting_llm_lora.ipynb) | Comparar correctores Qwen con LoRA secuenciales con la combinación por promedio. |
| notebooks/convergencia/boosting_neuronal_secuencial.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/boosting_neuronal_secuencial.ipynb) | Entrenar correctores FC sobre un encoder congelado y comparar con promedio. |
| notebooks/experimentos/bert/modernbert_base/modernbert_cnn_sintaxis/cnn_atencion_sintaxis.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/cnn_atencion_sintaxis.ipynb) | Comparar texto, POS y sintaxis con CNN y atención. |
| notebooks/convergencia/cnn_embeddings.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/cnn_embeddings.ipynb) | Comparar CNN sobre estados ModernBERT con promedio de tokens. |
| notebooks/convergencia/cnn_sintaxis_comparacion_capas.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/cnn_sintaxis_comparacion_capas.ipynb) | Comparar ajuste completo, últimos cuatro bloques y encoder congelado. |
| notebooks/convergencia/comparacion_permutacion_omision.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/comparacion_permutacion_omision.ipynb) | Contrastar resultados pareados de permutar y omitir palabras. |
| notebooks/convergencia/conv_transformer.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/conv_transformer.ipynb) | Comparar CNN más atención adicional con el control ModernBERT. |
| notebooks/convergencia/focal_gram_controlado.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/focal_gram_controlado.ipynb) | Campaña extensa de focal loss, Gram y covarianza con controles de capacidad. |
| notebooks/convergencia/mezclas_originales.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/mezclas_originales.ipynb) | Comparar mezclas del mismo autor con controles y parada por desarrollo. |
| notebooks/convergencia/modelo_base.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/modelo_base.ipynb) | Entrenar el control ModernBERT con selección y parada por desarrollo. |
| notebooks/convergencia/omision_palabras.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/omision_palabras.ipynb) | Medir el efecto de omitir parte de las palabras de ajuste. |
| notebooks/convergencia/originales_recuperados.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/originales_recuperados.ipynb) | Continuar ajustes recuperados de Kaggle preservando checkpoint, optimizador y RNG. |
| notebooks/convergencia/pca_angulos_fc.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/pca_angulos_fc.ipynb) | Comparar PCA, ángulos y cabezas FC sobre ModernBERT congelado. |
| notebooks/convergencia/permutacion_frases.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/permutacion_frases.ipynb) | Medir el efecto de cambiar el orden de frases completas. |
| notebooks/convergencia/permutacion_palabras.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/permutacion_palabras.ipynb) | Medir el efecto de reordenar parte de las palabras. |
| notebooks/convergencia/politica_repeticiones.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/politica_repeticiones.ipynb) | Consultar criterios históricos de repetición de semillas; AGENTS contiene la política vigente. |
| notebooks/convergencia/prompt_subspace.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/prompt_subspace.ipynb) | Atenuar direcciones asociadas al contenido del prompt. |
| notebooks/convergencia/qwen_capas_contrastes_interpretacion.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/qwen_capas_contrastes_interpretacion.ipynb) | Estudiar capas y PCA contrastivo de Qwen y sus representaciones de autoría. |
| notebooks/convergencia/qwen_lora_interpretacion.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/qwen_lora_interpretacion.ipynb) | Comparar pooling, CNN y R-Drop en Qwen; IG histórico inválido por NaN. |
| notebooks/convergencia/qwen_multicapa_pooling_rdrop.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/qwen_multicapa_pooling_rdrop.ipynb) | Campaña extensa de lectura multicapa, atención y R-Drop. |
| notebooks/convergencia/referencias_locales_sorpresa.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/referencias_locales_sorpresa.ipynb) | Comparar sorpresa de dos LLM locales completos sin generar continuaciones. |
| notebooks/convergencia/seis_ideas_ensemble_qwen.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/seis_ideas_ensemble_qwen.ipynb) | Medir seis variantes ModernBERT y su complementariedad con Qwen. |
| notebooks/convergencia/siamese_hard_negatives.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/siamese_hard_negatives.ipynb) | Comparar pérdida triplet y negativos difíciles con clasificación convencional. |
| notebooks/convergencia/sintaxis_jerarquica.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/sintaxis_jerarquica.ipynb) | Comparar texto, POS, sintaxis y sintaxis desordenada. |
| notebooks/experimentos/bert/modernbert_base/modernbert_sintaxis_profunda/sintaxis_jerarquica_cabeza_profunda.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/sintaxis_jerarquica_cabeza_profunda.ipynb) | Comparar vistas sintácticas con una cabeza profunda común. |
| notebooks/convergencia/style_memory.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/style_memory.ipynb) | Comparar memoria de prototipos estilométricos por autor con el control. |
| notebooks/convergencia/stylometry_tfidf.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/stylometry_tfidf.ipynb) | Añadir características estilométricas explícitas al encoder ModernBERT. |
| notebooks/convergencia/texto_y_etiquetas_pos.ipynb | [Abrir](../../notebooks/archivo/20261117/convergencia/texto_y_etiquetas_pos.ipynb) | Comparar texto original con texto más categorías gramaticales POS. |
| notebooks/estado_y_reanudacion_20261109.ipynb | [Abrir](../../notebooks/archivo/20261117/estado_y_reanudacion_20261109.ipynb) | Consultar el estado y las opciones de continuación del 9 de noviembre. |
| notebooks/estado_y_reanudacion_20261110.ipynb | [Abrir](../../notebooks/archivo/20261117/estado_y_reanudacion_20261110.ipynb) | Consultar el estado y las opciones de continuación del 10 de noviembre. |
| notebooks/experimento_mezclas_originales.ipynb | [Abrir](../../notebooks/archivo/20261117/experimento_mezclas_originales.ipynb) | Comparar fragmentos recombinados del mismo autor con su control. |
| notebooks/kaggle/convergence_continue_seed42_20261111/train.ipynb | [Abrir](../../notebooks/archivo/20261117/kaggle/convergence_continue_seed42_20261111/train.ipynb) | Continuación remota histórica desde checkpoint; semilla 42. |
| notebooks/kaggle/convergence_continue_seed43_20261111/train.ipynb | [Abrir](../../notebooks/archivo/20261117/kaggle/convergence_continue_seed43_20261111/train.ipynb) | Continuación remota histórica desde checkpoint; semilla 43. |
| notebooks/kaggle/convergence_originals_seed42/train.ipynb | [Abrir](../../notebooks/archivo/20261117/kaggle/convergence_originals_seed42/train.ipynb) | Control y seis variantes ModernBERT en Kaggle; semilla 42. |
| notebooks/kaggle/convergence_originals_seed43/train.ipynb | [Abrir](../../notebooks/archivo/20261117/kaggle/convergence_originals_seed43/train.ipynb) | Control y seis variantes ModernBERT en Kaggle; semilla 43. |
| notebooks/kaggle/full_finetune_ensemble_inference/inference.ipynb | [Abrir](../../notebooks/archivo/20261117/kaggle/full_finetune_ensemble_inference/inference.ipynb) | Aplicar el ensemble completo sin internet y escribir submission.parquet. |
| notebooks/kaggle/full_finetune_ensemble_train/train.ipynb | [Abrir](../../notebooks/archivo/20261117/kaggle/full_finetune_ensemble_train/train.ipynb) | Entrenar dos ModernBERT y SVM y seleccionar su combinación. |
| notebooks/kaggle/reliable_splice_train/train.ipynb | [Abrir](../../notebooks/archivo/20261117/kaggle/reliable_splice_train/train.ipynb) | Borrador del SVC de dominio de Reliable con mezclas de originales. |
| notebooks/preparacion_augmentation_validacion.ipynb | [Abrir](../../notebooks/archivo/20261117/preparacion_augmentation_validacion.ipynb) | Congelar y filtrar augmentation conservando procedencia y grupos reservados. |
| notebooks/preparacion_mezclas_originales.ipynb | [Abrir](../../notebooks/archivo/20261117/preparacion_mezclas_originales.ipynb) | Construir mezclas de fragmentos del mismo autor conservando las particiones. |
| notebooks/prompt_reconstruction.ipynb | [Abrir](../../notebooks/archivo/20261117/prompt_reconstruction.ipynb) | Estudiar reconstrucción de prompts y preparar un piloto desde respuestas agrupadas. |
| notebooks/prompt_subspace.ipynb | [Abrir](../../notebooks/archivo/20261117/prompt_subspace.ipynb) | Atenuar direcciones asociadas al contenido del prompt. |
| notebooks/research_20261108/distortion.ipynb | [Abrir](../../notebooks/archivo/20261117/research_20261108/distortion.ipynb) | Comparar dos vistas de distorsión del texto para atribución. |
| notebooks/research_20261108/fusion.ipynb | [Abrir](../../notebooks/archivo/20261117/research_20261108/fusion.ipynb) | Combinar representaciones Qwen con vistas lingüísticas de forma controlada. |
| notebooks/research_20261108/stability.ipynb | [Abrir](../../notebooks/archivo/20261117/research_20261108/stability.ipynb) | Ponderar rasgos según su estabilidad entre prompts. |
| notebooks/research_20261108/transformer_style_memory.ipynb | [Abrir](../../notebooks/archivo/20261117/research_20261108/transformer_style_memory.ipynb) | Añadir rama lingüística entrenable y memoria de estilo a Qwen congelado. |
| notebooks/siamese_hard_negatives.ipynb | [Abrir](../../notebooks/archivo/20261117/siamese_hard_negatives.ipynb) | Comparar pérdida triplet y negativos difíciles con clasificación convencional. |
| notebooks/style_memory.ipynb | [Abrir](../../notebooks/archivo/20261117/style_memory.ipynb) | Comparar memoria de prototipos estilométricos por autor con el control. |
| notebooks/stylometry_tfidf.ipynb | [Abrir](../../notebooks/archivo/20261117/stylometry_tfidf.ipynb) | Añadir características estilométricas explícitas al encoder ModernBERT. |
| notebooks/validacion_ideas_augmentation.ipynb | [Abrir](../../notebooks/archivo/20261117/validacion_ideas_augmentation.ipynb) | Comparar control y seis ideas con augmentation y distintas semillas. |
| notebooks/validacion_ideas_modernbert.ipynb | [Abrir](../../notebooks/archivo/20261117/validacion_ideas_modernbert.ipynb) | Comparar control y seis ideas con originales y presupuesto común. |

## Cinco copias retiradas con respaldo

Tres tenían código y salidas idénticos a su versión Kaggle; dos eran presentaciones AAPI de campañas conservadas. Los bytes completos, incluido el Markdown propio, están en el ZIP.

| Copia retirada | Versión conservada |
|---|---|
| notebooks/convergencia/aapi/qwen_augmentation_controlado.ipynb | [notebooks/experimentos/qwen/qwen3_14b_lora_limpio/qwen_augmentation_controlado_7_322/qwen_augmentation_controlado.ipynb](../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/qwen_augmentation_controlado_7_322/qwen_augmentation_controlado.ipynb) |
| notebooks/convergencia/aapi/qwen_augmentation_sin_glm.ipynb | [notebooks/experimentos/qwen/qwen3_14b_lora_limpio/augmentation_sin_glm/qwen_augmentation_sin_glm.ipynb](../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/augmentation_sin_glm/qwen_augmentation_sin_glm.ipynb) |
| notebooks/ensemble_0632_augmentation_entrenamiento.ipynb | [notebooks/archivo/20261117/kaggle/reliable_splice_train/train.ipynb](../../notebooks/archivo/20261117/kaggle/reliable_splice_train/train.ipynb) |
| notebooks/research_20261109/full_finetune_weighted_ensemble.ipynb | [notebooks/archivo/20261117/kaggle/full_finetune_ensemble_train/train.ipynb](../../notebooks/archivo/20261117/kaggle/full_finetune_ensemble_train/train.ipynb) |
| notebooks/research_20261109/full_finetune_weighted_ensemble_inference.ipynb | [notebooks/archivo/20261117/kaggle/full_finetune_ensemble_inference/inference.ipynb](../../notebooks/archivo/20261117/kaggle/full_finetune_ensemble_inference/inference.ipynb) |
