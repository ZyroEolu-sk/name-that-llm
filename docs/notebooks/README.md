# Notebooks conservados

**23 notebooks fuente seleccionados**, **54 archivados** y **5 copias retiradas con respaldo**. Conservamos comparaciones favorables y desfavorables, controles y campañas pendientes. Algunos archivos son auditorías, navegación o inferencia: no son 23 ensayos independientes.

[Todos los experimentos por baseline](../../notebooks/experimentos/README.md) · [Catálogo de fuentes con búsqueda](catalogo.csv) · [CSV](catalogo.csv) · [Archivo y recuperación](archivo.md) · [Registro de experimentos](../../reports/indice.md) · [Resultados completos del 17 de noviembre](../../reports/experimentos/sintesis_historicas/classification_results_20261117/resultados_completos.csv)

Reserva local y Kaggle son evaluaciones distintas. Los pilotos cortos no prueban convergencia; una diferencia observada no implica mejora demostrada. Los estados corresponden a la revisión del 17 de noviembre: consultar estados vivos antes de ejecutar. Resultados, predicciones y checkpoints permanecen en outputs/ y reports/.

## Análisis y auditorías

| Notebook | Qué contiene | Qué evidencia conserva |
|---|---|---|
| [analisis/auditoria_epocas_y_parada.ipynb](../../notebooks/analisis/auditoria_epocas_y_parada.ipynb) | Revisar historiales, épocas, parada y presupuesto de los ajustes. | Presupuesto, épocas y parada; distingue pilotos limitados de convergencia. |
| [analisis/auditoria_validacion_original.ipynb](../../notebooks/analisis/auditoria_validacion_original.ipynb) | Verificar originales, hashes, particiones por prompt y contaminación. | Hashes, originales y separación por prompt: evidencia sobre la validez de las comparaciones. |
| [analisis/comparacion_todos_los_experimentos.ipynb](../../notebooks/analisis/comparacion_todos_los_experimentos.ipynb) | Reunir resultados y protocolos de las campañas históricas. | Resultados y protocolos históricos; completar con la tabla del 17 de noviembre enlazada arriba. |
| [analisis/eda.ipynb](../../notebooks/analisis/eda.ipynb) | Explorar calidad, cobertura, longitud, estilo y grupos de los textos oficiales. | Distribución por autor, longitud, estilo y grupos; contexto de los datos, no una mejora de clasificación. |

## Baselines

| Notebook | Qué contiene | Qué evidencia conserva |
|---|---|---|
| [baselines/benchmark.ipynb](../../notebooks/baselines/benchmark.ipynb) | Comparar TF-IDF/SVM original con 50 textos experimentales de Astra. | Baseline y prueba con 50 textos experimentales de Astra; no generalizar a todos los autores. |
| [baselines/bert_lora.ipynb](../../notebooks/baselines/bert_lora.ipynb) | Ajustar BERT Mini completo o con LoRA y preparar predicciones. | Comparación BERT Mini completo/LoRA; baseline y origen de su entrega. |
| [baselines/modernbert_large.ipynb](../../notebooks/baselines/modernbert_large.ipynb) | Ajustar ModernBERT-large y compararlo con TF-IDF/SVM. | Entrenamiento ModernBERT-large frente a TF-IDF; referencia del encoder de otras ideas. |
| [baselines/tfidf_tuning.ipynb](../../notebooks/baselines/tfidf_tuning.ipynb) | Seleccionar regularización y pesos de vistas del clasificador TF-IDF/SVM. | La configuración elegida no mejora los folds de confirmación: delta medio −0,046 pp. Negativo conservado. |

## Convergencia y pilotos

| Notebook | Qué contiene | Qué evidencia conserva |
|---|---|---|
| [convergencia/piloto_focal_gram.ipynb](../../notebooks/convergencia/piloto_focal_gram.ipynb) | Piloto reducido de CE, focal, media y Gram con cinco ajustes. | Piloto completo. Focal y Gram no alcanzan +1 pp en desarrollo para ampliar; no es un descarte universal. |
| [convergencia/piloto_qwen_multicapa_pooling.ipynb](../../notebooks/convergencia/piloto_qwen_multicapa_pooling.ipynb) | Comparar media de ocho capas y atención en pilotos Qwen de 300 pasos. | Reserva: media8 39,44%, atención8 36,30%. Desarrollo 38,89%/38,66%. 300 pasos, sin convergencia; intervalo de diferencia incluye cero. |
| [convergencia/piloto_referencia_local.ipynb](../../notebooks/convergencia/piloto_referencia_local.ipynb) | Añadir rasgos de sorpresa por token obtenidos de Qwen3-8B Base. | Reserva: PCA 36,30%, +sorpresa 36,85%. +0,56 pp con intervalo que incluye cero; mejora no demostrada. |
| [convergencia/piloto_ultimos_bloques.ipynb](../../notebooks/convergencia/piloto_ultimos_bloques.ipynb) | Ajustar los últimos cuatro bloques y reutilizar el control completo. | Reserva: últimos4 33,70%, full 30,00%. Desarrollo empatado 34,72%; intervalo de diferencia incluye cero. |
| [convergencia/qwen_augmentation_controlado.ipynb](../../notebooks/convergencia/qwen_augmentation_controlado.ipynb) | Comparar Qwen control con muestreo sintético natural y equilibrado. | Reserva: control 39,44%, natural 35,37%, equilibrado 35,74%. No hay mejora demostrada con los 7.322 sintéticos y 300 pasos. |
| [convergencia/qwen_augmentation_sin_glm.ipynb](../../notebooks/convergencia/qwen_augmentation_sin_glm.ipynb) | Excluir GLM del ajuste y evaluar las 18 clases frente a controles con GLM. | Pausada en paso75; reserva sin evaluar y equilibrado sin iniciar. Sin conclusión final. |
| [convergencia/qwen_diagnostico_metricas.ipynb](../../notebooks/convergencia/qwen_diagnostico_metricas.ipynb) | Mostrar métricas por autor, confusiones, incertidumbre y complementariedad. | Métricas por autor, confusiones e intervalos de pooling/CNN/R-Drop; no valida los gradientes integrados históricos con NaN. |
| [convergencia/qwen_generativo_por_autor.ipynb](../../notebooks/convergencia/qwen_generativo_por_autor.ipynb) | Ajustar 18 adaptadores Qwen y clasificar por probabilidad media del texto. | 18 adaptadores generativos y clasificación por log-probabilidad. En curso al organizar; consultar estado vivo, sin resultado final atribuido. |
| [convergencia/qwen_pca_angulos_fc.ipynb](../../notebooks/convergencia/qwen_pca_angulos_fc.ipynb) | Ajustar LoRA limpio y comparar capas, PCA y cabezas geométricas. | LoRA limpio y comparación de capas, PCA y cabezas FC; referencia de representaciones y controles. |

## Generales

| Notebook | Qué contiene | Qué evidencia conserva |
|---|---|---|
| [indice.ipynb](../../notebooks/indice.ipynb) | Localizar notebooks y propósitos; contiene solo Markdown. | Solo Markdown: navegación a comparaciones, resultados y archivo. |

## Kaggle

| Notebook | Qué contiene | Qué evidencia conserva |
|---|---|---|
| [kaggle/baseline.ipynb](../../notebooks/kaggle/baseline.ipynb) | Baseline CPU autónomo TF-IDF/SVM para la entrega de Kaggle. | Entrega CPU reproducible TF-IDF/SVM; no otro ensayo independiente. |
| [kaggle/bert/bert_submission.ipynb](../../notebooks/kaggle/bert/bert_submission.ipynb) | Aplicar BERT Mini guardado sobre el test de Kaggle. | Inferencia del BERT Mini guardado; pareja de despliegue del entrenamiento. |
| [kaggle/modernbert/modernbert_submission.ipynb](../../notebooks/kaggle/modernbert/modernbert_submission.ipynb) | Aplicar la receta seleccionada ModernBERT y TF-IDF con pesos guardados. | Inferencia ModernBERT + TF-IDF con pesos guardados. |
| [kaggle/ntl_public_0687_reproduction/0-687-it-actually-works.ipynb](../../notebooks/kaggle/ntl_public_0687_reproduction/0-687-it-actually-works.ipynb) | Copia del ensemble público; reproducción histórica con score 0.687. | Reproducción histórica con score Kaggle 0,687; distinta del envío del 0,702 y de las métricas locales. |
| [kaggle/tfidf_tuned/tfidf_tuned_submission.ipynb](../../notebooks/kaggle/tfidf_tuned/tfidf_tuned_submission.ipynb) | Ajustar la receta TF-IDF experimental fijada y generar la entrega. | Entrega de la receta experimental; conservar junto al resultado negativo del tuning. |

