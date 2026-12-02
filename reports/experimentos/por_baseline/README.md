# Todos los experimentos, por baseline

Aquí están las 432 filas de resultados, las 232 comparaciones y los 470 registros de ajustes/desarrollo del histórico, más las campañas en curso/interrumpidas y el inventario de checkpoints. Las variantes y semillas se muestran dentro de cada campaña, sin filtrar resultados negativos. Estas cantidades se solapan y no deben sumarse como entrenamientos independientes.

Consultamos los cuadernos en `notebooks/experimentos/`. En este informe conservamos las tablas por campaña, el control de cada comparación y las rutas a sus fuentes. Los cuadernos ejecutables congelados conservan sus rutas. Los intentos sin entrenamiento y las auditorías externas están identificados como tales.

[CSV de campañas](catalogo.csv) · [Cobertura de cada registro](cobertura.csv)

| Baseline | Fichas | Resultados | Comparaciones |
|---|---|---|---|
| [BERT Mini: google/bert_uncased_L-4_H-256_A-4](bert_mini/README.md) | 1 | 1 | 0 |
| [Alternativas de encoder: intentos sin resultado final](encoders_alternativos/README.md) | 1 | 0 | 0 |
| Kaggle: BERT Mini (copia local) (`kaggle/bert_mini/README.md`, copia local) | 1 | 1 | 0 |
| Kaggle: ModernBERT + RoBERTa + TF-IDF/estilo (copia local) (`kaggle/ensamble_modernbert_roberta/README.md`, copia local) | 1 | 1 | 0 |
| Kaggle: reproducciones de ensembles públicos (copia local) (`kaggle/ensemble_publico/README.md`, copia local) | 2 | 1 | 0 |
| Kaggle: ModernBERT-large + TF-IDF (copia local) (`kaggle/modernbert_large/README.md`, copia local) | 1 | 1 | 0 |
| Kaggle: Qwen14B LoRA + rama lingüística (copia local) (`kaggle/qwen_linguistico/README.md`, copia local) | 1 | 1 | 0 |
| Kaggle: ensemble Reliable (v1/v2) (copia local) (`kaggle/reliable/README.md`, copia local) | 1 | 3 | 0 |
| Kaggle: ensemble Target60 (copia local) (`kaggle/target60/README.md`, copia local) | 1 | 1 | 0 |
| Kaggle: TF-IDF + SVM (copia local) (`kaggle/tfidf_svm/README.md`, copia local) | 1 | 2 | 0 |
| [ModernBERT-base: controles propios de cada protocolo](modernbert_base/README.md) | 24 | 184 | 101 |
| [ModernBERT-large y control TF-IDF](modernbert_large/README.md) | 2 | 3 | 1 |
| [Qwen3-14B: solo tabla de embeddings congelada](qwen3_14b_embeddings_estaticos/README.md) | 2 | 4 | 2 |
| [Pareja histórica Qwen v005 como control de ensemble](qwen3_14b_ensemble_historico/README.md) | 4 | 77 | 9 |
| [Qwen3-14B LoRA histórico (27 bloques)](qwen3_14b_lora_historico/README.md) | 6 | 15 | 5 |
| [Qwen3-14B LoRA limpio / representaciones fit-only (27 bloques)](qwen3_14b_lora_limpio/README.md) | 13 | 101 | 99 |
| [Qwen3-8B Base + adaptadores generativos por autor](qwen3_8b_generativo/README.md) | 2 | 0 | 0 |
| [Predicciones públicas auditadas; no entrenamiento propio](referencias_externas/README.md) | 1 | 1 | 0 |
| [RoBERTa-base congelado + cabeza lineal](roberta_base_congelado/README.md) | 3 | 8 | 2 |
| [TF-IDF reducido + encoder MLP (CE)](tfidf_mlp/README.md) | 1 | 2 | 1 |
| [TF-IDF + SVM](tfidf_svm/README.md) | 10 | 25 | 12 |

Los experimentos históricos con CNN sobre embeddings Qwen estáticos, tripletas sobre TF-IDF reducido y RoBERTa congelado se separan de sus reimplementaciones ModernBERT. Los originales antiguos siguen íntegros en el ZIP enlazado; no atribuirles la receta posterior.

Las fichas y cuadernos de Kaggle requieren la copia local. Para consultar las puntuaciones está disponible el [registro de entregas](../../kaggle/entregas_kaggle.csv). Las fichas son instantáneas de evidencia guardada; los estados vivos pueden cambiar. Una cifra DEV o una reserva histórica no equivale a una puntuación del concurso.

## Cuadernos de campaña

Los cuadernos que antes estaban en `notebooks/convergencia/` se abren junto a la ficha de su campaña. El diagnóstico de Qwen reúne mediciones de varias pruebas. Para ejecutar las copias con referencias internas antiguas, usamos `tools/con_datos_historicos.sh --cuadernos-actuales jupyter lab` desde la raíz. [Rutas anteriores y huellas](rutas_de_implementacion.csv)

| Campaña | Cuaderno |
|---|---|
| syntax_cnn_v1 | [cnn_atencion_sintaxis](../../../notebooks/experimentos/bert/modernbert_base/modernbert_cnn_sintaxis/cnn_atencion_sintaxis.ipynb) |
| screening_focal_gram_v1 | [piloto_focal_gram](../../../notebooks/experimentos/bert/modernbert_base/modernbert_focal_gram/piloto_focal_gram.ipynb) |
| syntax_cnn_finetune_v1 | [piloto_ultimos_bloques](../../../notebooks/experimentos/bert/modernbert_base/modernbert_alcance_de_ajuste/piloto_ultimos_bloques.ipynb) |
| syntax_deep_v2 | [sintaxis_jerarquica_cabeza_profunda](../../../notebooks/experimentos/bert/modernbert_base/modernbert_sintaxis_profunda/sintaxis_jerarquica_cabeza_profunda.ipynb) |
| screening_qwen_combo_v1 | [piloto_qwen_multicapa_pooling](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/qwen_piloto_multicapa_300_pasos/piloto_qwen_multicapa_pooling.ipynb) |
| screening_local_reference_v1 | [piloto_referencia_local](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/referencia_local_sorpresa/piloto_referencia_local.ipynb) |
| augmentation_effect_v1 | [qwen_augmentation_controlado](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/qwen_augmentation_controlado_7_322/qwen_augmentation_controlado.ipynb) |
| augmentation_no_glm_v1 | [qwen_augmentation_sin_glm](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/augmentation_sin_glm/qwen_augmentation_sin_glm.ipynb) |
| pca_qwen_lora_v1 | [qwen_pca_angulos_fc](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/pca_qwen/qwen_pca_angulos_fc.ipynb) |
| qwen_metric_diagnostics_v1 | [qwen_diagnostico_metricas](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/diagnostico_de_metricas/qwen_diagnostico_metricas.ipynb) |
| generative_authors_v1 | [qwen_generativo_por_autor](../../../notebooks/experimentos/qwen/qwen3_8b_generativo/generativos_por_autor/qwen_generativo_por_autor.ipynb) |
