# Todos los experimentos, por baseline

Aquí están las 432 filas de resultados, las 232 comparaciones y los 470 registros de ajustes/desarrollo del histórico, más las campañas en curso/interrumpidas y el inventario de checkpoints. Las variantes y semillas se muestran dentro de cada campaña, sin filtrar resultados negativos. Estas cantidades se solapan y no deben sumarse como entrenamientos independientes.

Cada carpeta contiene un resultados.ipynb de consulta, sus CSV, el control exacto y enlaces a la implementación/evidencia original. Los cuadernos ejecutables congelados conservan sus rutas. Los intentos sin entrenamiento y las auditorías externas están identificados como tales.

[Catálogo con búsqueda](../../reports/experimentos/por_baseline/README.md) · [CSV de campañas](catalogo.csv) · [Cobertura de cada registro](cobertura.csv)

| Baseline | Fichas | Resultados | Comparaciones |
|---|---|---|---|
| [BERT Mini: google/bert_uncased_L-4_H-256_A-4](bert_mini/README.md) | 1 | 1 | 0 |
| [Alternativas de encoder: intentos sin resultado final](encoders_alternativos/README.md) | 1 | 0 | 0 |
| [Kaggle: BERT Mini](kaggle/bert_mini/README.md) | 1 | 1 | 0 |
| [Kaggle: ModernBERT + RoBERTa + TF-IDF/estilo](kaggle/ensamble_modernbert_roberta/README.md) | 1 | 1 | 0 |
| [Kaggle: reproducciones de ensembles públicos](kaggle/ensemble_publico/README.md) | 2 | 1 | 0 |
| [Kaggle: ModernBERT-large + TF-IDF](kaggle/modernbert_large/README.md) | 1 | 1 | 0 |
| [Kaggle: Qwen14B LoRA + rama lingüística](kaggle/qwen_linguistico/README.md) | 1 | 1 | 0 |
| [Kaggle: ensemble Reliable (v1/v2)](kaggle/reliable/README.md) | 1 | 3 | 0 |
| [Kaggle: ensemble Target60](kaggle/target60/README.md) | 1 | 1 | 0 |
| [Kaggle: TF-IDF + SVM](kaggle/tfidf_svm/README.md) | 1 | 2 | 0 |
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

Kaggle permanece excluido de Git, incluida su nueva sección aquí. Las fichas son instantáneas de evidencia guardada; los estados vivos pueden cambiar. Una cifra DEV o una reserva histórica no equivale a una puntuación del concurso.
