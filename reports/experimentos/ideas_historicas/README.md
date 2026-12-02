# Ideas históricas

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 6 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/analisis/comparacion_todos_los_experimentos.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| CNN / promedio | Control propio de la fuente | 23.51851851851852 | -4.074074074074072 | -7.592592592592593 / -0.7361111111111359 | 540 originales; arquitectura histórica |
| Estilometría + TF-IDF | Control propio de la fuente | 31.11111111111111 | 3.1481481481481497 | 0.0 / 6.481481481481481 | 540 originales; arquitectura histórica |
| Tripletas / CE | Control propio de la fuente | 23.76543209876543 | 0.3703703703703653 | -0.9876543209876544 / 1.666666666666667 | 540 originales; arquitectura histórica |
| CNN + Transformer | Control propio de la fuente | 22.96296296296296 | 2.098765432098762 | 0.185185185185185 / 3.950617283950618 | 540 originales; arquitectura histórica |
| StyleDistance / RoBERTa | Control propio de la fuente | 30.228436490181448 | -2.775789212030827 | -4.51627009662724 / -0.95937111608253 | 2.699 originales; 5 folds anidados |
| Subespacio de prompt | Control propio de la fuente | 32.818791946308714 | -0.1854337559035579 | -1.0762117822520507 / 0.7037037037037036 | 2.699 originales; 5 folds anidados |

## Evidencia original

- [outputs/cnn_embeddings/20261107T145644557390Z/comparison.json](../../../outputs/cnn_embeddings/20261107T145644557390Z/comparison.json).
- [outputs/stylometry_tfidf/20261107T171128139203Z/comparison.json](../../../outputs/stylometry_tfidf/20261107T171128139203Z/comparison.json).
- [outputs/siamese_hard_negatives/20261107T172601035327Z/comparison.json](../../../outputs/siamese_hard_negatives/20261107T172601035327Z/comparison.json).
- [outputs/conv_transformer/20261107T175412242812Z/comparison.json](../../../outputs/conv_transformer/20261107T175412242812Z/comparison.json).
- [outputs/style_memory/20261107T203556921818Z/comparison.json](../../../outputs/style_memory/20261107T203556921818Z/comparison.json).
- [outputs/prompt_subspace/20261107T204109691238Z/comparison.json](../../../outputs/prompt_subspace/20261107T204109691238Z/comparison.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
