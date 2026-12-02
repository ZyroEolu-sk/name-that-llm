# ModernBERT: Augmentation 5.512 (50%)

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 6 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/analisis/comparacion_todos_los_experimentos.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| Rama estilométrica | Control propio de la fuente | 19.81481481481481 | -0.432098765432104 | -2.3456790123456788 / 1.234567901234568 | 540 originales; 300 pasos; media de 3 semillas |
| Estilometría + memoria | Control propio de la fuente | 18.88888888888888 | -1.3580246913580258 | -2.8395061728395063 / 0.1234567901234567 | 540 originales; 300 pasos; media de 3 semillas |
| Pérdida triplet | Control propio de la fuente | 19.87654320987654 | -0.3703703703703709 | -1.9753086419753083 / 1.2345679012345678 | 540 originales; 300 pasos; media de 3 semillas |
| CNN sobre embeddings | Control propio de la fuente | 19.135802469135797 | -1.1111111111111156 | -3.08641975308642 / 1.0493827160493827 | 540 originales; 300 pasos; media de 3 semillas |
| CNN + atención | Control propio de la fuente | 19.197530864197528 | -1.0493827160493825 | -3.21141975308642 / 1.1728395061728398 | 540 originales; 300 pasos; media de 3 semillas |
| Subespacio de prompt | Control propio de la fuente | 19.135802469135797 | -1.1111111111111127 | -2.901234567901234 / 0.802469135802469 | 540 originales; 300 pasos; media de 3 semillas |

## Evidencia original

- [outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1/more_data/control_seed42/complete.json](../../../outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1/more_data/control_seed42/complete.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
