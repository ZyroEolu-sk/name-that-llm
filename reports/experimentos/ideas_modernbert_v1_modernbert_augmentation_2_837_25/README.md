# ModernBERT: Augmentation 2.837 (25%)

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 6 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/validacion_ideas_augmentation.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| Rama estilométrica | Control propio de la fuente | 20.67901234567901 | 1.0493827160493825 | -0.802469135802469 / 2.8395061728395063 | 540 originales; 300 pasos; media de 3 semillas |
| Estilometría + memoria | Control propio de la fuente | 20.802469135802472 | 1.1728395061728405 | -0.9876543209876544 / 3.209876543209876 | 540 originales; 300 pasos; media de 3 semillas |
| Pérdida triplet | Control propio de la fuente | 19.50617283950617 | -0.1234567901234579 | -1.5432098765432096 / 1.4197530864197532 | 540 originales; 300 pasos; media de 3 semillas |
| CNN sobre embeddings | Control propio de la fuente | 17.71604938271604 | -1.913580246913582 | -3.5802469135802464 / -0.2469135802469135 | 540 originales; 300 pasos; media de 3 semillas |
| CNN + atención | Control propio de la fuente | 18.209876543209873 | -1.4197530864197532 | -3.08641975308642 / 0.4320987654320987 | 540 originales; 300 pasos; media de 3 semillas |
| Subespacio de prompt | Control propio de la fuente | 20.617283950617278 | 0.987654320987652 | -1.0493827160493825 / 3.0246913580246906 | 540 originales; 300 pasos; media de 3 semillas |

## Evidencia original

- [outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1/control_seed42/complete.json](../../../outputs/ideas_modernbert_v1/comparacion_augmentation/20261109_augmentation_v1/control_seed42/complete.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
