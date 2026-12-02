# ModernBERT: Originales

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 6 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/validacion_ideas_modernbert.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| Rama estilométrica | Control propio de la fuente | 22.46913580246914 | -0.1234567901234551 | -2.03858024691358 / 1.604938271604938 | 540 originales; 300 pasos; media de 3 semillas |
| Estilometría + memoria | Control propio de la fuente | 23.7037037037037 | 1.1111111111111072 | -0.7407407407407408 / 2.962962962962962 | 540 originales; 300 pasos; media de 3 semillas |
| Pérdida triplet | Control propio de la fuente | 22.22222222222222 | -0.3703703703703737 | -2.098765432098765 / 1.358024691358025 | 540 originales; 300 pasos; media de 3 semillas |
| CNN sobre embeddings | Control propio de la fuente | 23.08641975308642 | 0.493827160493826 | -1.54320987654321 / 2.469135802469136 | 540 originales; 300 pasos; media de 3 semillas |
| CNN + atención | Control propio de la fuente | 19.074074074074073 | -3.518518518518518 | -5.370370370370371 / -1.6666666666666667 | 540 originales; 300 pasos; media de 3 semillas |
| Subespacio de prompt | Control propio de la fuente | 20.802469135802472 | -1.7901234567901243 | -3.765432098765432 / 0.0617283950617283 | 540 originales; 300 pasos; media de 3 semillas |

## Evidencia original

- [outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1/control_seed42/complete.json](../../../outputs/ideas_modernbert_v1/comparacion_ideas/20261109_validation_v1/control_seed42/complete.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
