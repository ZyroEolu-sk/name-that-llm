# ModernBERT: Más datos + Kimi ×2

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 6 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/analisis/comparacion_todos_los_experimentos.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| Rama estilométrica | Control propio de la fuente | 19.074074074074073 | -0.1234567901234579 | -1.6049382716049387 / 1.5432098765432096 | 540 originales; 300 pasos; media de 3 semillas |
| Estilometría + memoria | Control propio de la fuente | 19.259259259259252 | 0.0617283950617247 | -2.098765432098765 / 2.2222222222222223 | 540 originales; 300 pasos; media de 3 semillas |
| Pérdida triplet | Control propio de la fuente | 19.01234567901234 | -0.1851851851851854 | -2.098765432098765 / 1.54320987654321 | 540 originales; 300 pasos; media de 3 semillas |
| CNN sobre embeddings | Control propio de la fuente | 16.85185185185185 | -2.3456790123456805 | -4.135802469135803 / -0.6172839506172839 | 540 originales; 300 pasos; media de 3 semillas |
| CNN + atención | Control propio de la fuente | 15.43209876543209 | -3.7654320987654337 | -5.493827160493827 / -2.037037037037037 | 540 originales; 300 pasos; media de 3 semillas |
| Subespacio de prompt | Control propio de la fuente | 18.51851851851852 | -0.6790123456790115 | -1.9753086419753083 / 0.6172839506172839 | 540 originales; 300 pasos; media de 3 semillas |

## Evidencia original

- [outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1/more_data_kimi2/control_seed42/complete.json](../../../outputs/ideas_modernbert_v1/augmentation_kimi/20261109_more_data_kimi_v1/more_data_kimi2/control_seed42/complete.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
