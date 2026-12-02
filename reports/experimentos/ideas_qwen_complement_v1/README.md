# Seis ideas ModernBERT

Resultados exploratorios registrados; revisar controles, diferencias e intervalos por variante. Sin conclusión global de superioridad.

Estado: resultados registrados. Las 7 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/convergencia/seis_ideas_ensemble_qwen.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| CNN + atención + POS/sintaxis, cabeza profunda | CNN+atención+POS/sintaxis | 30.37037037037037 | 0.0 |  /  | Reserva histórica540, exploratoria |
| Pooling aprendido | CNN+atención+POS/sintaxis | 32.40740740740742 | 2.037037037037037 |  /  | Reserva histórica540, exploratoria |
| Mezcla de capas | CNN+atención+POS/sintaxis | 31.11111111111111 | 0.7407407407407418 |  /  | Reserva histórica540, exploratoria |
| Grupos sintácticos explícitos | CNN+atención+POS/sintaxis | 27.22222222222222 | -3.1481481481481497 |  /  | Reserva histórica540, exploratoria |
| R-Drop | CNN+atención+POS/sintaxis | 32.77777777777778 | 2.4074074074074083 |  /  | Reserva histórica540, exploratoria |
| CNN con dilatación | CNN+atención+POS/sintaxis | 32.77777777777778 | 2.4074074074074083 |  /  | Reserva histórica540, exploratoria |
| Dropout de etiquetas | CNN+atención+POS/sintaxis | 32.407407407407405 | 2.037037037037037 |  /  | Reserva histórica540, exploratoria |

## Evidencia original

- [outputs/ideas_qwen_complement_v1/summary.csv](../../../outputs/ideas_qwen_complement_v1/summary.csv).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
