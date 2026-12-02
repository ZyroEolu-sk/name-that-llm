# Augmentation controlado

No hay mejora demostrada con este snapshot; natural y equilibrado rinden menos que el control.

Estado: resultados registrados. Las 2 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook](../../../notebooks/experimentos/qwen/qwen3_14b_lora_limpio/qwen_augmentation_controlado_7_322/qwen_augmentation_controlado.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| natural | many8_mean originales | 35.37037037037037 | -4.074074074074074 | -9.074074074074073 / 0.5601851851852027 | Reserva histórica 540; exploratoria |
| balanced | many8_mean originales | 35.74074074074074 | -3.7037037037037033 | -9.62962962962963 / 1.481481481481482 | Reserva histórica 540; exploratoria |

## Evidencia original

- [outputs/augmentation_effect_v1/results.json](../../../outputs/augmentation_effect_v1/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
