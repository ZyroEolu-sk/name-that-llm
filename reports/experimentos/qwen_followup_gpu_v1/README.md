# Qwen LoRA nuevo

Comparaciones de clasificación conservadas; gradientes integrados históricos inválidos por NaN.

Estado: resultados registrados. Las 3 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/convergencia/qwen_lora_interpretacion.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| attention_pool | LoRA limpio media | 38.7037037037037 | 3.5185185185185155 | -0.5555555555555552 / 7.592592592592593 | Reserva histórica540, exploratoria |
| cnn_attention | LoRA limpio media | 34.074074074074076 | -1.1111111111111127 | -4.62962962962963 / 2.2222222222222223 | Reserva histórica540, exploratoria |
| rdrop | LoRA limpio media | 36.2962962962963 | 1.1111111111111127 | -1.4814814814814814 / 3.703703703703704 | Reserva histórica540, exploratoria |

## Evidencia original

- [outputs/qwen_followup_gpu_v1/attention_pool/results.json](../../../outputs/qwen_followup_gpu_v1/attention_pool/results.json).
- [outputs/qwen_followup_gpu_v1/cnn_attention/results.json](../../../outputs/qwen_followup_gpu_v1/cnn_attention/results.json).
- [outputs/qwen_followup_gpu_v1/rdrop/results.json](../../../outputs/qwen_followup_gpu_v1/rdrop/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
