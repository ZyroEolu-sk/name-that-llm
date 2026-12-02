# Sintaxis profunda

No hay mejora sintáctica demostrada frente a los controles.

Estado: resultados registrados. Las 9 filas son comparaciones, no ensayos independientes; una misma ejecución puede aportar varias filas. No seleccionar variantes por la reserva histórica.

[Notebook en la copia local](../../../notebooks/archivo/20261117/convergencia/sintaxis_jerarquica_cabeza_profunda.ipynb) · [Detalle CSV](comparaciones.csv) · [Registro general](../../indice.md)

| Variante | Control | Resultado (%) | Diferencia (pp) | IC95 (pp) | Contexto |
|---|---|---|---|---|---|
| syntax_vs_pos_control | outputs/syntax_deep_v2/deep_head/pos_control_seed44/complete.json | 28.7037037037037 | 0.18518518518517713 | -4.25925925925926 / 4.444444444444444 | Reserva histórica 540; exploratoria |
| syntax_vs_text_control | outputs/syntax_deep_v2/deep_head/text_control_seed44/complete.json | 28.7037037037037 | 0.5555555555555536 | -2.962962962962963 / 4.074074074074074 | Reserva histórica 540; exploratoria |
| pos_control_vs_text_control | outputs/syntax_deep_v2/deep_head/text_control_seed44/complete.json | 28.51851851851852 | 0.37037037037037646 | -3.5185185185185186 / 4.444444444444444 | Reserva histórica 540; exploratoria |
| syntax_shuffled_vs_text_control | outputs/syntax_deep_v2/deep_head/text_control_seed44/complete.json | 30.74074074074074 | 2.592592592592596 | -1.6666666666666667 / 6.85185185185185 | Reserva histórica 540; exploratoria |
| syntax_vs_syntax_shuffled | outputs/syntax_deep_v2/deep_head/syntax_shuffled_seed44/complete.json | 28.7037037037037 | -2.0370370370370425 | -5.740740740740741 / 1.851851851851852 | Reserva histórica 540; exploratoria |
| syntax_vs_historical_text | outputs/ideas_convergence_v1/originals/control_seed44/complete.json | 28.7037037037037 | 2.7777777777777732 | -1.2962962962962963 / 6.481481481481481 | Reserva histórica 540; exploratoria |
| pos_control_vs_historical_text | outputs/ideas_convergence_v1/originals/control_seed44/complete.json | 28.51851851851852 | 2.592592592592596 | -0.925925925925926 / 6.1111111111111125 | Reserva histórica 540; exploratoria |
| text_control_vs_historical_text | outputs/ideas_convergence_v1/originals/control_seed44/complete.json | 28.148148148148145 | 2.2222222222222197 | -1.6666666666666663 / 6.111111111111112 | Reserva histórica 540; exploratoria |
| syntax_shuffled_vs_historical_text | outputs/ideas_convergence_v1/originals/control_seed44/complete.json | 30.74074074074074 | 4.814814814814817 | 0.3703703703703704 / 9.259259259259258 | Reserva histórica 540; exploratoria |

## Evidencia original

- [outputs/syntax_deep_v2/results.json](../../../outputs/syntax_deep_v2/results.json).

Los campos vacíos de configuración o predicciones en el índice significan que no se ha localizado un enlace directo en esta pasada; no demuestran ausencia de esos artefactos. Las fuentes originales enlazadas conservan el detalle.
