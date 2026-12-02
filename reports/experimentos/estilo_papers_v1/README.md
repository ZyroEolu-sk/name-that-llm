# Pilotos de estilo en Kaggle

Evaluamos la atribución de autor en 432 respuestas de 24 prompts de desarrollo. Kaggle proporcionó el entorno de ejecución. Las diferencias de la tabla son puntos porcentuales respecto al control individual de cada piloto. Los CSV incluyen también las mezclas y los intervalos por prompt.

| Piloto | Comparación individual | Diferencia (pp) | Evidencia |
|---|---|---:|---|
| Contraste supervisado por autor | ce_contraste frente a ce | -1,16 | [Comparaciones](ntl-contraste-autor/comparaciones.csv) |
| Interacción entre fragmentos | fragmentos frente a media | +0,46 | [Comparaciones](ntl-interaccion-fragmentos/comparaciones.csv) |
| Agregación generativa ATLAS | atlas frente a media | -3,94 | [Comparaciones](ntl-generativos-robustos/comparaciones.csv) |

En el [contraste adicional por intercambio de autor](intercambio_autor/comparacion.csv), el acierto individual pasó de 88 a 92 sobre 432 y el de la mezcla 90/10 pasó de 260 a 258. Reutilizamos desarrollo para seleccionar checkpoints.
