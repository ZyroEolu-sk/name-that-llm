# Extracción de temas

**La máscara fuerte dio el intercambio más claro en su propio ensayo.** Bajó la recuperación del prompt y dejó prácticamente iguales los aciertos entre hermanos, con intervalos amplios en atribución. Quedó mucha señal del prompt. El diagnóstico de coseno también recoge estructura e instrucciones comunes y puede pasar por alto señales que otro lector recupere. Estas comparaciones son exploratorias en DEV y cada representación tiene su propio control.

## Datos y evaluación

Usamos únicamente 1.727 respuestas originales de 96 prompts para ajustar y 432 respuestas originales de 24 prompts distintos para evaluar. DEV tiene 24 respuestas por cada uno de los 18 autores. Verificamos IDs, textos, prompts y autores contra el CSV oficial. Cada predicción de autor usa una sola respuesta. La búsqueda temática usa DEV como banco de vecinos y excluye al autor de consulta. Las comparaciones incluyen 10.000 remuestreos por prompt sobre DEV reutilizado. Los intervalos de recuperación remuestrean consultas agrupadas y mantienen fijo el banco de vecinos. Reserva y Kaggle quedaron fuera.

## Notebooks en orden

- [Máscaras](../../../notebooks/experimentos/comparaciones_entre_modelos/extraccion_de_temas/01_mascaras.ipynb)
- [Residual](../../../notebooks/experimentos/comparaciones_entre_modelos/extraccion_de_temas/02_residual.ipynb)
- [Contraste](../../../notebooks/experimentos/comparaciones_entre_modelos/extraccion_de_temas/03_contraste.ipynb)
- [Resultados](../../../notebooks/experimentos/comparaciones_entre_modelos/extraccion_de_temas/04_resultados.ipynb)

## Resultados

| Brazo | Autor exacto | Familia | Hermanos con familia dada | Prompt Top-1 | Prompt AUC |
|---|---:|---:|---:|---:|---:|
| mascara_original | 25,93 % | 66,90 % | 39,84 % | 100,00 % | 99,46 % |
| mascara_suave | 27,55 % | 66,90 % | 38,54 % | 100,00 % | 99,27 % |
| mascara_fuerte | 24,77 % | 65,28 % | 40,10 % | 92,82 % | 91,47 % |
| residual_0 | 27,31 % | 64,12 % | 41,67 % | 96,76 % | 97,79 % |
| residual_0.25 | 26,62 % | 63,89 % | 40,36 % | 94,91 % | 96,39 % |
| residual_0.5 | 25,23 % | 64,12 % | 39,06 % | 94,21 % | 93,37 % |
| residual_0.75 | 23,84 % | 62,50 % | 35,68 % | 92,13 % | 91,02 % |
| residual_1 | 24,07 % | 61,34 % | 36,98 % | 90,74 % | 91,11 % |
| contraste_original | 22,07 % | 66,36 % | 36,02 % | 48,23 % | 62,19 % |
| contraste_suave | 21,84 % | 66,20 % | 35,76 % | 48,23 % | 62,12 % |
| contraste_fuerte | 22,07 % | 66,36 % | 35,76 % | 48,23 % | 61,97 % |

**La máscara fuerte reduce la recuperación del prompt, que sigue siendo alta.** Sustituye de media el 53,25 % de los tokens en DEV y baja Top-1 de 100,00 % a 92,82 % (−7,18 pp [IC 95 % −12,73 a −3,01]). El autor exacto pasa de 112/432 a 107/432 (−1,16 pp [IC 95 % −6,25 a 4,17]). Dentro de la familia correcta los aciertos pasan de 153/384 a 154/384.

**La máscara suave conserva casi todo el rastro del prompt.** Sustituye el 8,03 % de los tokens en DEV y Top-1 sigue en 100,00 %. Sube a 119/432 autores exactos (+1,62 pp [IC 95 % −2,08 a 5,32]). El intervalo incluye una pérdida y una ganancia.

**Restar más reduce el rastro del prompt y cuesta aciertos de autor.** Con fuerza 1, Top-1 pasa de 96,76 % a 90,74 % (−6,02 pp [IC 95 % −10,65 a −2,08]). El autor exacto pasa de 118/432 a 104/432 (−3,24 pp [IC 95 % −6,71 a 0,00]) y, dada la familia, de 160/384 a 142/384 (−4,69 pp [IC 95 % −7,81 a −1,82]). Las cuatro intensidades ensayadas aciertan menos autores exactos que el control.

**La segunda vista apenas cambia el contraste en este piloto.** El control acierta 94, 99, 93 respuestas por semilla. La máscara suave acierta 93, 98, 92 y la fuerte, 95, 97, 94. La fuerte empata en autor exacto (0,00 pp [IC 95 % −0,62 a 0,62]) y el Top-1 del prompt se mantiene en 48,23 %. La AUC con la vista fuerte cambia −0,23 pp [IC 95 % −0,47 a 0,01]. Medimos el efecto de añadir una vista a un clasificador que ya usaba contraste por autor y prompt.

## Evidencia

[Métricas DEV](metricas_dev.csv) · [Comparaciones e IC](comparaciones.csv) · [Semillas e intensidades](por_variante.csv) · [Desglose por autor](por_autor.csv) · [Cobertura de máscaras](cobertura_mascaras.csv) · [Predicciones DEV](predicciones_dev.parquet)
