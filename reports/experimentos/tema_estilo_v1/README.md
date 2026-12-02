# Agrupamiento por prompt y atribución de autor

Comparamos la proyección temática con TF-IDF para reconstruir grupos de respuestas al mismo prompt. En la evaluación externa de 1.000 prompts, la pureza de pares aumenta del 45,16 % al 73,49 % y la completitud pasa del 93,97 % al 92,50 %. Estas métricas describen el agrupamiento.

Para medir autoría, incorporamos 3.000 textos externos al lote y puntuamos las respuestas oficiales de desarrollo. Con tres respuestas disponibles por prompt, la diferencia frente a TF-IDF fue de +2,89 puntos porcentuales (IC del 95 % de +0,58 a +5,79). Con 18 respuestas fue de +1,16 puntos (de −1,16 a +4,40). La tabla recoge los tres contrastes de autoría con 18, tres y dos respuestas disponibles por prompt. El cuaderno conserva el resto de condiciones y controles. [Diferencias e intervalos en desarrollo](contrastes_autoria_dev.csv). [Cuaderno con resultados y particiones](../../../notebooks/experimentos/qwen/tema_estilo_v1/1_pureza_agrupamiento.ipynb).
