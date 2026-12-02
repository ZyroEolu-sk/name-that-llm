# Token de clasificación y atención en Qwen

Comparamos formas de leer los tokens en 432 respuestas de desarrollo de 24 prompts. Con el lector congelado, añadir el patrón de atención a la media de ocho capas elevó el acierto del 39,35 % al 43,06 % (+3,70 puntos porcentuales, IC del 95 % de +0,46 a +6,94). La tabla recoge 27 contrastes contra la media del mismo grupo de capas y las tres filas de control. [Resultados con el lector congelado](resultados_congelado.csv) · [Cuaderno](../../../notebooks/experimentos/qwen/qwen_token_atencion_v1/1_congelado.ipynb).

Con LoRA, la media obtuvo 38,66 %, la media con el token de clasificación 32,87 % y el token solo 30,79 %. Los dos contrastes usan la media como control. Los intervalos se calcularon por prompt sobre desarrollo. [Resultados con LoRA](resultados_lora.csv) · [Cuaderno](../../../notebooks/experimentos/qwen/qwen_token_atencion_v1/2_lora.ipynb).
