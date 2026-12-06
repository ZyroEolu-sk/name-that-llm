# Entrenamiento de atribución con ocho capas distribuidas de Qwen3-32B

La ejecución documentada en `resultados/` recorre los **44.447 pasajes** de `datos/ampliado.parquet` en cada época, incluida la época 11. Es el corpus de las diez primeras épocas de `entrenamiento_32b_tres_corpus`. Contiene 1.727 respuestas oficiales de entrenamiento (FIT) y 42.720 adicionales. Cada pasada baraja los pasajes y conserva la frecuencia original de los 18 autores. La procedencia de las respuestas y la distribución por autor se pueden consultar en `datos/procedencia.csv` y `datos/por_autor.csv`.

## Capas y representación

De los 64 bloques del transformer se leen las salidas de las capas **8, 16, 24, 32, 40, 48, 56 y 64**, numeradas desde 1. La posición 0 de `hidden_states` corresponde al embedding de entrada. En cada capa seleccionada se toma el estado del último token válido del pasaje.

Antes del primer paso de LoRA, el programa calibra un PCA por capa con el modelo base y los 1.727 pasajes de FIT. Cada PCA reduce 5.120 coordenadas a 32. Las ocho proyecciones, concatenadas en orden de profundidad, forman el vector de 256 coordenadas que se usa en entrenamiento, validación y test. LoRA ajusta las proyecciones de consulta y valor de todos los bloques. Tanto sus adaptadores como la cabeza de autor usan un dropout de 0,2 durante el entrenamiento.

| Uso | Archivo en `datos/` | Pasajes |
|---|---|---:|
| Ajuste de LoRA y de la cabeza de autor | `ampliado.parquet` | 44.447 por época |
| Calibración del PCA y ajuste de las cabezas finales | `oficial.parquet`, partición `train` | 1.727 |
| Validación de desarrollo | `oficial.parquet`, partición `validation` | 432 |
| Evaluación del modelo terminado | `test.parquet` | 540 |

## Entrenar

Desde esta carpeta, usa Python 3.12 y una GPU NVIDIA con CUDA y soporte BF16. El modelo se carga completo en una GPU. Los pesos ocupan unos 65 GB y se necesita memoria adicional para las activaciones y el ajuste. La primera ejecución descarga los pesos y el tokenizador en `models/hf_cache/`. Reserva entre 75 y 80 GB de disco si la caché está vacía.

```bash
conda run -n kaggle python -m pip install -r requirements.txt
conda run --no-capture-output -n kaggle python ../../research/qwen32b_v1/entrenar.py --datos datos --resultados resultados
```

La ejecución comienza en la época 1. El objetivo predeterminado es de **11 épocas** (488.917 pasos). Para cambiarlo, indica el total con `--epocas`. El [notebook de entrenamiento](../../research/qwen32b_v1/13_entrenar_modelo_final.ipynb) prepara otro ajuste con el [corpus equilibrado de 81.864 textos](../../data/processed/entrenamiento_definitivo/train.parquet). Guarda sus checkpoints y métricas en `resultados_81864/`.

## Reanudar y evaluar

El entrenamiento escribe en `resultados/`. Guarda `progreso.pt` cada 500 pasos y al final de cada época, junto con `history.csv` y `history.png`. Evalúa en desarrollo cada 5.000 pasos y al terminar cada época. Para reanudar, vuelve a ejecutar el comando con el mismo total de épocas o uno mayor. La firma de los checkpoints identifica el corpus y las ocho capas de esta prueba.

Al alcanzar el objetivo, el programa guarda las lecturas de FIT y desarrollo en `resultados/lecturas.pt`, ajusta las cabezas finales y exporta `resultados/modelo_final.pt`. Para evaluar ese modelo en la reserva de test, ejecuta desde esta carpeta el siguiente comando.

```bash
conda run --no-capture-output -n kaggle python evaluar_test.py
```

Las métricas por escenario se guardan en `resultados/test/metricas_test.csv`, junto con las predicciones, las métricas por autor y las matrices de confusión.

## Explicar las predicciones de test

Desde esta carpeta, ejecuta en la A100 de 80 GB

```bash
conda run --no-capture-output -n kaggle python explicar_test.py
```

Abre `resultados/test/explicaciones_test.html` en un navegador. Puedes elegir cualquiera de los 540 pasajes, cambiar el número de respuestas disponibles por pregunta (1, 2, 3 o 18) y filtrar los errores. Al seleccionar un fragmento aparecen su influencia y el margen resultante al retirarlo.

El programa carga Qwen3-32B en BF16 una sola vez. Lee los originales de uno en uno como el evaluador y procesa hasta cuatro variantes juntas en la A100. Puedes ajustar esto con `--lote`; usa `--lote 1` si compartes la GPU y queda poca memoria libre. Para reutilizar una caché de Hugging Face en otro directorio, indica `--cache-hf RUTA`.

Por defecto retira bloques de unas ocho palabras dentro de los primeros 384 tokens. `--palabras-por-bloque 4` ofrece más detalle a costa de más pasadas. Cada color mide el cambio en el margen entre el modelo predicho y su rival al recalcular la lectura de Qwen y las etapas que dependen de ella. Los votos de GLM y 8B, las entradas de estilo y las etiquetas POS permanecen fijos. El informe también señala los signos del texto completo que cambiaron el ganador al aplicar los vetos.

## Identificar el autor de un texto nuevo

Ejecuta desde esta carpeta en la A100. Puedes pasar la respuesta directamente o leerla de un archivo UTF-8.

```bash
conda run --no-capture-output -n kaggle python predecir_texto.py --texto "Texto de la respuesta"
conda run --no-capture-output -n kaggle python predecir_texto.py --archivo respuesta.txt
```

La salida muestra uno de los 18 autores. Por defecto usa los primeros 384 tokens de la respuesta y la cabeza `individual_fit` de Qwen3-32B. Para reproducir la decisión final del escenario de un pasaje hacen falta además los votos originales de GLM y del experto generativo 8B para ese mismo texto. El paquete distribuye los votos precalculados de desarrollo y test. Si ya tienes ambos votos para tu pasaje, añade `--votos votos.json`. El JSON debe contener dos objetos, `glm` y `generativo`. En cada uno, las 18 claves son los nombres de los autores del checkpoint y los valores son sus puntuaciones originales. En este modo se aplica la mezcla del evaluador y se comprueban los vetos sobre el texto completo.
