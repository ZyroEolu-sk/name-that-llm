REMOTO5_2 · QWEN3-32B CON LORA Y SELECCIÓN DE CAPAS DE OCHO EN OCHO

Para trasladar el experimento a otro equipo, conserva la estructura del proyecto:
experimentos/Qwen_8_different_layers/ contiene el código, el manifiesto y las pruebas.
Los tres CSV se leen de la carpeta data/ de la raíz del proyecto.

Esta variante parte de remoto5/. El clasificador usa el último token válido
de las capas 8, 16, 24, 32, 40, 48, 56 y 64 de Qwen3-32B, contando los
bloques del decoder desde 1. Concatena ocho vectores de 5.120 valores en
orden ascendente. La capa lineal score recibe así 40.960 características
por texto y calcula un logit por cada una de las 18 clases. Durante el
entrenamiento se ajustan los adaptadores LoRA y la capa score.
El entrenamiento ejecuta 50 épocas por defecto y guarda el adaptador y la
cabeza de la última época. La balanced accuracy de validación se registra
en un CSV al terminar cada época. No se guardan checkpoints intermedios.

El token se selecciona con attention_mask, por lo que el padding no participa
en la representación, tanto a izquierda como a derecha. Con truncado, se
utiliza el último token del texto conservado (hasta 768 tokens por defecto).
En Transformers, hidden_states[0] contiene los embeddings de entrada y
hidden_states[8] contiene la salida del octavo bloque. Para un Qwen3 de otra
profundidad se toman las capas múltiplos de ocho y se añade la última si
queda un tramo de menos de ocho bloques. Se requieren al menos ocho capas.
La salida del último bloque incluye la normalización final del decoder.

Contenido
  entrenar_32b.py       Comprobar datos, prueba breve, entrenar y predecir.
  modelo_cada_ocho_capas.py   Arquitectura de clasificación usada en train y predict.
  test_*.py            Pruebas CPU de datos, extracción, gradientes y recarga.
  requirements.txt     Dependencias.
  ../../data/splits/train.csv   2.159 textos del reparto de Proyecto/.
  ../../data/splits/val.csv     540 textos de validación, con prompts distintos de train.
  ../../data/test.csv           3 textos del test oficial de ejemplo, sin etiquetas.
  data/manifest.json   Clases, distribución, procedencia y hashes de los datos.

Los CSV conservan textos originales, mayúsculas, puntuación, IDs y prompt_id.
La validación se utiliza para seguir la evolución del entrenamiento.
Sus resultados son métricas de desarrollo, no un test independiente.
El test oficial de ejemplo contiene solo tres filas y no mide el rendimiento.

1. Preparar el entorno

Para entrenar en GPU utiliza CUDA y una distribución de PyTorch compatible
con su controlador. La configuración carga el modelo base en BF16 si la GPU
lo permite, o en FP16. Los parámetros entrenables utilizan FP32.
El entrenamiento usa LoRA convencional, sin QLoRA.

Activa el entorno e instala las dependencias desde experimentos/Qwen_8_different_layers/.

  conda activate kaggle
  python -m pip install -r requirements.txt

Si necesitas crear el entorno antes:

  conda create -n kaggle python=3.12
  conda activate kaggle
  python -m pip install -r requirements.txt

Los siguientes comandos se ejecutan con ese entorno activado.

La primera prueba o entrenamiento descarga unos 65 GB de pesos del modelo
Qwen/Qwen3-32B. Reserva aproximadamente 100 GB libres para caché,
el adaptador final y archivos temporales. La carpeta models/hf_cache/ se reutiliza.
No se incluyen pesos predescargados en este paquete.
El consumo real de VRAM se comprueba con la prueba breve.
Esta variante pide los estados ocultos al decoder para extraer los vectores
seleccionados. El Trainer recibe los logits durante la evaluación.

2. Comprobar datos sin cargar el LLM

  python entrenar_32b.py check-data

También funciona desde otro directorio indicando la ruta del script:
las rutas predeterminadas de datos, caché y salidas se resuelven respecto a él.
Esta comprobación utiliza únicamente la biblioteca estándar de Python.

Con las dependencias instaladas, ejecuta las pruebas desde experimentos/Qwen_8_different_layers/.

  python -m unittest discover -s . -p 'test_*.py' -v

Las pruebas de modelo utilizan un Qwen diminuto aleatorio en CPU; si faltan
sus dependencias, se marcan como omitidas. No evalúan la calidad del 32B.

3. Prueba breve de carga, backward, optimizador y evaluación

  python entrenar_32b.py smoke

Realiza 2 pasos de optimizador sobre un subconjunto de 36 textos de train
y evalúa 18 textos de validación, uno por clase. Selecciona los ejemplos
más largos por clase para probar la memoria. Utiliza lotes de 1 y
acumulación de 1 para terminar antes. Prueba las mismas capas, precisión,
checkpointing de activaciones y longitud máxima que el entrenamiento completo.
Sus métricas son de funcionamiento, no una medición de calidad.
No exporta un adaptador para uso final. La caché del modelo queda preparada
para el entrenamiento posterior.

Si necesitas reducir el uso de memoria:

  python entrenar_32b.py smoke --max-length 512

Utiliza después la misma longitud en train si esa es la configuración elegida.

4. Entrenamiento completo

  python entrenar_32b.py train

Configuración inicial:
  Modelo: Qwen/Qwen3-32B.
  Longitud máxima: 768 tokens, truncando por la derecha.
  Lote train/validación: 1 / 1.
  Acumulación: 16 pasos (lote efectivo de 16 por GPU).
  LoRA: rango 16, alpha 32, dropout 0,1.
  Proyecciones LoRA: q, k, v, o, gate, up y down.
  Representación: último token válido de las capas 8, 16, 24, 32, 40, 48, 56 y 64.
  Cabeza score: 40.960 entradas y 18 salidas, entrenable y guardada con el adaptador.
  Épocas: 50; learning rate: 0,0002.
  Optimizador: AdamW; gradient checkpointing activado.
  Modelo guardado: última época completada del entrenamiento.
  Evaluación: balanced accuracy en validación al terminar cada época.
  Parada temprana: desactivada.
  Checkpoints de entrenamiento en disco: desactivados.
  Semilla: 42.

El gradient checkpointing de activaciones reduce el uso de VRAM mediante
recálculo durante backward; no guarda checkpoints en disco.

Para ejecutar sin mantener abierta una sesión SSH:

  nohup python -u entrenar_32b.py train > consola_remoto5_2.log 2>&1 &

Consulta los parámetros disponibles con:

  python entrenar_32b.py train --help

Cada ejecución crea outputs/FECHA_train/ o outputs/FECHA_smoke/.
No se inicia automáticamente ningún entrenamiento al instalar o importar.

5. Resultados y registros

  training.log                  Consola, pérdidas, métricas, avisos y errores.
  history.jsonl                 Métricas con fecha UTC, paso y época.
  training_history.json         Historial completo de Trainer.
  training_metrics.json         Métricas y tiempos de entrenamiento.
  validation_metrics.json       Accuracy, balanced accuracy y F1 macro.
  validation_history.csv        Balanced accuracy de validación por época.
  classification_report.txt     Precisión, recall y F1 por clase.
  classification_report.json    El mismo informe en formato estructurado.
  validation_predictions.csv    Predicción, etiqueta real y 18 probabilidades.
  run_config.json               Parámetros, clases, versiones y revisión base.
  command.json                  Argumentos de la ejecución.
  summary.json                  Estado, tiempos, épocas completadas y VRAM.
  adapter/                      Adaptador LoRA de la última época, score y tokenizador.

validation_history.csv contiene epoch, step, balanced_accuracy y timestamp_utc.
La balanced_accuracy se expresa entre 0 y 1: 0,75 equivale al 75 %.
El archivo se actualiza tras cada evaluación de fin de época, mediante un
temporal y reemplazo atómico, conservando las épocas anteriores si falla
la escritura. Con la configuración predeterminada, una ejecución completa
genera 50 filas de datos. La evaluación final se guarda en
validation_metrics.json y no añade una fila duplicada al historial.

El proceso guarda summary.json con estado failed o interrupted y el error
cuando termina de forma controlada con una excepción o Ctrl+C.
Un apagado o SIGKILL puede impedir escribir el resumen; training.log e
history.jsonl se van escribiendo durante la ejecución.
smoke no crea adapter/ ni validation_history.csv.

El adaptador incluye attribution_config.json para recuperar las etiquetas,
la longitud y el commit exacto del modelo base. Se guarda el adaptador,
no otra copia completa de los aproximadamente 65 GB del modelo.
run_config.json y attribution_config.json registran los índices elegidos en
feature_extraction.hidden_states_indices y el ancho de entrada de la cabeza
en classifier_input_size.
summary.json y attribution_config.json incluyen model_selection="last_epoch"
y completed_epochs. Los pesos exportados corresponden a la última época,
aunque una época anterior haya obtenido una balanced accuracy superior.

6. Duración y ejecuciones interrumpidas

Para cambiar explícitamente la duración predeterminada, utiliza --epochs:

  python entrenar_32b.py train --epochs 20

El adaptador se exporta una sola vez al completar todas las épocas configuradas.
No se guardan estados del optimizador ni checkpoints intermedios, por lo que
un entrenamiento interrumpido debe iniciarse de nuevo. El historial CSV ya
escrito sigue disponible. No hay opciones --patience ni --resume-from-checkpoint.
Si la caché ya está preparada puedes añadir --offline a smoke o train.

7. Predecir después de entrenar

Un texto, con únicamente el nombre de modelo en stdout:

  python entrenar_32b.py predict --adapter outputs/FECHA_train/adapter --text "Texto que quieres clasificar"

Los mensajes de carga y registro van a stderr. La predicción y sus
registros se guardan también en outputs/FECHA_predict/.

CSV con columnas id,text (puede incluir otras columnas):

  python entrenar_32b.py predict --adapter outputs/FECHA_train/adapter --input ../../data/test.csv --output predicciones.csv

El resultado CSV contiene id,model. Para volver a ejecutar con el mismo
nombre de salida elige otro nombre: se evita sobrescribir predicciones.
La recarga utiliza el modelo base en la caché. En otro equipo, añade
--allow-download si necesitas descargar la misma revisión.
Utiliza el adaptador que exporta el entrenamiento con Qwen3-32B. Al cargarlo,
predict comprueba la arquitectura y las capas que figuran en sus metadatos.
Los adaptadores de remoto5/ y los de la versión anterior de remoto5_2/ se
entrenaron con Qwen2.5 y son incompatibles con la arquitectura de Qwen3.

La salida siempre pertenece a las 18 clases; acertar la procedencia depende
de la calidad medida tras el entrenamiento.

Referencias
  https://huggingface.co/Qwen/Qwen3-32B
  https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json
  https://huggingface.co/docs/peft/package_reference/lora
  https://huggingface.co/docs/peft/developer_guides/troubleshooting#dtype-related-issues
  https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer
