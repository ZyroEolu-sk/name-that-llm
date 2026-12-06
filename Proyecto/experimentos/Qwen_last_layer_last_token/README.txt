ENTRENAMIENTO REMOTO: QWEN2.5-32B + LORA, CLASIFICACIÓN EN 18 MODELOS

Para trabajar en otro equipo, conserva la carpeta experimentos/Qwen_last_layer_last_token/
y los CSV compartidos en data/ en la raíz del proyecto. Si guardas data/ en otro lugar,
indica su ruta con --data-dir en check-data, smoke y train.

Contenido
  entrenar_32b.py       Único script: comprobar datos, prueba breve, entrenar y predecir.
  requirements.txt     Dependencias.
  ../../data/splits/train.csv   2.159 textos del reparto de entrenamiento.
  ../../data/splits/val.csv     540 textos de validación, con prompts distintos de train.
  ../../data/test.csv           3 textos del test oficial de ejemplo, sin etiquetas.
  outputs/20261109T123209174499Z_train/run_config.json   Clases y huellas de los CSV.

Los CSV conservan textos originales, mayúsculas, puntuación, IDs y prompt_id.
La validación se utiliza para elegir la mejor época y comparar modelos.
Sus resultados son métricas de desarrollo, no un test independiente.
El test oficial de ejemplo contiene solo tres filas y no mide el rendimiento.

1. Preparar el entorno

Utiliza una GPU NVIDIA de 80 GB con CUDA disponible y una distribución de
PyTorch compatible con su controlador. La configuración carga el modelo base
en BF16 si la GPU lo permite, o FP16; los parámetros entrenables utilizan FP32.
El entrenamiento usa LoRA convencional, sin QLoRA.

Desde la raíz del proyecto, entra en la carpeta del experimento antes de ejecutar los comandos.

  cd experimentos/Qwen_last_layer_last_token

  conda activate kaggle
  python -m pip install -r requirements.txt

Si necesitas crear el entorno antes:

  conda create -n kaggle python=3.12
  conda activate kaggle
  python -m pip install -r requirements.txt

Los siguientes comandos se ejecutan con ese entorno activado.

La primera prueba o entrenamiento descarga unos 65 GB de pesos del modelo
Qwen/Qwen2.5-32B. Reserva aproximadamente 100 GB libres para caché,
adaptadores y checkpoints. La carpeta models/hf_cache/ se reutiliza.
No se incluyen pesos predescargados en este paquete.
El consumo real de VRAM se comprueba con la prueba breve.

2. Comprobar datos sin cargar el LLM

  python entrenar_32b.py check-data

También funciona desde otro directorio indicando la ruta del script:
las rutas predeterminadas de datos, caché y salidas se resuelven respecto a él.
Esta comprobación utiliza únicamente la biblioteca estándar de Python.

3. Prueba breve de carga, backward, optimizador y evaluación

  python entrenar_32b.py smoke

Realiza 2 pasos de optimizador sobre un subconjunto de 36 textos de train
y evalúa 18 textos de validación, uno por clase. Selecciona los ejemplos
más largos por clase para probar la memoria. Utiliza lotes de 1 y
acumulación de 1 para terminar antes. Prueba las mismas capas, precisión,
checkpointing y longitud máxima que el entrenamiento completo.
Sus métricas son de funcionamiento, no una medición de calidad.
No exporta un adaptador para uso final. La caché del modelo queda preparada
para el entrenamiento posterior.

Si necesitas reducir el uso de memoria:

  python entrenar_32b.py smoke --max-length 512

Utiliza después la misma longitud en train si esa es la configuración elegida.

4. Entrenamiento completo

  python entrenar_32b.py train

Configuración inicial:
  Modelo: Qwen/Qwen2.5-32B.
  Longitud máxima: 768 tokens, truncando por la derecha.
  Lote train/validación: 1 / 1.
  Acumulación: 16 pasos (lote efectivo de 16 por GPU).
  LoRA: rango 16, alpha 32, dropout 0,1.
  Proyecciones LoRA: q, k, v, o, gate, up y down.
  Cabeza score: entrenable y guardada junto con el adaptador.
  Épocas máximas: 8; learning rate: 0,0002.
  Optimizador: AdamW; gradient checkpointing activado.
  Selección: balanced accuracy en validación, parada tras 2 épocas sin mejora.
  Semilla: 42.

Para ejecutar sin mantener abierta una sesión SSH:

  nohup python -u entrenar_32b.py train > consola_remota.log 2>&1 &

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
  classification_report.txt     Precisión, recall y F1 por clase.
  classification_report.json    El mismo informe en formato estructurado.
  validation_predictions.csv    Predicción, etiqueta real y 18 probabilidades.
  run_config.json               Parámetros, clases, versiones y revisión base.
  command.json                  Argumentos de la ejecución.
  summary.json                  Estado, tiempos, mejor época/checkpoint y VRAM.
  checkpoints/                  Hasta 2 checkpoints para recuperación.
  adapter/                      Mejor adaptador LoRA, cabeza score y tokenizador.

El proceso guarda summary.json con estado failed o interrupted y el error
cuando termina de forma controlada con una excepción o Ctrl+C.
Un apagado o SIGKILL puede impedir escribir el resumen; training.log e
history.jsonl se van escribiendo durante la ejecución.
smoke no crea adapter/ ni checkpoints de entrenamiento.

El adaptador incluye attribution_config.json para recuperar las etiquetas,
la longitud y el commit exacto del modelo base. Se guarda el adaptador,
no otra copia completa de los aproximadamente 65 GB del modelo.

6. Reanudar un checkpoint

  python entrenar_32b.py train --resume-from-checkpoint outputs/FECHA_train/checkpoints/checkpoint-N

Conserva el directorio original con su run_config.json y su caché.
Repite los mismos parámetros usados en el entrenamiento original.
El script comprueba modelo, datos, etiquetas, precisión y configuración,
y recupera la revisión exacta del modelo base, optimizador y scheduler.
La continuación registra sus resultados en un nuevo directorio.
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

La salida siempre pertenece a las 18 clases; acertar la procedencia depende
de la calidad medida tras el entrenamiento.

Referencias
  https://huggingface.co/Qwen/Qwen2.5-32B
  https://huggingface.co/docs/peft/package_reference/lora
  https://huggingface.co/docs/peft/developer_guides/troubleshooting#dtype-related-issues
  https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer
