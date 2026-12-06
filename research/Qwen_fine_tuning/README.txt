ENTRENAMIENTO REMOTO: QWEN2.5-14B + UNSLOTH, OCHO ÚLTIMOS BLOQUES DEL DECODER

Paquete para clasificar textos entre los 18 modelos de Name That LLM.
Para entrenar en el servidor con una GPU NVIDIA de 80 GB, copia
experimentos/Qwen_fine_tuning/ y data/ con la misma disposición que en el proyecto.
Si guardas los datos en otro lugar, indica su directorio con --data-dir.

El paquete utiliza las particiones compartidas de entrenamiento y validación. Aquí se actualizan
directamente los pesos originales de los ocho últimos bloques del decoder
de Qwen/Qwen2.5-14B, además de la cabeza de clasificación score.
No se crean adaptadores LoRA ni se cuantizan los pesos.

El entrenamiento ejecuta 50 épocas por defecto y exporta el modelo de la
última época. La balanced accuracy de validación se registra al terminar
cada época. No se escriben checkpoints durante el entrenamiento.

Contenido
  entrenar_14b.py       Comprobación de datos, prueba breve, entrenamiento y predicción.
  requirements.txt     Dependencias con versiones fijadas para la API de Unsloth.
  test_entrenamiento.py Pruebas de datos, gradientes, historial y exportación en CPU.
  ../../data/splits/train.csv   2.159 textos de entrenamiento.
  ../../data/splits/val.csv     540 textos de validación con prompts distintos de train.
  ../../data/test.csv           3 textos oficiales de ejemplo, sin etiquetas.
  outputs/20261116T121055122684Z_train/run_config.json   Etiquetas y SHA-256 de los CSV.

Los textos conservan mayúsculas, puntuación, IDs y prompt_id. La validación
permite seguir la evolución del entrenamiento: sus métricas son de desarrollo. Los tres
ejemplos oficiales sin etiquetas no sirven para medir el rendimiento.

1. Modelo, parámetros entrenables y memoria

Qwen2.5-14B tiene 48 bloques de decoder. Se entrenan completos los bloques
40 a 47 (índices desde cero): atención, MLP, normalizaciones y sus sesgos.
La cabeza score, inicializada para las 18 clases, también es entrenable.
Los embeddings, los primeros 40 bloques y la normalización final se congelan.

Unsloth carga el modelo mediante FastModel.from_pretrained con
AutoModelForSequenceClassification y full_finetuning=True. Después se congela
el modelo y se habilitan exclusivamente esos ocho bloques y score. El ajuste
full_finetuning selecciona la ruta de pesos originales de Unsloth; la máscara
requires_grad determina qué parámetros se optimizan realmente.

Los pesos congelados se mantienen en BF16; los entrenables, sus gradientes y
los estados de AdamW utilizan FP32. El cálculo usa autocast BF16. Solo se
admite una GPU CUDA con soporte BF16; no se distribuye el modelo entre GPUs.

La configuración no usa gradient checkpointing. También se elimina el hook
de Unsloth que fuerza gradientes en la salida de los embeddings: así el
prefijo congelado se evalúa sin construir un grafo de autograd y solo se
guardan activaciones para el tramo entrenable.

Estimación para este clasificador:
  Parámetros totales:                  13.991.558.144.
  Parámetros por bloque decoder:          275.268.608.
  Parámetros de score:                         92.160.
  Parámetros entrenables:               2.202.241.024.
  Pesos si todos estuvieran en BF16:        26,06 GiB.
  Pesos con entrenables FP32 + gradientes
  y dos estados FP32 de AdamW:              54,78 GiB aproximadamente.

La última cifra es una estimación estática, no el pico de VRAM medido:
faltan activaciones, buffers CUDA, compilación y memoria del optimizador
durante cada paso. El presupuesto es razonable para una GPU de 80 GB con lote 1,
longitud 768, prefijo sin grafo y AdamW con foreach=False, pero la estimación
no garantiza el pico real. La comprobación definitiva es smoke en el servidor.
No se ha ejecutado una prueba real de este paquete en una GPU de 80 GB local.

Se recomienda un servidor con al menos 64 GB de RAM de CPU para dejar margen
a la carga, tokenización, exportación y archivos temporales. Esta RAM es
independiente de la VRAM; no se mantienen copias de épocas anteriores.

Reserva al menos 100 GB de disco libre para caché, modelo final y temporales.
La descarga inicial ocupa unos 30 GB y el modelo exportado, unos 32,4 GB.
No se guardan estados del optimizador ni checkpoints intermedios en disco.
Los registros y las métricas sí se escriben durante la ejecución.

2. Preparar el entorno

Desde la carpeta experimentos/Qwen_fine_tuning/ en el servidor:

  conda activate kaggle
  python -m pip install -r requirements.txt
  python -m pip check

Si debes crear el entorno primero:

  conda create -n kaggle python=3.12
  conda activate kaggle

Instala una distribución de PyTorch CUDA compatible con el controlador de
la GPU antes de instalar requirements.txt. Todos los comandos Python de
este documento se ejecutan con el entorno kaggle activado; alternativamente
puedes anteponer conda run -n kaggle.

Si el servidor expone varias GPUs, selecciona una antes de ejecutar el script:

  export CUDA_VISIBLE_DEVICES=0

Sustituye 0 por el índice de la GPU elegida. No uses torchrun para este paquete.

Unsloth se importa antes de Transformers/PEFT para aplicar sus parches.
Sus dependencias pueden incluir PEFT y bitsandbytes aunque este script no
utiliza adaptadores ni cuantización. Las versiones principales están fijadas;
run_config.json registra las versiones efectivamente instaladas.

3. Verificar datos sin descargar pesos ni utilizar GPU

  python entrenar_14b.py check-data

Comprueba hashes, recuentos, etiquetas y separación de prompt_id entre train
y validación. Esta operación solo necesita la biblioteca estándar.
Las rutas predeterminadas se resuelven respecto al script, incluso si se
ejecuta desde otro directorio.

Pruebas locales sin descargar modelos (desde la carpeta del experimento):

  python -m unittest discover -s . -p 'test_*.py' -v

Incluyen un Qwen diminuto inicializado en CPU y Trainer real. Para esa prueba
se sustituye la carga de Unsloth y el acceso CUDA; no valida sus kernels ni
el consumo de VRAM. Las pruebas de entrenamiento requieren las dependencias
instaladas. Si faltan, unittest las marca como omitidas.

4. Prueba breve en la GPU de destino

  python entrenar_14b.py smoke

La prueba carga el modelo, realiza dos pasos de optimizador y evalúa un
subconjunto. Selecciona los textos más largos por clase: 36 de entrenamiento
y 18 de validación. Usa acumulación 1 para terminar antes; mantiene la
longitud, precisión y selección de capas del entrenamiento completo.
Comprueba los gradientes y la actualización de los pesos entrenables.
Guarda la auditoría en gradient_audit.json y registra el uso de VRAM.
No exporta un modelo final.
Sus métricas indican funcionamiento, no calidad del clasificador.

Para reducir la longitud en ambas fases:

  python entrenar_14b.py smoke --max-length 512
  python entrenar_14b.py train --max-length 512

5. Entrenamiento completo

  python entrenar_14b.py train

Configuración predeterminada:
  Modelo: Qwen/Qwen2.5-14B.
  Bloques entrenables: 40 a 47, completos, además de score.
  Longitud máxima: 768 tokens, truncado por la derecha.
  Lote de entrenamiento / validación: 1 / 1.
  Acumulación: 16 pasos; lote efectivo de 16.
  Learning rate: 0,00001; weight decay: 0,01; warmup: 10 %.
  Optimizador: AdamW normal, foreach=False, sobre los parámetros entrenables.
  Épocas: 50; semilla: 42.
  Modelo exportado: última época completada del entrenamiento.
  Evaluación: balanced accuracy en validación al terminar cada época.
  Parada temprana: desactivada.
  Checkpoints de entrenamiento en disco: desactivados.
  Checkpointing de activaciones: desactivado.

Para mantener la ejecución al cerrar la sesión SSH:

  nohup python -u entrenar_14b.py train > consola_remota3.log 2>&1 &

Consultar opciones:

  python entrenar_14b.py train --help

Para cambiar explícitamente la duración, utiliza --epochs:

  python entrenar_14b.py train --epochs 20

Cada ejecución crea outputs/FECHA_train/ o outputs/FECHA_smoke/.
No se lanza ningún entrenamiento al importar el script o instalar dependencias.

6. Resultados y modelo final

Los resultados incluyen training.log, history.jsonl, training_history.json,
training_metrics.json, validation_metrics.json, classification_report.txt,
classification_report.json y validation_predictions.csv. run_config.json
registra configuración, etiquetas, versiones y revisión del modelo base;
command.json registra los argumentos y summary.json el estado y uso de VRAM.

  validation_history.json  Lista del historial de validación por época.
  validation_history.csv   El mismo historial en formato CSV.
  model/                   Modelo de la última época y tokenizador, con attribution_config.json.

Cada entrada del historial incluye epoch, step, balanced_accuracy y timestamp_utc.
balanced_accuracy se expresa en la escala de 0 a 1: 0,75 equivale al 75 %.
Ambos archivos se actualizan en disco tras cada evaluación de fin de época,
por lo que conservan las entradas ya escritas si el entrenamiento se interrumpe.
Una ejecución completa con la configuración predeterminada produce 50 entradas.
La evaluación final no añade otra entrada; sus métricas se guardan en
validation_metrics.json. smoke no genera este historial por época.

model/ contiene pesos de todas las capas, incluidos los pesos directamente
ajustados. No es un adaptador: puede copiarse al equipo de inferencia sin
necesitar además el modelo base original.

Al completar las épocas configuradas, se evalúa y exporta una sola vez el
modelo completo en model/. Los pesos corresponden a la última época, aunque
una época anterior haya obtenido una balanced accuracy superior.
summary.json y attribution_config.json indican model_selection="last_epoch"
y completed_epochs para identificar el modelo exportado.

Un entrenamiento interrumpido debe iniciarse de nuevo: no se dispone de
reanudación ni de estados persistentes del optimizador. El modelo final se
exporta al completar el entrenamiento. Añade --offline a train o smoke si la
caché del modelo base ya está preparada.

Una excepción o Ctrl+C permite registrar el fallo en summary.json. Un apagado
o SIGKILL puede impedir ese guardado; los registros se escriben progresivamente.

7. Predecir con el modelo guardado

Un texto:

  python entrenar_14b.py predict --model-dir outputs/FECHA_train/model --text "Texto que quieres clasificar"

CSV con id,text:

  python entrenar_14b.py predict --model-dir outputs/FECHA_train/model --input ../../data/test.csv --output predicciones.csv

La salida CSV contiene id,model. Se evita sobrescribir un archivo de salida
existente. Las predicciones pertenecen siempre a las 18 etiquetas del modelo.
La precisión se debe valorar mediante las métricas de validación.
La predicción carga el modelo completo con Transformers y restaura los pesos
entrenados FP32 desde los safetensors; ejecuta el cálculo con autocast BF16.

Referencias de implementación y compatibilidad
  https://huggingface.co/Qwen/Qwen2.5-14B
  https://huggingface.co/Qwen/Qwen2.5-14B/blob/main/config.json
  https://pypi.org/project/unsloth/2026.11.4/
  https://pypi.org/project/unsloth-zoo/2026.11.4/
  https://github.com/unslothai/unsloth/blob/main/unsloth/models/loader.py
  https://github.com/unslothai/unsloth/blob/main/unsloth/models/vision.py
  https://github.com/unslothai/unsloth-zoo/blob/main/unsloth_zoo/training_utils.py
  https://huggingface.co/docs/transformers/v4.57.1/en/main_classes/trainer
