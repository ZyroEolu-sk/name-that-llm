Qwen_with_PCA · Atribución con Qwen3-32B, LoRA y PCA en capas espaciadas de ocho en ocho

Para trasladar el experimento a otro equipo, conserva experimentos/Qwen_with_PCA/
y los tres CSV de la carpeta data/ bajo la misma raíz del proyecto. Desde el
directorio del experimento, las rutas son las siguientes.

  ../../data/splits/train.csv   2.159 textos de entrenamiento.
  ../../data/splits/val.csv     540 textos de validación.
  ../../data/test.csv           3 ejemplos del test oficial.

Los prompts de entrenamiento y validación son disjuntos. El objetivo es
predecir cuál de 18 modelos escribió cada texto.

Representación de cada texto

1. El tokenizador conserva hasta 768 tokens. La máscara de atención identifica
   el último token válido de cada texto, incluso con padding en el lote.
2. El extractor toma el vector de ese token en las capas 8, 16, 24, 32, 40,
   48, 56 y 64 de Qwen3-32B, contando los bloques desde 1. En Transformers,
   hidden_states[0] contiene los embeddings de entrada y hidden_states[8] es
   la salida del bloque 8. Para un Qwen3 de otra profundidad, recorre los
   múltiplos de ocho e incluye la capa final una sola vez. El modelo debe
   tener al menos ocho capas. El último estado incluye la normalización
   final de Qwen. En Qwen3-32B cada vector tiene 5.120 valores.
3. Antes de entrenar LoRA, el programa hace una pasada con el modelo base en
   modo evaluación sobre train. Ajusta ocho PCA centrados e independientes
   mediante SVD aleatorizada con la semilla de la ejecución (42 por defecto).
4. Durante el entrenamiento, cada vector se centra con la media de su capa y
   se proyecta sobre los ejes de esa capa. Las ocho proyecciones se concatenan.
   Con 32 componentes por capa, la cabeza lineal recibe 256 valores y produce
   18 logits. Se entrenan los parámetros LoRA y la cabeza. Las medias y los
   ejes PCA quedan fijos desde el ajuste inicial y se usan también al validar
   y al predecir.

Preparación

Ejecuta los comandos desde experimentos/Qwen_with_PCA/. Para el modelo 32B, la configuración
está pensada para una GPU NVIDIA de 80 GB con PyTorch y CUDA
compatibles. Reserva unos 100 GB de disco para pesos, adaptadores y
checkpoints. La calibración almacena en RAM los vectores del último token
de train (unos 337 MiB con el reparto general), además de la memoria de
trabajo del PCA. El modelo base se descarga en models/hf_cache/ en el
primer uso. Si ya tienes una caché, indica su ruta con --cache-dir.

  conda activate kaggle
  python -m pip install -r requirements.txt
  python entrenar_32b.py check-data

Las pruebas de la arquitectura y del flujo de entrenamiento crean modelos
pequeños en CPU.

  python -m unittest discover -s . -p 'test_*.py' -v

Prueba breve con el modelo elegido

  python entrenar_32b.py smoke

Con el reparto general, smoke ajusta los PCA con 36 textos de train, ejecuta
dos pasos de optimizador y evalúa 18 textos de validación. Utiliza esta prueba
para comprobar la carga y el uso de memoria en la GPU de destino.

Entrenamiento y predicción

  python entrenar_32b.py train

Para elegir el número de componentes por capa, usa --pca-components.

  python entrenar_32b.py train --pca-components 64

El máximo es el menor entre el ancho de la capa y el número de textos de
calibración menos uno. El mínimo es 1. Con el reparto general,
el máximo es 2.158 en train y 35 en smoke. Con 64 componentes el clasificador
recibe 512 valores por texto.

La configuración de entrenamiento de Qwen_with_PCA usa LoRA de rango 16, acumulación de
16 pasos con lote de 1, hasta 8 épocas y parada tras 2 evaluaciones sin mejora.
La mejor época se selecciona por balanced accuracy de validación. Cada
ejecución crea un directorio en outputs/. El informe por clase, las métricas y
las probabilidades por texto quedan en el directorio de entrenamiento.

Sustituye FECHA_train por el nombre de la ejecución. Puedes reanudar con los
mismos argumentos de entrenamiento añadiendo la ruta de un checkpoint.

  python entrenar_32b.py train --resume-from-checkpoint outputs/FECHA_train/checkpoints/checkpoint-N

Conserva el directorio de entrenamiento al reanudar. Contiene run_config.json
y layer_pca.safetensors con las capas seleccionadas, sus medias y sus bases. Para predecir,
utiliza la carpeta adapter/ de la mejor época. Incluye el adaptador LoRA,
la cabeza, el tokenizador, una copia del PCA y los metadatos para recuperar
la revisión exacta de Qwen. La recarga comprueba los índices de capa y el SHA256 del PCA.

  python entrenar_32b.py predict --adapter outputs/FECHA_train/adapter --text "Texto que quieres clasificar"
  python entrenar_32b.py predict --adapter outputs/FECHA_train/adapter --input ../../data/test.csv --output predicciones.csv

El CSV de salida contiene las columnas id y model. Al predecir en otro equipo
con la caché vacía, añade --allow-download para recuperar los pesos base.

Influencia de cada fragmento en una decisión

Con el adaptador entrenado y la misma caché de Qwen, ejecuta desde experimentos/Qwen_with_PCA/
el siguiente comando para generar un único HTML con todos los textos.

  python explicar_texto.py --adapter outputs/FECHA_train/adapter --output explicaciones_validacion.html

El script une validation_predictions.csv de la ejecución con ../../data/splits/val.csv por ID.
Puedes elegir otras rutas con --predicciones y --val-csv. Carga Qwen una vez y
muestra el progreso en la terminal. Cada texto requiere una inferencia completa
y otra por cada fragmento que se pueda retirar. Por defecto los fragmentos son de
hasta cuatro palabras. Usa --palabras 1 para medirlas de una en una.

Abre el HTML y busca un ID, un prompt, un modelo o una parte del texto. También
puedes filtrar por aciertos o errores. Cada ficha muestra el modelo real y la
predicción guardada. En un acierto la compara con la segunda opción del CSV.
En un error la compara con el modelo real. La pareja se mantiene fija durante
todas las oclusiones. En «Ver valores por fragmento» se muestran el margen sin
el fragmento y la diferencia entre el margen original y ese nuevo margen.

Para explicar sólo una respuesta de validación puedes indicar su ID.

  python explicar_texto.py --adapter outputs/FECHA_train/adapter --id-val 0041ac86ee93 --output explicacion.html

Para un texto propio, usa --text "Tu texto" y, si conoces su autor, --modelo-real.
Si se desconoce, se comparan las dos clases con mayor logit. En los informes
individuales puedes elegir una pareja concreta con --objetivo y --rival.
