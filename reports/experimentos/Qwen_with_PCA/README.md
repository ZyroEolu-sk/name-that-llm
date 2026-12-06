# Qwen_with_PCA · Qwen3-32B con PCA cada ocho capas

Este clasificador atribuye cada respuesta a uno de 18 modelos. Usa `Qwen/Qwen3-32B` y la selección de capas de `remoto5_2`, con el entrenamiento LoRA y el PCA independiente por capa de `remoto6`.

Para cada respuesta toma el último token válido de los bloques **8, 16, 24, 32, 40, 48, 56 y 64**. Antes de entrenar LoRA, ajusta un PCA por bloque con las 2.159 respuestas de entrenamiento. Cada PCA reduce 5.120 valores a 32 componentes. El clasificador concatena las ocho proyecciones y usa esos **256 valores** para puntuar a los 18 candidatos. La validación y la predicción usan las mismas proyecciones. [Arquitectura](../../../research/Qwen_with_PCA/modelo_pca.py)

## Ejecutar

El experimento utiliza los CSV de la carpeta `data/` de la raíz del proyecto. El reparto contiene 2.159 textos de entrenamiento, 540 de validación y tres ejemplos de test. Las huellas SHA-256 de los tres archivos se guardaron con la ejecución. [Entrenamiento](../../../data/interim/splits/baseline_semilla_42/train.csv) · [Validación](../../../data/interim/splits/baseline_semilla_42/val.csv) · [Test de ejemplo](../../../data/raw/competition/test.csv) · [Huellas originales](outputs/20261205T165551777014Z_train/run_config.json)

Las rutas absolutas de los registros archivados se muestran con el nombre actual de la carpeta, `Qwen_with_PCA`.

Desde esta carpeta y con las dependencias de entrenamiento instaladas en el entorno Conda `kaggle`, puedes verificar los datos y entrenar en la GPU.

```bash
conda run -n kaggle python entrenar_32b.py check-data
conda run -n kaggle python entrenar_32b.py train
```

El entrenamiento evalúa 540 respuestas por época, hasta un máximo de ocho épocas. Guarda el adaptador de la época con mayor exactitud equilibrada de validación en `outputs/FECHA_train/adapter/`, junto con el PCA y los índices de capa. El manual incluye la prueba breve en GPU, las pruebas en CPU, la reanudación desde un checkpoint y la predicción con un texto nuevo. [Manual de ejecución](../../../research/Qwen_with_PCA/README.txt)
