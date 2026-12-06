# Remoto5_2 · Atribución con las capas 8 a 64 de Qwen3-32B en pasos de ocho

La ejecución del 4 al 5 de diciembre de 2026 acertó **228 de 540 textos de validación (42,22 %)** y obtuvo un **F1 macro del 41,24 %**. Las predicciones corresponden a la época 50, elegida de antemano para exportar el adaptador. La exactitud equilibrada alcanzó su máximo en la época 42, con 230 aciertos (42,59 %). [Abrir el informe con las tablas y los gráficos](../../../notebooks/experimentos/qwen/Qwen_8_different_layers/informe.ipynb)

## Gráficos

El notebook incluye las cuatro figuras y se puede leer sin ejecutar las celdas. Para reutilizar una figura, descarga el PNG o usa el SVG si necesitas ampliarla.

| Gráfico | PNG | SVG |
| --- | --- | --- |
| Evolución durante las 50 épocas | [PNG](figuras/evolucion_entrenamiento.png) | [SVG](figuras/evolucion_entrenamiento.svg) |
| F1 de los 18 modelos | [PNG](figuras/f1_por_modelo.png) | [SVG](figuras/f1_por_modelo.svg) |
| Matriz de confusión | [PNG](figuras/matriz_confusion.png) | [SVG](figuras/matriz_confusion.svg) |
| Confianza y frecuencia de acierto | [PNG](figuras/confianza_predicciones.png) | [SVG](figuras/confianza_predicciones.svg) |

## Datos de la ejecución

| Contenido | Archivos |
| --- | --- |
| Reparto por prompt y etiquetas reales | [Manifiesto](data/manifest.json) · [Entrenamiento](../../../data/interim/splits/baseline_semilla_42/train.csv) · [Validación](../../../data/interim/splits/baseline_semilla_42/val.csv) · [Test de ejemplo](../../../data/raw/competition/test.csv) |
| Configuración, época exportada y duración | [Configuración efectiva](outputs/20261204T193021791582Z_train/run_config.json) · [Resumen](outputs/20261204T193021791582Z_train/summary.json) |
| Pérdidas y métricas durante el entrenamiento | [Historial completo](outputs/20261204T193021791582Z_train/training_history.json) · [Exactitud equilibrada por época](outputs/20261204T193021791582Z_train/validation_history.csv) |
| Evaluación de la época 50 | [Métricas finales](outputs/20261204T193021791582Z_train/validation_metrics.json) · [Informe por modelo](outputs/20261204T193021791582Z_train/classification_report.txt) · [Predicciones y probabilidades](outputs/20261204T193021791582Z_train/validation_predictions.csv) |

## Arquitectura y entrenamiento

El modelo predeterminado es `Qwen/Qwen3-32B`. El clasificador concatena los vectores del último token válido de las capas **8, 16, 24, 32, 40, 48, 56 y 64** del decoder. Los bloques se cuentan desde 1. Cada vector tiene 5.120 valores, de modo que la cabeza de clasificación recibe 40.960 entradas para atribuir el texto a uno de los 18 modelos. [Configuración oficial](https://huggingface.co/Qwen/Qwen3-32B/blob/main/config.json) · [Arquitectura del clasificador](../../../research/Qwen_8_different_layers/modelo_cada_ocho_capas.py)

Desde esta carpeta, con las dependencias instaladas en el entorno Conda `kaggle`, puedes verificar el reparto de datos en CPU y lanzar el entrenamiento en la GPU.

```bash
conda run -n kaggle python entrenar_32b.py check-data
conda run -n kaggle python entrenar_32b.py train
```

El entrenamiento exporta el adaptador de la última época a `outputs/FECHA_train/adapter/`. Usa este adaptador para predecir con Qwen3. Los adaptadores anteriores pertenecen a la arquitectura Qwen2.5. [Manual de ejecución](../../../research/Qwen_8_different_layers/README.txt)
