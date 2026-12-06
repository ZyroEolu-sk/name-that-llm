# Remoto5 · Atribución con las ocho últimas capas de Qwen2.5-32B

La ejecución del 16 al 17 de noviembre de 2026 acertó **209 de 540 respuestas de validación (38,70 %)**, con un **F1 macro del 38,54 %**. El clasificador combinó los vectores completos del último token de las ocho últimas capas. Las predicciones guardadas corresponden a la época 50, elegida de antemano como época de exportación. La mayor exactitud equilibrada se observó en la época 42 (38,89 %). [Abrir el notebook con las gráficas y los resultados](../../../notebooks/experimentos/qwen/Qwen_last_8_layers_last_token/informe.ipynb)

## Reutilizar las gráficas

El notebook contiene las cuatro imágenes en sus salidas. También puedes copiar un PNG o ampliar un SVG manteniendo la nitidez de líneas y etiquetas.

| Gráfica | PNG | SVG |
| --- | --- | --- |
| Evolución durante las 50 épocas | [PNG](figuras/evolucion_entrenamiento.png) | [SVG](figuras/evolucion_entrenamiento.svg) |
| F1 de los 18 modelos | [PNG](figuras/f1_por_modelo.png) | [SVG](figuras/f1_por_modelo.svg) |
| Matriz de confusión | [PNG](figuras/matriz_confusion.png) | [SVG](figuras/matriz_confusion.svg) |
| Confianza y frecuencia de acierto | [PNG](figuras/confianza_predicciones.png) | [SVG](figuras/confianza_predicciones.svg) |

Para llevar una gráfica a otro notebook sin ejecutar código, arrastra el PNG a una celda Markdown en modo edición de JupyterLab y guarda el notebook. También puedes copiar la carpeta `figuras/` junto al notebook de destino y enlazar la imagen desde Markdown.

```markdown
![Matriz de confusión de remoto5](figuras/matriz_confusion.png)
```

## Consultar la ejecución original

| Qué contiene | Dónde encontrarlo |
| --- | --- |
| Respuestas, etiquetas y reparto por prompt | [Entrenamiento](../../../data/interim/splits/baseline_semilla_42/train.csv) · [Validación](../../../data/interim/splits/baseline_semilla_42/val.csv) · [Tres textos de test](../../../data/raw/competition/test.csv) · [Huellas de la ejecución original](outputs/20261116T180706337455Z_train/run_config.json) |
| Parámetros, clases y representación de 40.960 valores | [Argumentos del comando](outputs/20261116T180706337455Z_train/command.json) · [Configuración efectiva](outputs/20261116T180706337455Z_train/run_config.json) |
| Época exportada, tiempos y memoria | [Resumen de ejecución](outputs/20261116T180706337455Z_train/summary.json) · [Métricas de entrenamiento](outputs/20261116T180706337455Z_train/training_metrics.json) |
| Progreso por paso y evaluación por época | [Historial de entrenamiento](outputs/20261116T180706337455Z_train/training_history.json) · [Exactitud equilibrada por época](outputs/20261116T180706337455Z_train/validation_history.csv) · [Registro de entrenamiento y consola](outputs/20261116T180706337455Z_train/training.log) |
| Métricas finales y resultados por autor | [Métricas de validación](outputs/20261116T180706337455Z_train/validation_metrics.json) · [Informe por clase](outputs/20261116T180706337455Z_train/classification_report.txt) · [Informe por clase en JSON](outputs/20261116T180706337455Z_train/classification_report.json) |
| Modelo real, modelo predicho y probabilidades de cada respuesta | [Predicciones de validación](outputs/20261116T180706337455Z_train/validation_predictions.csv). El campo `id` identifica la respuesta en el CSV de validación. |

La copia local contiene las predicciones y métricas necesarias para reproducir el análisis en CPU. El resumen registra la exportación del adaptador de la época 50 a una ruta del servidor. Para clasificar textos nuevos con esos pesos hacen falta el adaptador original, ausente de esta copia, y la revisión de Qwen indicada en la configuración. [Resumen de ejecución](outputs/20261116T180706337455Z_train/summary.json)

El manual describe el entrenamiento y la predicción. El extractor identifica el último token válido mediante la máscara de atención y concatena los estados de las ocho capas antes de aplicar el clasificador lineal. [Manual de ejecución](../../../research/Qwen_last_8_layers_last_token/README.txt) · [Arquitectura](../../../research/Qwen_last_8_layers_last_token/modelo_ultimas_capas.py) · [Entrenamiento](../../../research/Qwen_last_8_layers_last_token/entrenar_32b.py) · [Dependencias del entrenamiento](../../../research/Qwen_last_8_layers_last_token/requirements.txt)
