# Atribución con la última capa de Qwen2.5-32B

El 9 de noviembre de 2026 se entrenó un clasificador para identificar cuál de 18 modelos había escrito una respuesta. El clasificador lee el último token válido de la última capa de Qwen2.5-32B. La ejecución completó ocho épocas y recuperó el punto de control de la **época 7**. Este acertó **213 de 540 textos de validación (39,44 %)** y obtuvo un **F1 macro del 38,51 %**. [Abrir el notebook con sus gráficas](../../../notebooks/experimentos/qwen/Qwen_last_layer_last_token/informe.ipynb) · [Resumen de ejecución](outputs/20261109T123209174499Z_train/summary.json)

## Gráficas para otro notebook

Las cuatro gráficas se ven al abrir el notebook. Cada PNG reproduce la imagen incrustada en su celda. La versión SVG permite ampliar etiquetas y ejes conservando la nitidez.

| Gráfica | PNG | SVG |
| --- | --- | --- |
| Evolución del entrenamiento y de la validación | [PNG](figuras/evolucion_entrenamiento.png) | [SVG](figuras/evolucion_entrenamiento.svg) |
| F1 de los 18 modelos | [PNG](figuras/f1_por_modelo.png) | [SVG](figuras/f1_por_modelo.svg) |
| Aciertos y errores por pareja de modelos | [PNG](figuras/matriz_confusion.png) | [SVG](figuras/matriz_confusion.svg) |
| Confianza media frente a frecuencia de acierto | [PNG](figuras/confianza_predicciones.png) | [SVG](figuras/confianza_predicciones.svg) |

Para reutilizar una imagen **sin ejecutar código**, copia `figuras/` junto al notebook de destino y enlázala desde una celda Markdown.

```markdown
![F1 por modelo en la validación de Qwen2.5-32B](figuras/f1_por_modelo.png)
```

Para compartir solo el archivo `.ipynb`, arrastra el PNG a una celda Markdown en modo edición en JupyterLab y guarda el notebook. JupyterLab incrustará la imagen como adjunto.

## Archivos de la ejecución

| Qué puedes consultar | Dónde está |
| --- | --- |
| Reparto por prompt y huellas SHA-256 de los CSV | [Entrenamiento](../../../data/interim/splits/baseline_semilla_42/train.csv), [validación](../../../data/interim/splits/baseline_semilla_42/val.csv), [tres ejemplos de test sin etiqueta](../../../data/raw/competition/test.csv) y [huellas de la ejecución](outputs/20261109T123209174499Z_train/run_config.json) |
| Argumentos del comando, revisión de Qwen, parámetros LoRA y orden de clases | [Comando](outputs/20261109T123209174499Z_train/command.json) y [configuración efectiva](outputs/20261109T123209174499Z_train/run_config.json) |
| Época seleccionada, duración, memoria y métricas globales | [Resumen](outputs/20261109T123209174499Z_train/summary.json), [métricas de entrenamiento](outputs/20261109T123209174499Z_train/training_metrics.json) y [métricas de validación](outputs/20261109T123209174499Z_train/validation_metrics.json) |
| Evolución de pérdidas y métricas hasta la época 8 | [Historial de entrenamiento](outputs/20261109T123209174499Z_train/training_history.json), [eventos con fecha](outputs/20261109T123209174499Z_train/history.jsonl) y [registro de ejecución](outputs/20261109T123209174499Z_train/training.log) |
| Precisión, sensibilidad, F1 y número de ejemplos por clase | [Informe legible](outputs/20261109T123209174499Z_train/classification_report.txt) y [datos del informe](outputs/20261109T123209174499Z_train/classification_report.json) |
| Etiqueta real, clase predicha y 18 probabilidades para cada texto | [Predicciones de la época 7](outputs/20261109T123209174499Z_train/validation_predictions.csv), vinculadas a [los textos de validación](../../../data/interim/splits/baseline_semilla_42/val.csv) mediante `id` |
| Implementación, instrucciones y dependencias del entrenamiento | [Programa de entrenamiento](../../../research/Qwen_last_layer_last_token/entrenar_32b.py), [manual de entrenamiento](../../../research/Qwen_last_layer_last_token/README.txt) y [requisitos del entrenamiento](../../../research/Qwen_last_layer_last_token/requirements.txt) |

El informe se regenera en CPU a partir de los CSV y JSON. Las métricas recalculadas de exactitud, exactitud equilibrada y F1 macro coinciden con el registro del entrenamiento. La entropía cruzada reconstruida con las probabilidades exportadas vale 3,73102 y el evaluador registró 3,73167. [Predicciones](outputs/20261109T123209174499Z_train/validation_predictions.csv) · [Métricas originales](outputs/20261109T123209174499Z_train/validation_metrics.json)

La carpeta del experimento contiene el código, los registros y las predicciones. Los CSV se comparten con los demás experimentos desde la carpeta `data/` de la raíz. Para volver a clasificar textos se necesitan los pesos base de Qwen y el adaptador entrenado. El resumen conserva las rutas del servidor original al adaptador y a los puntos de control, que quedaron fuera de este paquete. [Resumen de la ejecución](outputs/20261109T123209174499Z_train/summary.json)
