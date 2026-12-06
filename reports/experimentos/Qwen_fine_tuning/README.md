# Remoto3 · Ajuste directo de ocho bloques de Qwen2.5-14B

El 16 de noviembre de 2026 se ajustaron los ocho últimos bloques de Qwen2.5-14B para identificar cuál de 18 modelos había escrito cada respuesta. El modelo exportado tras 50 épocas acertó **159 de 540 textos de validación (29,44 %)** y obtuvo un **F1 macro del 27,50 %**. La mayor exactitud equilibrada se observó antes, en la época 13 (30,56 %). [Abrir el notebook con las gráficas y los resultados](../../../notebooks/experimentos/qwen/Qwen_fine_tuning/informe.ipynb)

## Reutilizar las gráficas

El notebook contiene las cuatro imágenes en sus salidas. También puedes abrir los PNG e incorporarlos a otro notebook, o usar los SVG para ampliar las gráficas y conservar el detalle.

| Gráfica | PNG | SVG |
| --- | --- | --- |
| Evolución durante las 50 épocas | [PNG](figuras/evolucion_entrenamiento.png) | [SVG](figuras/evolucion_entrenamiento.svg) |
| F1 de los 18 modelos | [PNG](figuras/f1_por_modelo.png) | [SVG](figuras/f1_por_modelo.svg) |
| Matriz de confusión de las 540 respuestas | [PNG](figuras/matriz_confusion.png) | [SVG](figuras/matriz_confusion.svg) |
| Confianza media y proporción de aciertos por intervalo | [PNG](figuras/confianza_predicciones.png) | [SVG](figuras/confianza_predicciones.svg) |

Para llevar una imagen dentro de otro `.ipynb` sin ejecutar Python, arrastra el PNG a una celda Markdown en modo edición en JupyterLab y guarda el notebook. También puedes copiar la carpeta `figuras/` junto al notebook de destino y enlazar la imagen desde una celda Markdown.

```markdown
![Matriz de confusión de remoto3](figuras/matriz_confusion.png)
```

## Archivos de la ejecución

| Qué contiene | Dónde encontrarlo |
| --- | --- |
| Reparto por prompt y archivos de datos compartidos | [Entrenamiento](../../../data/interim/splits/baseline_semilla_42/train.csv) · [Validación](../../../data/interim/splits/baseline_semilla_42/val.csv) · [Test de tres ejemplos sin etiqueta](../../../data/raw/competition/test.csv) · [Etiquetas y huellas SHA-256](outputs/20261116T121055122684Z_train/run_config.json) |
| Configuración efectiva, revisión de Qwen y pesos entrenables | [Configuración](outputs/20261116T121055122684Z_train/run_config.json) · [Argumentos del comando](outputs/20261116T121055122684Z_train/command.json) · [Auditoría de gradientes](outputs/20261116T121055122684Z_train/gradient_audit.json) |
| Época exportada, tiempos y métricas globales | [Resumen](outputs/20261116T121055122684Z_train/summary.json) · [Entrenamiento](outputs/20261116T121055122684Z_train/training_metrics.json) · [Validación](outputs/20261116T121055122684Z_train/validation_metrics.json) |
| Métricas por paso y por época | [Historial de entrenamiento](outputs/20261116T121055122684Z_train/training_history.json) · [Exactitud equilibrada por época](outputs/20261116T121055122684Z_train/validation_history.csv) |
| Precisión, sensibilidad, F1 y número de ejemplos por clase | [Informe por modelo](outputs/20261116T121055122684Z_train/classification_report.txt) · [Versión JSON](outputs/20261116T121055122684Z_train/classification_report.json) |
| Modelo real, modelo predicho y 18 probabilidades para cada ID de validación | [Predicciones](outputs/20261116T121055122684Z_train/validation_predictions.csv) |
| Desarrollo de la ejecución y exportación en el servidor | [Registro de entrenamiento](outputs/20261116T121055122684Z_train/training.log) |

El servidor exportó el modelo completo y el tokenizador de la época 50. La copia local contiene los registros y las predicciones. Para realizar inferencias nuevas hacen falta los pesos de la carpeta `model/` del servidor, cuya ruta queda documentada en el resumen. El notebook puede regenerar las tablas y las gráficas en CPU con los datos compartidos de `../../data/` y las salidas de este experimento. [Resumen de ejecución](outputs/20261116T121055122684Z_train/summary.json)

El manual describe cómo entrenar y predecir. El script implementa la selección de los ocho bloques y las pruebas comprueban el flujo de entrenamiento. [Manual](../../../research/Qwen_fine_tuning/README.txt) · [Programa](../../../research/Qwen_fine_tuning/entrenar_14b.py) · [Pruebas](../../../research/Qwen_fine_tuning/test_entrenamiento.py) · [Dependencias de entrenamiento](../../../research/Qwen_fine_tuning/requirements.txt)
