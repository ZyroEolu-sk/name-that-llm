"""Historial del lector y métricas por autor, componente y escenario."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, precision_recall_fscore_support


def exportar_historial(registros, salida):
    if not registros:
        return
    # El checkpoint conserva las mediciones hasta el último paso guardado. Al reanudar reconstruimos
    # el CSV y el gráfico desde ese mismo historial.
    tabla = pd.DataFrame(registros).set_index("paso", verify_integrity=True)
    ruta_csv = salida / "history.csv"
    temporal = ruta_csv.with_suffix(".csv.tmp")
    tabla.to_csv(temporal)
    temporal.replace(ruta_csv)

    figura, ejes = plt.subplots(2, 1, sharex=True, figsize=(9, 6), layout="constrained")
    for eje, metrica, titulo in zip(ejes, ["loss", "accuracy"], ["Entropía cruzada", "Aciertos (%)"]):
        escala = 100 if metrica == "accuracy" else 1
        eje.plot(
            tabla.index,
            escala * tabla["train_" + metrica],
            color="#276797",
            marker=".",
            markersize=3,
            label="Entrenamiento · media del intervalo",
        )
        # Solo dibujamos puntos de desarrollo en los pasos donde se evaluaron las 432 respuestas.
        # Cada punto de entrenamiento resume el intervalo desde el guardado anterior.
        dev = tabla["dev_" + metrica].dropna()
        if len(dev):
            eje.plot(
                dev.index,
                escala * dev,
                color="#b24e21",
                marker="o",
                markersize=4,
                label="Desarrollo · 432 respuestas",
            )
        eje.set_ylabel(titulo)
        eje.grid(axis="y", alpha=0.25)
        eje.legend()
    ejes[1].set_ylim(0, 101)
    ejes[1].set_xlabel("Paso de optimización")
    figura.suptitle("Entrenamiento del lector de autor")
    ruta_png = salida / "history.png"
    temporal = ruta_png.with_suffix(".png.tmp")
    try:
        figura.savefig(temporal, format="png", dpi=150)
        temporal.replace(ruta_png)
    finally:
        plt.close(figura)


def guardar_metricas(predicciones, evaluaciones, validation, autores, salida, particion="dev"):
    resumen, por_autor, confusiones = [], [], []
    # Cada comparación usa las mismas 432 respuestas. k indica cuántas respuestas por pregunta
    # estaban disponibles y componente identifica quién hizo la predicción.
    for (k, componente), tabla in evaluaciones.groupby(["disponibles", "componente"], sort=False):
        assert len(tabla) == len(validation)
        real, pred = tabla.model, tabla.prediccion
        # Si reconocemos 15 de los 24 pasajes de un autor, su recall es 15/24. Si le atribuimos 20
        # en total, su precisión es 15/20. F1 combina ambas medidas.
        precision, recall, f1, soporte = precision_recall_fscore_support(
            real, pred, labels=autores.tolist(), zero_division=0
        )
        matriz = confusion_matrix(real, pred, labels=autores.tolist())
        # Cada fila de la matriz representa al autor real y cada columna al predicho. La diagonal
        # cuenta los aciertos. La balanced accuracy promedia el recall de los 18 autores.
        aciertos = int(matriz.trace())
        resumen.append(
            dict(
                disponibles=k,
                componente=componente,
                respuestas=len(tabla),
                aciertos=aciertos,
                accuracy=aciertos / len(tabla),
                balanced_accuracy=balanced_accuracy_score(real, pred),
                precision_macro=precision.mean(),
                recall_macro=recall.mean(),
                f1_macro=f1.mean(),
            )
        )
        por_autor.append(
            pd.DataFrame(
                dict(
                    disponibles=k,
                    componente=componente,
                    autor=autores,
                    respuestas=soporte,
                    veces_predicho=matriz.sum(0),
                    aciertos=matriz.diagonal(),
                    recall=recall,
                    precision=precision,
                    f1=f1,
                )
            )
        )
        if componente == "final":
            confusiones.append(
                pd.DataFrame(matriz, index=autores.rename("autor_real"), columns=autores)
                .assign(disponibles=k)
                .reset_index()
                .set_index(["disponibles", "autor_real"])
            )

    por_componente = pd.DataFrame(resumen).sort_values(["disponibles", "componente"])
    estadisticas_autor = pd.concat(por_autor, ignore_index=True)
    # La tabla corta recoge el sistema final por escenario. Las tablas detalladas permiten seguir un
    # autor concreto y averiguar con qué otro autor se confunde.
    metricas = (
        por_componente.query("componente == 'final'").drop(columns="componente").set_index("disponibles")
    )
    predicciones.to_parquet(salida / f"predicciones_{particion}.parquet", index=False)
    metricas.to_csv(salida / f"metricas_{particion}.csv")
    por_componente.to_csv(salida / f"metricas_por_componente_{particion}.csv", index=False)
    estadisticas_autor.to_csv(salida / f"metricas_por_autor_{particion}.csv", index=False)
    pd.concat(confusiones).sort_index().to_csv(salida / f"confusion_final_{particion}.csv")

    return metricas
