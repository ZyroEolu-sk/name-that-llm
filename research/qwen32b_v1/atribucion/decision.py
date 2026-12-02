"""Mezcla de expertos, vetos tipográficos y exportación del modelo final."""

import numpy as np
import pandas as pd
import torch
from .gauss import fit, scores
from .lector import MODELO, REVISION, VENTANA, FIRMA, guardar, crear_cabeza_individual
from .tema import MAX_GRUPO, ajustar_proyeccion, estimar_grupos, escenarios
from .fusion import ajustar_fusion
from .evaluacion import guardar_metricas

PESO_GAUSSIANO = 0.70 / 3


def sumar_gaussiana(logits, vectores, grupos, ajuste):
    """Suma evidencia gaussiana a los pasajes con un grupo aceptado."""
    salida = np.array(logits, dtype=float, copy=True)
    _, indice, cuentas = np.unique(grupos, return_inverse=True, return_counts=True)
    activos = (cuentas[indice] >= 2) & (cuentas[indice] <= MAX_GRUPO)
    if activos.any():
        _, locales = np.unique(indice[activos], return_inverse=True)
        # La cabeza gaussiana usa los h de las respuestas del grupo. Sus 18 logprobabilidades se
        # suman con el peso elegido en el notebook 12.
        evidencia = scores(np.asarray(vectores)[activos], locales, ajuste)
        salida[activos] += PESO_GAUSSIANO * evidencia
    return salida


def aplicar_vetos(textos, logits, clases):
    """Devuelve índices de autor después de los tres vetos, en el orden público."""
    textos = pd.Series(textos, dtype="string").fillna("")
    clases = pd.Index(clases)
    solo_con_raya = clases.isin(["claude-opus-4-6", "claude-opus-5", "glm-5.3", "glm-5.3-flash"])
    reglas = [
        (" — ", ~solo_con_raya),
        ("’", clases.str.startswith(("claude-", "glm-"))),
        ("—", clases.str.startswith("gemini-")),
    ]
    # Partimos del autor mejor puntuado. Si un signo activa un veto contra el candidato actual,
    # elegimos el mejor que siga permitido y pasamos a la siguiente regla.
    pred = logits.argmax(axis=1)
    permitidos = np.ones(logits.shape, dtype=bool)
    for signo, prohibidos in reglas:
        cambiar = textos.str.contains(signo, regex=False).to_numpy(dtype=bool) & prohibidos[pred]
        permitidos &= ~(cambiar[:, None] & prohibidos[None, :])
        filas = cambiar & permitidos.any(axis=1)
        pred[filas] = np.where(permitidos[filas], logits[filas], -np.inf).argmax(axis=1)
    return pred


def predecir_autor_final(textos, vectores, grupos, logits_expertos, ajuste, clases):
    """Predice un autor por pasaje a partir del mismo lote y el mismo orden de clases."""
    logits = np.asarray(logits_expertos)
    if (
        logits.shape != (len(textos), len(clases))
        or len(grupos) != len(textos)
        or len(vectores) != len(textos)
    ):
        raise ValueError("Se necesita una fila por pasaje y una columna por autor.")
    if not np.isfinite(logits).all():
        raise ValueError("Las puntuaciones de los expertos deben ser finitas.")
    contextual = sumar_gaussiana(logits, vectores, grupos, ajuste)
    return pd.Index(clases).take(aplicar_vetos(textos, contextual, clases))


# Centramos las 18 puntuaciones de cada pasaje y las dividimos por su desviación típica para poder
# mezclar expertos con distintas escalas.
def normalizar_fila(x):
    return (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-8)


def combinar(lecturas, datos, fusion, grupos_dev, ajuste_gauss):
    h_validation = lecturas["h_validation"]
    autores, validation = datos.autores, datos.validation
    glm, generativo = datos.glm, datos.generativo
    cabeza_lector = crear_cabeza_individual(h_validation.shape[1], autores).eval()
    # Recuperamos la cabeza aprendida con LoRA para medir cuánto acierta por sí sola. La tabla
    # posterior permite compararla con la cabeza individual reajustada en FIT.
    cabeza_lector.load_state_dict(lecturas["cabeza_autor"])
    with torch.inference_mode():
        logits_lector = cabeza_lector(h_validation).numpy()

    salidas = []
    componentes = []
    for k in grupos_dev:
        x = fusion.logits_dev[k]
        # Sumamos primero a la fusión un cuarto del voto GLM. Estandarizamos ese resultado y el voto
        # generativo 8B por separado, y los combinamos con pesos 90 % y 10 %.
        mezcla = 0.9 * normalizar_fila(x + 0.25 * glm) + 0.1 * normalizar_fila(generativo)
        pred = predecir_autor_final(
            validation.text, h_validation.numpy(), grupos_dev[k], mezcla, ajuste_gauss, autores
        )
        # Guardamos predicciones intermedias sobre los mismos IDs. Podemos comparar así qué autor
        # propone cada componente antes de la decisión final.
        variantes = {
            "lector_lora": logits_lector,
            "individual_fit": fusion.votos_dev.numpy(),
            "fusion_pos": x,
            "experto_glm": glm,
            "experto_8b": generativo,
            "mezcla_expertos": mezcla,
        }
        for nombre, logits in variantes.items():
            componentes.append(
                validation[["id", "model"]].assign(
                    disponibles=k, componente=nombre, prediccion=autores.take(logits.argmax(axis=1))
                )
            )
        salidas.append(validation[["id", "prompt_id", "model"]].assign(disponibles=k, prediccion=pred))
    predicciones = pd.concat(salidas, ignore_index=True)
    componentes.append(predicciones.drop(columns="prompt_id").assign(componente="final"))
    evaluaciones = pd.concat(componentes, ignore_index=True)
    assert not evaluaciones.duplicated(["disponibles", "componente", "id"]).any()
    return predicciones, evaluaciones


def entrenar_decision(datos, lecturas, salida):
    h_train, h_validation = lecturas["h_train"], lecturas["h_validation"]
    preguntas_train = datos.train.prompt_id.to_numpy()
    # Los z sirven para encontrar compañeras. La fusión recibe los h originales y sus residuales, de
    # modo que dos pasajes agrupados pueden acabar con autores distintos.
    proyeccion, z_train, z_dev, umbral = ajustar_proyeccion(h_train, h_validation, preguntas_train)
    grupos_train = estimar_grupos(z_train, umbral, MAX_GRUPO)
    grupos_dev = escenarios(datos.validation, z_dev, umbral)
    fusion = ajustar_fusion(datos, h_train, h_validation, grupos_train, grupos_dev)
    # Aprendemos la parte gaussiana con autores y preguntas conocidos de FIT. En desarrollo usamos
    # grupos estimados y mantenemos fijo ese ajuste.
    ajuste_gauss = fit(h_train.numpy(), datos.y_train.numpy(), preguntas_train, {"d": 128})
    ajuste_gauss["T1"] = ajuste_gauss["Tg"] = 3.0
    predicciones, evaluaciones = combinar(lecturas, datos, fusion, grupos_dev, ajuste_gauss)
    param_gauss = {
        k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v for k, v in ajuste_gauss.items()
    }
    # El checkpoint reúne las partes aprendidas y el orden de sus entradas. La revisión identifica
    # el lector base y el vocabulario POS indica qué representa cada índice gramatical.
    modelo = {k: lecturas[k] for k in ("adaptadores", "cabeza_autor", "lora")}
    modelo.update(
        modelo_base=MODELO,
        revision=REVISION,
        firma=FIRMA,
        ventana=VENTANA,
        autores=datos.autores.tolist(),
        ancho_lector=h_train.shape[1],
        proyeccion=proyeccion.state_dict(),
        umbral=umbral,
        max_grupo=MAX_GRUPO,
        individual=fusion.individual.state_dict(),
        fusion=fusion.red.state_dict(),
        ancho_base=fusion.ancho_base,
        ancho_auxiliar=datos.aux_train.shape[1],
        ramas=datos.nombres,
        ramas_activas=datos.elegidas,
        limites=datos.limites.tolist(),
        vocabulario_pos=datos.vocabulario_pos,
        gauss=param_gauss,
        peso_glm=0.25,
        peso_generativo=0.1,
        peso_gauss=PESO_GAUSSIANO,
        vetos="cuaderno13_seccion5",
    )
    ruta_final = salida / "modelo_final.pt"
    guardar(ruta_final, modelo)
    verificado = torch.load(ruta_final, map_location="cpu", weights_only=True)
    assert (
        verificado["autores"] == datos.autores.tolist()
        and verificado["adaptadores"].keys() == modelo["adaptadores"].keys()
    )
    for nombre in ("fusion", "individual", "proyeccion"):
        for clave, peso in modelo[nombre].items():
            torch.testing.assert_close(verificado[nombre][clave], peso)
    return guardar_metricas(predicciones, evaluaciones, datos.validation, datos.autores, salida)
