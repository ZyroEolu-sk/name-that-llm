"""Mezcla de expertos, vetos tipográficos y exportación del modelo final."""

import numpy as np
import pandas as pd
import torch
from .gauss import fit, scores
from .lector import MODELO, REVISION, VENTANA, guardar, crear_cabeza_individual
from .tema import MAX_GRUPO, ajustar_proyeccion, crear_proyeccion_tematica, estimar_grupos, escenarios
from .fusion import EstiloPOS, FusionConRamas, ajustar_fusion
from .evaluacion import guardar_metricas

PESO_GAUSSIANO = 0.70 / 3


def cargar_cabezas_decision(modelo):
    """Reconstruye en CPU las tres redes que intervienen en la decisión."""
    ancho = modelo["proyeccion"]["weight"].shape[1]
    normalizar = modelo.get("batch_norm_cabezas", False)
    individual = crear_cabeza_individual(ancho, modelo["autores"], normalizar=normalizar)
    individual.load_state_dict(modelo["individual"])
    proyeccion = crear_proyeccion_tematica(ancho, modelo["proyeccion"]["weight"].shape[0])
    proyeccion.load_state_dict(modelo["proyeccion"])
    fusion = FusionConRamas(modelo["ancho_base"], modelo["ancho_auxiliar"], normalizar=normalizar)
    fusion.encoder_pos = EstiloPOS(len(modelo["vocabulario_pos"]) + 2)
    fusion.proyectar_pos = torch.nn.Linear(fusion.encoder_pos.dimension, 64, bias=False)
    fusion.load_state_dict(modelo["fusion"])
    return individual.eval(), proyeccion.eval(), fusion.eval()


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


def resolver_vetos(textos, logits, clases):
    """Devuelve el ganador, sus alternativas efectivas y los cambios de candidato."""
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
    ultimo_con_candidatos = permitidos.copy()
    cambios = []
    for signo, prohibidos in reglas:
        cambiar = textos.str.contains(signo, regex=False).to_numpy(dtype=bool) & prohibidos[pred]
        permitidos &= ~(cambiar[:, None] & prohibidos[None, :])
        filas = cambiar & permitidos.any(axis=1)
        antes = pred[filas]
        pred[filas] = np.where(permitidos[filas], logits[filas], -np.inf).argmax(axis=1)
        # Si una regla agotara las opciones, el evaluador conservaría el ganador
        # anterior. Su rival procede de la última comparación efectiva.
        ultimo_con_candidatos[filas] = permitidos[filas]
        cambios.append((signo, np.flatnonzero(filas), antes, pred[filas]))
    return pred, ultimo_con_candidatos, cambios


def aplicar_vetos(textos, logits, clases):
    """Devuelve índices de autor después de los tres vetos, en el orden público."""
    return resolver_vetos(textos, logits, clases)[0]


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


def mezclar_expertos(logits_fusion, glm, generativo):
    return 0.9 * normalizar_fila(logits_fusion + 0.25 * glm) + 0.1 * normalizar_fila(generativo)


def combinar(lecturas, datos, fusion, grupos_dev, ajuste_gauss):
    return combinar_predicciones(
        lecturas["h_validation"], lecturas["cabeza_autor"], datos.autores, datos.validation,
        datos.glm, datos.generativo, fusion.logits_dev, fusion.votos_dev, grupos_dev, ajuste_gauss
    )


def combinar_predicciones(h_validation, estado_cabeza, autores, validation, glm, generativo,
                          logits_fusion, votos_individuales, grupos_dev, ajuste_gauss):
    """Combina los expertos con la receta fija para cualquier partición etiquetada."""
    cabeza_lector = crear_cabeza_individual(h_validation.shape[1], autores).eval()
    # Recuperamos la cabeza aprendida con LoRA para medir cuánto acierta por sí sola. La tabla
    # posterior permite compararla con la cabeza individual reajustada en FIT.
    cabeza_lector.load_state_dict(estado_cabeza)
    with torch.inference_mode():
        logits_lector = cabeza_lector(h_validation).numpy()

    salidas = []
    componentes = []
    for k in grupos_dev:
        x = logits_fusion[k]
        # Sumamos primero a la fusión un cuarto del voto GLM. Estandarizamos ese resultado y el voto
        # generativo 8B por separado, y los combinamos con pesos 90 % y 10 %.
        mezcla = mezclar_expertos(x, glm, generativo)
        pred = predecir_autor_final(
            validation.text, h_validation.numpy(), grupos_dev[k], mezcla, ajuste_gauss, autores
        )
        # Guardamos predicciones intermedias sobre los mismos IDs. Podemos comparar así qué autor
        # propone cada componente antes de la decisión final.
        variantes = {
            "lector_lora": logits_lector,
            "individual_fit": votos_individuales.numpy(),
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
    modelo = {k: lecturas[k] for k in ("adaptadores", "cabeza_autor", "lora", "pca")}
    modelo.update(
        modelo_base=MODELO,
        revision=REVISION,
        firma=lecturas["firma"],
        ventana=VENTANA,
        autores=datos.autores.tolist(),
        ancho_lector=h_train.shape[1],
        proyeccion=proyeccion.state_dict(),
        umbral=umbral,
        max_grupo=MAX_GRUPO,
        batch_norm_cabezas=True,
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
    for nombre in ("pca", "fusion", "individual", "proyeccion"):
        for clave, peso in modelo[nombre].items():
            torch.testing.assert_close(verificado[nombre][clave], peso)
    return guardar_metricas(predicciones, evaluaciones, datos.validation, datos.autores, salida)
