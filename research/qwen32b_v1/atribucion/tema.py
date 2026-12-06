"""Proyección temática, agrupación por lote y residual de cada pasaje."""

import numpy as np
import torch
from sklearn.cluster import AgglomerativeClustering

MAX_GRUPO = 18


def crear_proyeccion_tematica(entrada, salida):
    """Crea la transformación afín entre el vector individual y el espacio temático."""
    return torch.nn.Linear(entrada, salida)


def vector_tematico(h, proyeccion):
    """Proyecta cada respuesta y normaliza su vector temático a longitud uno."""
    return torch.nn.functional.normalize(proyeccion(h), dim=-1)


def entrenar_tema(h, preguntas, dimension_tema):
    torch.manual_seed(44)
    rng = np.random.default_rng(44)
    # De las 96 preguntas FIT usamos 72 para aprender la proyección y reservamos 24 para escoger el
    # umbral de similitud.
    separadas = rng.permutation(np.unique(preguntas))
    ajuste = np.flatnonzero(np.isin(preguntas, separadas[24:]))
    calibrar = np.flatnonzero(np.isin(preguntas, separadas[:24]))
    proyeccion = crear_proyeccion_tematica(h.shape[1], dimension_tema)
    opt = torch.optim.AdamW(proyeccion.parameters(), lr=0.003)
    for paso in range(80):
        elegidas = rng.choice(np.unique(preguntas[ajuste]), 12, replace=False)
        indices = np.concatenate(
            [rng.choice(np.flatnonzero(preguntas == p), 4, replace=False) for p in elegidas]
        )
        # h representa el pasaje y z es su proyección normalizada. En cada paso comparamos 48
        # respuestas: cuatro por cada una de doce preguntas.
        z = vector_tematico(h[indices], proyeccion)
        similares = torch.tensor(preguntas[indices, None] == preguntas[None, indices])
        # Las otras tres respuestas a la misma pregunta son los positivos de cada fila. Excluimos la
        # comparación de una respuesta consigo misma.
        similares.fill_diagonal_(False)
        logits = (z @ z.T / 0.08).masked_fill(torch.eye(len(indices), dtype=torch.bool), -torch.inf)
        perdida = -logits.log_softmax(1)[similares].mean()
        opt.zero_grad()
        perdida.backward()
        opt.step()
    return proyeccion, calibrar


def parejas(z, preguntas):
    # Tomamos cada pareja una vez. Como z tiene longitud uno, su producto escalar es la similitud
    # coseno.
    a, b = np.triu_indices(len(z), 1)
    return (z @ z.T)[a, b], preguntas[a] == preguntas[b]


def f1_pares(similitudes, verdad, umbral):
    pred = similitudes > umbral
    return 2 * (pred & verdad).sum() / max(1, pred.sum() + verdad.sum())


def ajustar_proyeccion(h_train, h_validation, preguntas_train):
    proyeccion, calibrar = entrenar_tema(h_train, preguntas_train, h_train.shape[1])
    with torch.no_grad():
        z_train = vector_tematico(h_train, proyeccion).numpy()
        z_validation = vector_tematico(h_validation, proyeccion).numpy()
    sim, verdad = parejas(z_train[calibrar], preguntas_train[calibrar])
    # Probamos 43 cortes con las 24 preguntas de calibración de FIT. Elegimos el que mejor recupera
    # parejas reales según F1.
    umbral = float(max(np.linspace(-0.1, 0.95, 43), key=lambda t: f1_pares(sim, verdad, t)))
    return proyeccion, z_train, z_validation, umbral


def estimar_grupos(z, umbral, max_grupo):
    """Agrupa por coseno y enlace completo. Devuelve un identificador por fila."""
    z = np.asarray(z)
    if z.ndim != 2 or not -1 <= umbral <= 1 or max_grupo < 2:
        raise ValueError(
            "Se necesitan una matriz temática, un umbral válido y capacidad para dos respuestas."
        )
    # Cada fila comienza en su propio grupo. Solo cambiamos su identificador si encontramos un grupo
    # aceptado de entre 2 y 18 miembros.
    grupos = np.arange(len(z))
    utilizables = np.flatnonzero(np.isfinite(z).all(axis=1) & np.any(z != 0, axis=1))
    if len(utilizables) < 2:
        return grupos

    # Con enlace completo, la pareja más distante decide si dos grupos pueden unirse. Una única
    # pareja muy parecida no basta para unirlos.
    agrupador = AgglomerativeClustering(
        n_clusters=None, linkage="complete", metric="cosine", distance_threshold=1 - umbral
    )
    etiquetas = agrupador.fit_predict(z[utilizables])
    for etiqueta in np.unique(etiquetas):
        miembros = utilizables[etiquetas == etiqueta]
        if 2 <= len(miembros) <= max_grupo:
            grupos[miembros] = miembros.min()
    return grupos


def preparar_contexto(h, grupos):
    """Devuelve [h, h − media], tamaño del grupo y máscara de la ruta contextual."""
    if h.ndim != 2 or len(grupos) != h.shape[0] or h.shape[0] == 0:
        raise ValueError("Se necesita un grupo por fila en un lote de vectores no vacío.")
    etiquetas = torch.as_tensor(grupos, device=h.device)
    if etiquetas.ndim != 1:
        raise ValueError("Los identificadores de grupo deben formar una sola columna.")
    _, indice, cantidades = torch.unique(etiquetas, return_inverse=True, return_counts=True)
    # Cada respuesta contribuye a la suma de su grupo, incluida ella misma.
    sumas = h.new_zeros(len(cantidades), h.shape[1]).index_add(0, indice, h)
    medias = sumas / cantidades[:, None]
    # Ejemplo con una coordenada: si dos pasajes valen 2 y 6, la media es 4 y los residuales son −2
    # y +2. La fusión recibe h y también esa diferencia.
    residual = h - medias[indice]
    tamanos = cantidades[indice]
    return torch.cat([h, residual], dim=1), tamanos, tamanos > 1


def lotes_por_escenario(validation):
    # Aquí conocemos las preguntas reales para simular cuántas compañeras llegan juntas. Después el
    # agrupador recibe exclusivamente los vectores z del lote.
    preguntas = validation.prompt_id.to_numpy()
    generador = np.random.default_rng(44)
    por_pregunta = [generador.permutation(np.flatnonzero(preguntas == p)) for p in np.unique(preguntas)]

    # Con k=1 llega un pasaje aislado. Con k=2 mezclamos dos respuestas de cada pregunta en un lote
    # y el modelo debe encontrar las parejas.
    def lotes_de_escenario(k):
        if k == 1:
            return [np.array([i]) for i in range(len(validation))]
        return [
            np.concatenate([filas_p[inicio : inicio + k] for filas_p in por_pregunta])
            for inicio in range(0, 18, k)
        ]

    return {k: lotes_de_escenario(k) for k in (1, 2, 3, 18)}


def escenarios(validation, z_validation, umbral):
    def grupos_del_escenario(lotes):
        grupos = np.full(len(validation), -1)
        for indices in lotes:
            locales = estimar_grupos(z_validation[indices], umbral, MAX_GRUPO)
            # El identificador local es la posición de un miembro; este índice lo vuelve único en validation.
            grupos[indices] = indices[locales]
        assert (grupos >= 0).all()
        return grupos

    return {k: grupos_del_escenario(lotes) for k, lotes in lotes_por_escenario(validation).items()}
