"""Cabezas individuales fuera de pliegue y fusión de contexto, estilo y POS."""

from dataclasses import dataclass
import numpy as np
import torch
from sklearn.model_selection import GroupKFold
from torch import nn
from .lector import crear_cabeza_individual
from .tema import preparar_contexto

PASOS = 24
TASA = 0.001
SEMILLA = 44


@dataclass
# Al salir de la fusión guardamos dos cabezas y sus resultados. «votos_dev» son los logits
# individuales y «logits_dev[k]» incorpora el contexto disponible en el escenario k.
class Fusion:
    individual: nn.Module
    red: nn.Module
    logits_dev: dict
    votos_dev: torch.Tensor
    ancho_base: int


def ajustar_cabeza(entradas, objetivos, autores):
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(SEMILLA)
        # Esta cabeza aprende sobre vectores h ya calculados. En este ajuste el gradiente actualiza
        # los pesos de la cabeza.
        cabeza = crear_cabeza_individual(entradas.shape[1], autores, normalizar=True)
        optimizador = torch.optim.AdamW(cabeza.parameters(), lr=TASA)
        for _ in range(PASOS):
            optimizador.zero_grad()
            nn.functional.cross_entropy(cabeza(entradas), objetivos).backward()
            optimizador.step()
    return cabeza.eval()


def votos_individuales(h_train, h_validation, datos):
    train, autores, y_train = datos.train, datos.autores, datos.y_train
    votos_train = torch.full((len(train), len(autores)), torch.nan)
    veces = np.zeros(len(train), dtype=int)
    prompts_train = train.prompt_id.to_numpy()
    # Dejamos fuera preguntas completas. Por ejemplo, si apartamos una pregunta sobre lluvia, todas
    # sus respuestas reciben votos de una cabeza ajustada con otras preguntas.
    for entrenar, apartar in GroupKFold(n_splits=6).split(h_train, groups=prompts_train):
        assert set(prompts_train[entrenar]).isdisjoint(prompts_train[apartar])
        assert len(y_train[entrenar].unique()) == len(autores)
        individual = ajustar_cabeza(h_train[entrenar], y_train[entrenar], autores)
        with torch.no_grad():
            # Cada fila recibe sus 18 puntuaciones una sola vez en el pliegue que le corresponde.
            # Después reunimos esas filas para entrenar la fusión.
            votos_train[apartar] = individual(h_train[apartar])
        veces[apartar] += 1
    assert (veces == 1).all() and torch.isfinite(votos_train).all()

    # Para puntuar validation podemos aprovechar todas las respuestas de train.
    individual = ajustar_cabeza(h_train, y_train, autores)
    with torch.no_grad():
        votos_validation = individual(h_validation)
    return individual, votos_train, votos_validation


def entradas_contextuales(h, grupos, individuales):
    """Forma una fila por respuesta en el orden [h, residual, logits individuales, log(n)]."""
    if individuales.ndim != 2 or individuales.shape[0] != h.shape[0]:
        raise ValueError("Cada respuesta necesita su fila de puntuaciones individuales.")
    vistas, tamanos, ruta = preparar_contexto(h, grupos)
    log_tamano = tamanos.to(h).log().unsqueeze(1)
    return torch.cat((vistas, individuales, log_tamano), dim=1), ruta


# Cada etiqueta gramatical recibe un vector aprendido de 32 coordenadas. Añadimos su posición para
# conservar el orden de las etiquetas de un pasaje.
class EstiloPOS(nn.Module):
    def __init__(self, num_etiquetas, dimension=32):
        super().__init__()
        self.dimension = dimension
        self.etiqueta = nn.Embedding(num_etiquetas, dimension, padding_idx=0)
        frecuencia = 10000.0 ** (-torch.arange(0, dimension, 2).float() / dimension)
        self.register_buffer("frecuencia", frecuencia)
        self.mezclar = nn.Linear(dimension, dimension)
        self.atencion = nn.Linear(dimension, 1, bias=False)

    def forward(self, ids):
        validos = ids.ne(0)
        fase = torch.arange(ids.shape[1], device=ids.device)[:, None] * self.frecuencia
        posicion = torch.stack([fase.sin(), fase.cos()], dim=-1).flatten(1)
        estados = torch.tanh(self.mezclar(self.etiqueta(ids) + posicion))
        # Aprendemos cuánto pesa cada posición. Con la máscara excluimos el relleno y con la suma
        # ponderada obtenemos un solo vector de estilo por pasaje.
        importancia = self.atencion(estados).squeeze(-1)
        importancia = importancia.masked_fill(~validos, torch.finfo(importancia.dtype).min)
        pesos = importancia.softmax(dim=1) * validos
        return (estados * pesos.unsqueeze(-1)).sum(1)


class FusionConRamas(nn.Module):
    def __init__(self, ancho_base, ancho_auxiliar, *, normalizar=True):
        super().__init__()
        self.entrada = nn.Linear(ancho_base, 64, bias=not normalizar)
        self.normalizacion = nn.BatchNorm1d(64, momentum=1.0) if normalizar else nn.Identity()
        self.oculta = nn.Sequential(nn.GELU(), nn.Dropout(0.15), nn.Linear(64, 18))
        self.pesos_auxiliares = nn.Parameter(torch.zeros(64, ancho_auxiliar))

    def forward(self, base, auxiliar, pos=None):
        # En las mismas 64 unidades combinamos el contenido y el residual del grupo, las
        # puntuaciones individuales, log(n), las ramas de estilo y, cuando se aporta, la secuencia
        # POS. De aquí salen los 18 logits de autor.
        oculto = self.entrada(base) + nn.functional.linear(auxiliar, self.pesos_auxiliares)
        if pos is not None:
            oculto = oculto + self.proyectar_pos(self.encoder_pos(pos))
        return self.oculta(self.normalizacion(oculto))


def ajustar_fusion(datos, h_train, h_validation, grupos_train, grupos_dev):
    individual, votos_train, votos_validation = votos_individuales(h_train, h_validation, datos)
    base_train, ruta_train = entradas_contextuales(h_train, grupos_train, votos_train)
    if not ruta_train.any():
        raise ValueError("El umbral FIT no ha producido ningún grupo válido para entrenar la fusión.")
    # Los límites vienen de datos.py. Multiplicar por la máscara conserva los bloques elegidos y
    # pone a cero las columnas de la rama «funcionales».
    mascara = torch.zeros(datos.aux_train.shape[1])
    for i, nombre in enumerate(datos.nombres):
        if nombre in datos.elegidas:
            mascara[datos.limites[i] : datos.limites[i + 1]] = 1

    torch.manual_seed(44)
    red = FusionConRamas(base_train.shape[1], datos.aux_train.shape[1])
    with torch.random.fork_rng(devices=[]):
        red.encoder_pos = EstiloPOS(len(datos.vocabulario_pos) + 2)
        red.proyectar_pos = nn.Linear(red.encoder_pos.dimension, 64, bias=False)
        nn.init.zeros_(red.proyectar_pos.weight)
    opt = torch.optim.AdamW(red.parameters(), lr=TASA)
    # Entrenamos esta cabeza con las filas que tienen compañeras aceptadas. Cada fila mantiene como
    # objetivo su propio autor, incluso si comparte grupo.
    x, extra = base_train[ruta_train], (datos.aux_train * mascara)[ruta_train]
    pos, objetivos = datos.pos_fit[ruta_train], datos.y_train[ruta_train]
    for _ in range(PASOS):
        opt.zero_grad()
        nn.functional.cross_entropy(red(x, extra, pos), objetivos).backward()
        opt.step()
    red.eval()
    logits_dev = logits_contextuales(red, h_validation, grupos_dev, votos_validation,
                                     datos.aux_validation * mascara, datos.pos_validation)
    return Fusion(individual, red, logits_dev, votos_validation, base_train.shape[1])



def logits_contextuales(red, h, grupos_por_escenario, votos, aux, pos):
    """Aplica la misma ruta individual o contextual en validación y test."""
    logits_dev = {}
    with torch.no_grad():
        for k, grupos in grupos_por_escenario.items():
            base, ruta = entradas_contextuales(h, grupos, votos)
            # Para un pasaje aislado conservamos la predicción individual en esta fase. Sustituimos
            # las puntuaciones de las filas con contexto y enviamos el conjunto a decision.py.
            logits = votos.clone()
            if ruta.any():
                logits[ruta] = red(
                    base[ruta], aux[ruta], pos[ruta]
                )
            logits_dev[k] = logits.numpy()
    return logits_dev
