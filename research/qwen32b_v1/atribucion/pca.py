"""Representación del último token mediante un PCA por capa del lector."""

import torch
from sklearn.decomposition import PCA
from torch import nn


# hidden_states[0] contiene los embeddings de entrada. Los bloques de Qwen3-32B
# se numeran del 1 al 64 y la salida del último incluye la normalización final.
CAPAS_SELECCIONADAS = (8, 16, 24, 32, 40, 48, 56, 64)
CAPAS = len(CAPAS_SELECCIONADAS)
COMPONENTES = 32


def ultimos_tokens(lector, lote):
    """Extrae el último token válido de las ocho capas seleccionadas, en orden."""
    mascara = lote["attention_mask"].bool()
    if mascara.ndim != 2 or not mascara.any(dim=1).all():
        raise ValueError("Cada texto necesita una máscara con al menos un token válido.")
    posiciones = torch.arange(mascara.shape[1], device=mascara.device).expand_as(mascara)
    ultimos = posiciones.masked_fill(~mascara, -1).amax(dim=1)
    salida = lector(
        input_ids=lote["input_ids"], attention_mask=lote["attention_mask"],
        output_hidden_states=True, use_cache=False, return_dict=True,
    )
    estados = salida.hidden_states
    if estados is None or len(estados) != CAPAS_SELECCIONADAS[-1] + 1:
        raise ValueError("Se esperan los embeddings y los estados de los 64 bloques de Qwen3-32B.")
    filas = torch.arange(mascara.shape[0], device=mascara.device)
    return torch.stack([estados[i][filas, ultimos] for i in CAPAS_SELECCIONADAS], dim=1)


class PCAPorCapa(nn.Module):
    def __init__(self, medias, componentes):
        super().__init__()
        if medias.ndim != 2 or medias.shape[0] != CAPAS or componentes.shape != (
            CAPAS, COMPONENTES, medias.shape[1]
        ):
            raise ValueError("Las dimensiones de las medias y los componentes del PCA son incompatibles.")
        if any(t.dtype != torch.float32 or not t.isfinite().all() for t in (medias, componentes)):
            raise ValueError("El PCA requiere medias y componentes finitos en FP32.")
        self.register_buffer("medias", medias.detach())
        self.register_buffer("componentes", componentes.detach())

    def forward(self, vectores):
        if vectores.ndim != 3 or vectores.shape[1:] != self.medias.shape:
            raise ValueError("Se requiere un vector por capa para cada pasaje.")
        with torch.autocast(device_type=vectores.device.type, enabled=False):
            centrados = vectores.float() - self.medias
            proyecciones = torch.einsum("blh,lkh->blk", centrados, self.componentes)
        return proyecciones.flatten(1)


def ajustar_pca(vectores, semilla):
    """Ajusta las ocho bases sobre los vectores FIT del lector antes del ajuste LoRA."""
    if vectores.device.type != "cpu" or vectores.dtype != torch.float32:
        raise ValueError("Los vectores para ajustar el PCA deben estar en CPU y en FP32.")
    if vectores.ndim != 3 or vectores.shape[1] != CAPAS:
        raise ValueError("Los vectores FIT deben tener forma [pasajes, capas, coordenadas].")
    if min(vectores.shape[0] - 1, vectores.shape[2]) < COMPONENTES:
        raise ValueError(f"El conjunto FIT necesita suficientes pasajes y coordenadas para {COMPONENTES} componentes.")
    medias, componentes = [], []
    for capa in vectores.detach().unbind(dim=1):
        pca = PCA(n_components=COMPONENTES, svd_solver="randomized", random_state=semilla)
        pca.fit(capa.numpy())
        medias.append(torch.from_numpy(pca.mean_))
        componentes.append(torch.from_numpy(pca.components_))
    return PCAPorCapa(torch.stack(medias), torch.stack(componentes))
