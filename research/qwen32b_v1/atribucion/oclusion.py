"""Márgenes de la decisión final al sustituir la lectura Qwen de un único pasaje."""

import numpy as np
import torch

from .decision import (
    PESO_GAUSSIANO, cargar_cabezas_decision, mezclar_expertos, resolver_vetos, sumar_gaussiana,
)
from .fusion import entradas_contextuales, logits_contextuales
from .gauss import group_logpost, transform
from .tema import MAX_GRUPO, escenarios, estimar_grupos, lotes_por_escenario, vector_tematico


class MotorOclusion:
    @torch.inference_mode()
    def __init__(self, modelo, filas, h, aux, pos, glm, generativo):
        self.individual, self.proyeccion, self.fusion = cargar_cabezas_decision(modelo)
        self.h, self.aux, self.pos = h, aux, pos
        self.glm, self.generativo = glm, generativo
        self.umbral = modelo["umbral"]
        self.gauss = {k: v.numpy() if torch.is_tensor(v) else v for k, v in modelo["gauss"].items()}
        self.u = transform(h.numpy(), self.gauss)
        self.z = vector_tematico(h, self.proyeccion).numpy()
        self.votos = self.individual(h)

        # Cada pasaje conserva los compañeros disponibles del evaluador. Solo
        # su pertenencia al grupo temático puede cambiar al retirar palabras.
        self.lotes = [{} for _ in range(len(filas))]
        for k, lotes in lotes_por_escenario(filas).items():
            for indices in lotes:
                for local, i in enumerate(indices):
                    self.lotes[i][k] = (indices, local)

        grupos = escenarios(filas, self.z, self.umbral)
        logits = logits_contextuales(self.fusion, h, grupos, self.votos, aux, pos)
        autores = modelo["autores"]
        self._originales = [{} for _ in range(len(filas))]
        self._pares = {}
        for k, grupos_k in grupos.items():
            mezcla = mezclar_expertos(logits[k], glm, generativo)
            puntuaciones = sumar_gaussiana(mezcla, h.numpy(), grupos_k, self.gauss)
            if not np.isfinite(puntuaciones).all():
                raise ValueError(f"Puntuaciones originales no finitas en el escenario {k}.")
            pred, permitidos, cambios = resolver_vetos(filas.text, puntuaciones, autores)
            permitidos[np.arange(len(filas)), pred] = False
            if not permitidos.any(axis=1).all():
                raise ValueError(f"Falta un rival admisible en el escenario {k}.")
            rival = np.where(permitidos, puntuaciones, -np.inf).argmax(axis=1)
            self._pares[k] = np.column_stack((pred, rival))
            for i, (a, b) in enumerate(self._pares[k]):
                self._originales[i][k] = dict(
                    predicho=autores[a], rival=autores[b],
                    margen=float(puntuaciones[i, a] - puntuaciones[i, b]), vetos=[],
                )
            for signo, indices, antes, despues in cambios:
                for i, a, b in zip(indices, antes, despues):
                    veto = dict(signo=signo, antes=autores[a], despues=autores[b])
                    self._originales[i][k]["vetos"].append(veto)

    def originales(self, i):
        """Predicción, rival, margen previo a los vetos y reglas efectivas por escenario."""
        return self._originales[i]

    def _puntuar_grupo(self, i, miembros, h_nuevo, voto, u_nuevo):
        j = np.searchsorted(miembros, i)
        lecturas = self.h[miembros]
        lecturas[j] = h_nuevo
        votos = self.votos[miembros]
        votos[j] = voto
        base, _ = entradas_contextuales(lecturas, np.zeros(len(miembros), dtype=int), votos)
        logits = self.fusion(base[j:j+1], self.aux[i:i+1], self.pos[i:i+1]).numpy()
        mezcla = mezclar_expertos(logits, self.glm[i:i+1], self.generativo[i:i+1])
        u = self.u[miembros]
        u[j] = u_nuevo
        return mezcla[0] + PESO_GAUSSIANO * group_logpost(u, self.gauss)[j]

    @torch.inference_mode()
    def margenes(self, i, h_variado):
        """Puntúa la pareja original en cada uno de los contextos reestimados."""
        h = torch.as_tensor(h_variado, device="cpu", dtype=self.h.dtype).reshape(1, -1)
        if h.shape[1] != self.h.shape[1] or not torch.isfinite(h).all():
            raise ValueError("La lectura modificada debe ser un vector finito del ancho del lector.")
        voto = self.individual(h)
        z = vector_tematico(h, self.proyeccion).numpy()[0]
        u = transform(h.numpy(), self.gauss)[0]
        aislado = mezclar_expertos(voto.numpy(), self.glm[i:i+1], self.generativo[i:i+1])[0].astype(float)
        por_grupo = {}
        margenes = {}
        for k, (indices, local) in self.lotes[i].items():
            puntuaciones = aislado
            if len(indices) > 1:
                vectores = self.z[indices]
                vectores[local] = z
                grupos = estimar_grupos(vectores, self.umbral, MAX_GRUPO)
                miembros = np.sort(indices[grupos == grupos[local]])
                if len(miembros) > 1:
                    clave = tuple(miembros)
                    if clave not in por_grupo:
                        por_grupo[clave] = self._puntuar_grupo(i, miembros, h[0], voto[0], u)
                    puntuaciones = por_grupo[clave]
            a, b = self._pares[k][i]
            margen = float(puntuaciones[a] - puntuaciones[b])
            if not np.isfinite(margen):
                raise ValueError(f"Margen no finito en la fila {i}, escenario {k}.")
            margenes[k] = margen
        return margenes
