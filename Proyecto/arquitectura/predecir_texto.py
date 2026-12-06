"""Identifica el posible modelo autor de un solo texto con el checkpoint final."""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

# Los módulos de entrenamiento se mantienen en el paquete del repositorio.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/qwen32b_v1"))

from atribucion.decision import aplicar_vetos, mezclar_expertos
from atribucion.lector import CACHE_HF, crear_cabeza_individual, preparar_lote
from evaluar_test import leer_entrada, restaurar_lector


def cargar_votos(ruta, autores):
    """Lee puntuaciones por nombre de autor y las ordena como en el checkpoint."""
    datos = json.loads(ruta.read_text(encoding="utf-8"))
    votos = []
    for experto in ("glm", "generativo"):
        bloque = datos.get(experto) if isinstance(datos, dict) else None
        if not isinstance(bloque, dict) or set(bloque) != set(autores):
            raise ValueError(f"{experto} debe incluir una puntuación por cada autor del checkpoint.")
        valores = [bloque[autor] for autor in autores]
        if any(type(x) not in (float, int) for x in valores):
            raise ValueError(f"Las puntuaciones de {experto} deben ser numéricas.")
        matriz = np.asarray([valores], dtype=np.float64)
        if not np.isfinite(matriz).all():
            raise ValueError(f"Las puntuaciones de {experto} deben ser finitas.")
        votos.append(matriz)
    return votos


@torch.inference_mode()
def atribuir(modelo, h, texto, votos=None):
    autores = modelo["autores"]
    cabeza = crear_cabeza_individual(
        h.shape[1], autores, normalizar=modelo.get("batch_norm_cabezas", False)
    )
    cabeza.load_state_dict(modelo["individual"])
    logits = cabeza.eval()(h).numpy()
    if votos is None:
        # Componente individual_fit del evaluador. Los vetos del sistema final
        # se aplican después de mezclar los tres votos, si están disponibles.
        return autores[logits[0].argmax()]
    mezcla = mezclar_expertos(logits, *votos)
    return autores[aplicar_vetos([texto], mezcla, autores)[0]]


def main():
    raiz = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    entrada = parser.add_mutually_exclusive_group(required=True)
    entrada.add_argument("--texto", help="Texto de la respuesta que quieres clasificar.")
    entrada.add_argument("--archivo", type=Path, help="Archivo de texto plano UTF-8.")
    parser.add_argument("--checkpoint", type=Path, default=raiz / "resultados" / "modelo_final.pt")
    parser.add_argument("--cache-hf", type=Path, default=CACHE_HF)
    parser.add_argument("--votos", type=Path, help="JSON de puntuaciones originales de GLM y 8B para este texto.")
    args = parser.parse_args()
    try:
        texto = args.archivo.read_bytes().decode("utf-8-sig") if args.archivo else args.texto
        if not texto.strip():
            parser.error("El texto está vacío.")
        modelo = torch.load(args.checkpoint, weights_only=True, map_location="cpu")
        votos = cargar_votos(args.votos, modelo["autores"]) if args.votos else None
    except (OSError, ValueError) as error:
        parser.error(str(error))
    tokenizador, red, pca = restaurar_lector(modelo, args.cache_hf)
    lote = preparar_lote(tokenizador, [texto], modelo["ventana"])
    autor = atribuir(modelo, leer_entrada(lote, red, pca), texto, votos)
    metodo = "Qwen3-32B individual" if votos is None else "conjunto final, escenario 1"
    print(f"Modelo predicho ({metodo}): {autor}")


if __name__ == "__main__":
    main()
