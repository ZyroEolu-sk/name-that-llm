"""Evalúa el checkpoint final con la reserva oficial etiquetada de 540 pasajes."""

import argparse
import hashlib
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from peft import get_peft_model_state_dict, set_peft_model_state_dict

# Los módulos de entrenamiento se mantienen en el paquete del repositorio.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/qwen32b_v1"))

from atribucion import lector
from atribucion.decision import cargar_cabezas_decision, combinar_predicciones
from atribucion.evaluacion import guardar_metricas
from atribucion.fusion import logits_contextuales
from atribucion.pca import PCAPorCapa, ultimos_tokens
from atribucion.tema import escenarios, vector_tematico


HUELLAS_TEST = {
    "test.parquet": "4520fb1dbcb27d871507230f5e72f60b63f9880cb9553f8434e41f656c9e09cd",
    "test_estilo_y_8b.npz": "5b49a22e31c8b585e17e14ec16e0fbe00c6d66d4866e407d1fcf2aee8b3106ae",
    "test_glm.npz": "65ba68878d9d2dc66a1780511c7847928105197054e3cf9c04be2a373842ea97",
}


def cargar_test(carpeta, modelo):
    for nombre, esperada in HUELLAS_TEST.items():
        with (carpeta / nombre).open("rb") as archivo:
            if hashlib.file_digest(archivo, "sha256").hexdigest() != esperada:
                raise ValueError(f"El archivo {nombre} difiere de la reserva preparada.")
    filas = pd.read_parquet(carpeta / "test.parquet")
    with np.load(carpeta / "test_estilo_y_8b.npz") as estilo, np.load(carpeta / "test_glm.npz") as glm:
        for archivo in (estilo, glm):
            np.testing.assert_array_equal(archivo["ids"], filas.id)
            np.testing.assert_array_equal(archivo["autores"], modelo["autores"])
        np.testing.assert_array_equal(estilo["vocabulario"], modelo["vocabulario_pos"])
        bloques = [estilo[n] for n in modelo["ramas"]]
        np.testing.assert_array_equal(np.cumsum([0] + [b.shape[1] for b in bloques]), modelo["limites"])
        # La fusión usa exactamente los bloques de estilo activos al entrenar el checkpoint.
        aux = np.column_stack([b if n in modelo["ramas_activas"] else np.zeros_like(b)
                               for n, b in zip(modelo["ramas"], bloques)])
        return filas, torch.from_numpy(aux), torch.from_numpy(estilo["pos"]), glm["glm"], estilo["generativo"]


@torch.inference_mode()
def restaurar_lector(modelo, cache_hf=lector.CACHE_HF):
    """Carga una única copia del lector final y coloca sus ocho PCA en la misma GPU."""
    lector.epocas_de_firma(modelo["firma"])
    pca = PCAPorCapa(**modelo["pca"])
    tokenizador, red, _, _ = lector.cargar_lector(
        pd.Index(modelo["autores"]), cache_hf=cache_hf,
        dropout_lora=modelo.get("lora", {}).get("lora_dropout", 0.0)
    )
    if get_peft_model_state_dict(red, save_embedding_layers=False).keys() != modelo["adaptadores"].keys():
        raise ValueError("Los adaptadores del checkpoint no corresponden al lector.")
    set_peft_model_state_dict(red, modelo["adaptadores"])
    dispositivo = red.get_input_embeddings().weight.device
    return tokenizador, red.eval(), pca.to(dispositivo)


@torch.inference_mode()
def leer_entrada(entrada, red, pca):
    dispositivo = red.get_input_embeddings().weight.device
    h = pca(ultimos_tokens(red, entrada.to(dispositivo)))
    return h.float().cpu()


@torch.inference_mode()
def leer_textos(textos, modelo, lote):
    tokenizador, red, pca = restaurar_lector(modelo)
    bloques = []
    for i in range(0, len(textos), lote):
        entrada = lector.preparar_lote(tokenizador, textos[i:i+lote], modelo["ventana"])
        bloques.append(leer_entrada(entrada, red, pca))
    return torch.cat(bloques)


@torch.inference_mode()
def evaluar(modelo, filas, h, aux, pos, glm, generativo, salida):
    autores = pd.Index(modelo["autores"])
    individual, proyeccion, fusion = cargar_cabezas_decision(modelo)
    votos = individual(h)
    grupos = escenarios(filas[["prompt_id"]], vector_tematico(h, proyeccion).numpy(), modelo["umbral"])

    logits = logits_contextuales(fusion, h, grupos, votos, aux, pos)
    gauss = {k: v.numpy() if torch.is_tensor(v) else v for k, v in modelo["gauss"].items()}
    # Las etiquetas solo intervienen al registrar y comparar las predicciones.
    pred, componentes = combinar_predicciones(h, modelo["cabeza_autor"], autores, filas, glm,
                                               generativo, logits, votos, grupos, gauss)
    salida.mkdir(parents=True, exist_ok=True)
    return guardar_metricas(pred, componentes, filas, autores, salida, particion="test")


def main():
    raiz = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=raiz / "datos")
    parser.add_argument("--resultados", type=Path, default=raiz / "resultados")
    parser.add_argument("--lote", type=int, default=1, help="Pasajes por lectura en la GPU.")
    args = parser.parse_args()
    if args.lote < 1:
        parser.error("--lote debe ser positivo")
    ruta = args.resultados / "modelo_final.pt"
    if not ruta.is_file():
        parser.error(f"Falta {ruta}. Completa primero el entrenamiento.")
    torch.set_num_threads(2)
    modelo = torch.load(ruta, map_location="cpu", weights_only=True)
    filas, aux, pos, glm, generativo = cargar_test(args.datos, modelo)
    h = leer_textos(filas.text.tolist(), modelo, args.lote)
    salida = args.resultados / "test"
    print(evaluar(modelo, filas, h, aux, pos, glm, generativo, salida).to_string())
    print(f"Predicciones y métricas en {salida.resolve()}")


if __name__ == "__main__":
    main()
