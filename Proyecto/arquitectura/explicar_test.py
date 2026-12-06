"""Genera un mapa de influencia por oclusión para cada texto del test oficial."""

import argparse
import sys
from pathlib import Path

import torch
from threadpoolctl import threadpool_limits
from tqdm.auto import tqdm

# Los módulos de entrenamiento se mantienen en el paquete del repositorio.
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "research/qwen32b_v1"))

from atribucion.fragmentos import preparar_pasaje
from atribucion.informe_oclusiones import guardar_informe
from atribucion.lector import CACHE_HF
from atribucion.oclusion import MotorOclusion
from evaluar_test import cargar_test, leer_entrada, restaurar_lector


def leer_ids(secuencias, tokenizador, red, pca):
    # Las variantes ya están tokenizadas. El padding por la derecha conserva
    # el último token válido de cada una aunque sus longitudes sean distintas.
    entrada = tokenizador.pad(
        {"input_ids": secuencias}, padding=True, return_attention_mask=True, return_tensors="pt"
    )
    return leer_entrada(entrada, red, pca)


def explicar_bloques(i, ids, bloques, originales, motor, tokenizador, red, pca, lote):
    resultados = [
        dict(inicio=inicio, fin=fin, deltas=dict.fromkeys(originales))
        for inicio, fin, _, _ in bloques
    ]
    # Un pasaje de una sola palabra puede producir un solo bloque. En ese caso
    # se conserva el texto y su influencia se muestra como no evaluable.
    medibles = [
        (j, inicio, fin) for j, (_, _, inicio, fin) in enumerate(bloques)
        if fin - inicio < len(ids)
    ]
    for paso in range(0, len(medibles), lote):
        grupo = medibles[paso:paso + lote]
        variantes = [ids[:inicio] + ids[fin:] for _, inicio, fin in grupo]
        lecturas = leer_ids(variantes, tokenizador, red, pca)
        for (j, _, _), h in zip(grupo, lecturas, strict=True):
            margenes = motor.margenes(i, h)
            resultados[j]["deltas"] = {
                k: info["margen"] - margenes[k] for k, info in originales.items()
            }
    return resultados


@torch.inference_mode()
def generar_informe(modelo, filas, aux, pos, glm, generativo, tokenizador, red, pca,
                    salida, palabras_por_bloque, lote):
    ventana = modelo["ventana"]
    pasajes = [
        preparar_pasaje(tokenizador, texto, ventana, palabras_por_bloque) for texto in filas.text
    ]
    # El evaluador oficial lee un original por pasada. Compartimos estas
    # lecturas entre todos los escenarios y conservamos los demás pasajes
    # originales cuando se modifica uno de ellos.
    h = torch.cat([
        leer_ids([ids], tokenizador, red, pca)
        for ids, _, _ in tqdm(pasajes, desc="Lecturas originales", unit="pasaje")
    ])
    casos = []
    with threadpool_limits(limits=2, user_api="blas"):
        motor = MotorOclusion(modelo, filas, h, aux, pos, glm, generativo)
        for i, fila in enumerate(tqdm(filas.itertuples(index=False), total=len(filas),
                                      desc="Oclusiones", unit="pasaje")):
            ids, fin_visible, bloques = pasajes[i]
            originales = motor.originales(i)
            influencias = explicar_bloques(
                i, ids, bloques, originales, motor, tokenizador, red, pca, lote
            )
            casos.append(dict(
                id=str(fila.id), texto=fila.text, real=fila.model, fin_visible=fin_visible,
                bloques=influencias, escenarios=originales,
            ))
    guardar_informe(salida, casos, palabras_por_bloque, ventana)


def main():
    raiz = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, default=raiz / "datos")
    parser.add_argument("--resultados", type=Path, default=raiz / "resultados",
                        help="Carpeta que contiene modelo_final.pt.")
    parser.add_argument("--salida", type=Path, help="Por defecto, resultados/test/explicaciones_test.html.")
    parser.add_argument("--cache-hf", type=Path, default=CACHE_HF, help="Caché del modelo base Qwen3-32B.")
    parser.add_argument("--palabras-por-bloque", type=int, default=8, help="Tamaño aproximado del fragmento.")
    parser.add_argument("--lote", type=int, default=4,
                        help="Variantes por pasada de la GPU (4 para A100 de 80 GB). Los originales usan 1.")
    args = parser.parse_args()
    if args.lote < 1 or args.palabras_por_bloque < 1:
        parser.error("--lote y --palabras-por-bloque deben ser enteros positivos.")
    checkpoint = args.resultados / "modelo_final.pt"
    if not checkpoint.is_file():
        parser.error(f"Falta el checkpoint {checkpoint}.")
    salida = args.salida or args.resultados / "test" / "explicaciones_test.html"
    torch.set_num_threads(2)
    modelo = torch.load(checkpoint, weights_only=True, map_location="cpu")
    filas, aux, pos, glm, generativo = cargar_test(args.datos, modelo)
    tokenizador, red, pca = restaurar_lector(modelo, args.cache_hf)
    generar_informe(modelo, filas, aux, pos, glm, generativo, tokenizador, red, pca,
                    salida, args.palabras_por_bloque, args.lote)
    print(f"Informe de {len(filas)} pasajes guardado en {salida.resolve()}")


if __name__ == "__main__":
    main()
