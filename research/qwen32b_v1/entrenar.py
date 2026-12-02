"""Entrena el modelo de atribución con el protocolo del notebook 13."""

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path


# El notebook y este programa comparten checkpoints. Mientras uno escribe en resultados/, el otro
# recibe un aviso si intenta escribir en la misma carpeta.
@contextmanager
def uso_exclusivo(salida):
    salida.mkdir(parents=True, exist_ok=True)
    with (salida / "entrenamiento.lock").open("a+b") as archivo:
        try:
            fcntl.flock(archivo, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise RuntimeError("La carpeta de resultados ya está en uso.") from error
        yield


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datos", type=Path, help="Carpeta de los cinco archivos de entrada.")
    parser.add_argument(
        "--resultados", type=Path, help="Carpeta para checkpoints, historial y métricas."
    )
    args = parser.parse_args()

    import torch
    from atribucion.datos import cargar, rutas
    from atribucion.lector import obtener_lecturas
    from atribucion.decision import entrenar_decision

    torch.set_num_threads(2)
    with rutas(Path(__file__).resolve().parent, args.datos, args.resultados) as (carpeta, salida):
        with uso_exclusivo(salida):
            print(f"Verificando los datos. Resultados en {salida.resolve()}", flush=True)
            # Partimos de cinco archivos. datos.py comprueba qué pasaje y qué autor ocupa cada fila
            # y columna antes de entregar las tablas.
            datos = cargar(carpeta)
            print("Lector de autor y extracción de vectores", flush=True)
            # Primera etapa. Ajustamos Qwen con los 298.053 pasajes y guardamos un vector h por
            # respuesta oficial de FIT y desarrollo.
            lecturas = obtener_lecturas(datos, salida)
            print("Proyección temática, fusión y evaluación de desarrollo", flush=True)
            # Segunda etapa. Con h ya fijo, ajustamos el tema y las cabezas en FIT y medimos la
            # decisión final sobre desarrollo.
            metricas = entrenar_decision(datos, lecturas, salida)
            print(metricas.to_string())


if __name__ == "__main__":
    main()
