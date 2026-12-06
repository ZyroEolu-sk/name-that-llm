"""Entrena el modelo de atribución con el protocolo del notebook 13."""

import argparse
from contextlib import contextmanager
import fcntl
from pathlib import Path
from atribucion import EPOCAS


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
    parser.add_argument("--datos", type=Path, help="Carpeta con ampliado.parquet y las señales oficiales.")
    parser.add_argument(
        "--resultados", type=Path, help="Carpeta para checkpoints, historial y métricas de esta prueba."
    )
    parser.add_argument(
        "--epocas", type=int, default=EPOCAS,
        help="Número total de épocas del lector, incluidas las ya completadas (por defecto %(default)s).",
    )
    args = parser.parse_args()
    if args.epocas < 1:
        parser.error("--epocas debe ser un entero positivo")

    import torch
    from atribucion.datos import cargar, rutas
    from atribucion.lector import DROPOUT_LORA, obtener_lecturas
    from atribucion.decision import entrenar_decision

    torch.set_num_threads(2)
    with rutas(Path(__file__).resolve().parent, args.datos, args.resultados) as (carpeta, salida):
        with uso_exclusivo(salida):
            print(f"Verificando los datos. Resultados en {salida.resolve()}", flush=True)
            datos = cargar(carpeta)
            print(f"Pasajes de ampliado.parquet por época: {len(datos.ampliado)}. "
                  f"LoRA dropout: {DROPOUT_LORA}. Desarrollo oficial: {len(datos.validation)}.", flush=True)
            lecturas = obtener_lecturas(datos, salida, args.epocas)
            print("Proyección temática, fusión y evaluación de desarrollo", flush=True)
            # Segunda etapa. Con h ya fijo, ajustamos el tema y las cabezas en FIT y medimos la
            # decisión final sobre desarrollo.
            metricas = entrenar_decision(datos, lecturas, salida)
            print(metricas.to_string())
            if (salida / "progreso.pt").is_file():
                print(f"Puedes continuar el entrenamiento con {salida / 'progreso.pt'}", flush=True)


if __name__ == "__main__":
    main()
