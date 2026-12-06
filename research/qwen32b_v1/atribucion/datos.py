"""Particiones, ramas precalculadas y verificación de sus huellas."""

import hashlib
import shutil
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
import torch

# Un mismo nombre puede corresponder a distintas versiones de un archivo. SHA-256 nos permite
# reconocer los cinco archivos exactos del experimento.
HUELLAS = {
    "07_ramas_por_id.npz": "0614bb5a76a83d2d88dd01e6b679ba43a9e09231eed49ed6455bf5a9c2ea9aaa",
    "07_secuencias_pos.npz": "d03d6246ba626230ac0ebaff7ccee854c43e002888789e76c9e99ee090b076a0",
    "10_expertos_votos.npz": "1330355e2f13cc05d9f0ae9dd7ad398e2c3c5674737b6811c042cea22a93e65e",
    "ampliado.parquet": "beb5e10b563577f13afdcd4536d12d6f905e8d33e685e9efabf673d26ddb394d",
    "oficial.parquet": "5f4ee746b9493cd4d63af3df05d2eb7bfc3f7a1c7591447e35e87d3844670d94",
}


HUELLA_EQUILIBRADO = "2d8fe942333d03908f609b0509f1bd3013963c833eefcbacd3433b31fed1f8b3"


@dataclass
# Esta es la salida de cargar(). «fit» indica las filas oficiales con las que ajustamos las cabezas.
# «validation» y «dev» identifican las filas que puntuaremos.
class Datos:
    ampliado: pd.DataFrame
    train: pd.DataFrame
    validation: pd.DataFrame
    autores: pd.Index
    y_train: torch.Tensor
    nombres: list
    elegidas: list
    limites: np.ndarray
    aux_train: torch.Tensor
    aux_validation: torch.Tensor
    pos_fit: torch.Tensor
    pos_validation: torch.Tensor
    vocabulario_pos: list
    glm: np.ndarray
    generativo: np.ndarray
    huella_equilibrado: str = ""


@contextmanager
def rutas(raiz, datos, salida):
    salida = salida or raiz / "resultados"
    datos_entrega = raiz.parents[1] / "Proyecto/arquitectura/datos"
    if datos is None and not (raiz / "datos").is_dir() and datos_entrega.is_dir():
        datos = datos_entrega
    if datos is not None or (raiz / "datos").is_dir():
        yield datos or raiz / "datos", salida
        return
    # Cuando ejecutamos desde el repositorio, los datos también pueden estar dentro del ZIP. Solo
    # los extraemos durante la ejecución.
    nombre_zip = "entrenamiento_32b_tres_corpus.zip"
    candidatos = [raiz.parent / nombre_zip]
    candidatos.extend(p / "outputs/qwen32b_v1" / nombre_zip for p in raiz.parents)
    paquete = next((p for p in candidatos if p.is_file()), None)
    if paquete is None:
        raise FileNotFoundError("Descomprime el ZIP completo o indica --datos RUTA.")
    with TemporaryDirectory() as temporal, zipfile.ZipFile(paquete) as archivo:
        carpeta = Path(temporal)
        for nombre in HUELLAS:
            with archivo.open("entrenamiento_32b_tres_corpus/datos/" + nombre) as origen, (carpeta / nombre).open(
                "wb"
            ) as destino:
                shutil.copyfileobj(origen, destino)
        yield carpeta, salida


def archivo_datos(carpeta, nombre):
    ruta = carpeta / nombre
    if ruta.is_file() or carpeta.resolve() != Path(__file__).resolve().parents[3] / "Proyecto/arquitectura/datos":
        return ruta
    return Path(__file__).resolve().parents[3] / "reports/experimentos/qwen32b_v1" / nombre


def cargar(carpeta, *, corpus_equilibrado=None):
    for nombre, esperada in HUELLAS.items():
        ruta = archivo_datos(carpeta, nombre)
        if nombre == "ampliado.parquet" and corpus_equilibrado is not None:
            ruta = corpus_equilibrado
            esperada = HUELLA_EQUILIBRADO
        with ruta.open("rb") as archivo:
            if hashlib.file_digest(archivo, "sha256").hexdigest() != esperada:
                raise ValueError(
                    f"El archivo {nombre} difiere del que se preparó para este entrenamiento."
                )

    # Las cabezas y el PCA usan las mismas particiones oficiales con ambos corpus.
    filas = pd.read_parquet(carpeta / "oficial.parquet")
    train = filas.loc[filas.particion.eq("train")]
    validation = filas.loc[filas.particion.eq("validation")]
    ruta_corpus = carpeta / "ampliado.parquet" if corpus_equilibrado is None else corpus_equilibrado
    ampliado = pd.read_parquet(ruta_corpus, columns=["text", "model"])
    # Ordenamos los 18 autores una vez. Así, el índice de la etiqueta y la columna de cada experto
    # significan siempre el mismo autor.
    autores = pd.Index(sorted(train.model.unique()))
    assert filas.id.is_unique and len(autores) == 18
    if corpus_equilibrado is None:
        assert len(ampliado) == 44447
    else:
        assert len(ampliado) == 81864 and ampliado.model.value_counts().reindex(autores).eq(4548).all()
    assert (len(train), len(validation), train.prompt_id.nunique()) == (1727, 432, 96)
    assert (
        # Todas las respuestas a una misma pregunta oficial deben quedar en la misma partición.
        # También comprobamos si algún texto de desarrollo aparece literalmente en el ampliado.
        set(train.prompt_id).isdisjoint(validation.prompt_id)
        and not ampliado.text.isin(validation.text).any()
    )
    assert ampliado.model.isin(autores).all() and validation.model.isin(autores).all()
    # Ejemplo del paquete: glm-5.3-flash ocupa el índice 10. Para sus respuestas FIT, el objetivo de
    # clasificación es ese entero.
    y_train = torch.tensor(autores.get_indexer(train.model))
    # El archivo conserva siete ramas. Registramos las seis elegidas en el cuaderno 12 para que
    # fusion.py active las columnas correspondientes.
    nombres = ["palabras", "caracteres", "forma", "funcionales", "distorsion", "numericos", "familia"]
    elegidas = ["palabras", "caracteres", "forma", "distorsion", "numericos", "familia"]
    with np.load(archivo_datos(carpeta, "07_ramas_por_id.npz"), allow_pickle=False) as ramas:
        assert np.array_equal(ramas["ids"], filas.id) and np.array_equal(ramas["autores"], autores)
        # Cada fila reúne las señales de un pasaje. Las primeras 18 columnas son las puntuaciones de
        # palabras, las 18 siguientes son las de caracteres. Los límites permiten recuperar cada
        # bloque.
        limites = np.r_[0, np.cumsum([ramas[n].shape[1] for n in nombres])]
        auxiliares = torch.from_numpy(np.column_stack([ramas[n] for n in nombres]))
    # Guardamos la gramática como una secuencia de etiquetas. «sustantivo, verbo» y «verbo,
    # sustantivo» tendrán entradas distintas en el encoder POS.
    with np.load(archivo_datos(carpeta, "07_secuencias_pos.npz"), allow_pickle=False) as pos:
        assert np.array_equal(pos["ids"], filas.id)
        vocabulario_pos = pos["vocabulario"].tolist()
        secuencias_pos = torch.from_numpy(pos["secuencias"])
    # Aquí llegan votos ya calculados para desarrollo. Cada experto aporta una matriz de 432 pasajes
    # por 18 autores.
    with np.load(archivo_datos(carpeta, "10_expertos_votos.npz"), allow_pickle=False) as expertos:
        assert np.array_equal(expertos["ids"], validation.id) and np.array_equal(
            expertos["autores"], autores
        )
        glm, generativo = expertos["glm"], expertos["generativo"]
    assert glm.shape == generativo.shape == (432, 18)
    assert np.isfinite(glm).all() and np.isfinite(generativo).all() and auxiliares.isfinite().all()
    # Usamos los índices de la tabla oficial para cortar texto, estilo y POS en el mismo orden. Así
    # cada respuesta conserva sus propias señales.
    idx_fit, idx_dev = (tabla.index.to_numpy(copy=True) for tabla in (train, validation))
    aux_train, aux_validation = auxiliares[idx_fit], auxiliares[idx_dev]
    pos_fit, pos_validation = secuencias_pos[idx_fit], secuencias_pos[idx_dev]
    return Datos(
        ampliado,
        train,
        validation,
        autores,
        y_train,
        nombres,
        elegidas,
        limites,
        aux_train,
        aux_validation,
        pos_fit,
        pos_validation,
        vocabulario_pos,
        glm,
        generativo,
        HUELLA_EQUILIBRADO if corpus_equilibrado is not None else "",
    )
