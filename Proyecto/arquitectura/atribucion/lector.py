"""Ajuste LoRA y extracción de vectores con PCA en ocho capas distribuidas de Qwen3-32B."""

import os
from uuid import uuid4
from pathlib import Path
import numpy as np
import torch
from torch import nn
from huggingface_hub import snapshot_download
from peft import LoraConfig, get_peft_model, get_peft_model_state_dict, set_peft_model_state_dict
from transformers import AutoModel, AutoTokenizer
from tqdm.auto import tqdm
from . import EPOCAS
from .datos import HUELLAS, HUELLA_EQUILIBRADO
from .evaluacion import exportar_historial
from .pca import CAPAS, CAPAS_SELECCIONADAS, COMPONENTES, PCAPorCapa, ajustar_pca, ultimos_tokens

MODELO = "Qwen/Qwen3-32B"
REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
CACHE_HF = Path(__file__).resolve().parents[1] / "models" / "hf_cache"
VENTANA = 384
SEMILLA = 44
TASA_LECTOR = 2e-5
DROPOUT_LORA = 0.2
DROPOUT_CABEZA_LECTOR = 0.2
GUARDAR_CADA = 500
VALIDAR_CADA = 5000
FIRMA_PCA = (
    MODELO, REVISION, SEMILLA, VENTANA, TASA_LECTOR, tuple(HUELLAS.values()),
    "pca-capas-distribuidas-fit-v1", CAPAS_SELECCIONADAS, COMPONENTES, DROPOUT_LORA,
    DROPOUT_CABEZA_LECTOR,
)


def epocas_de_firma(firma, huella_equilibrado=None):
    """Valida las capas, los datos y la receta antes de recuperar cualquier checkpoint."""
    recetas = (FIRMA_PCA, FIRMA_PCA + (HUELLA_EQUILIBRADO,))
    if huella_equilibrado is not None:
        recetas = (FIRMA_PCA + ((huella_equilibrado,) if huella_equilibrado else ()),)
    if isinstance(firma, tuple) and firma[:-1] in recetas:
        epocas = firma[-1]
        if type(epocas) is int and epocas > 0:
            return epocas
    raise ValueError("La firma del archivo no corresponde a los datos y la receta de este paquete.")


def guardar(ruta, datos):
    # Primero completamos el archivo temporal. Solo entonces reemplazamos el checkpoint desde el que
    # podríamos reanudar.
    temporal = ruta.with_name(f".{ruta.name}.{uuid4().hex}.tmp")
    try:
        torch.save(datos, temporal)
        os.replace(temporal, ruta)
    finally:
        temporal.unlink(missing_ok=True)


def preparar_lote(tokenizador, textos, limite=VENTANA):
    # Pedimos una colección de respuestas para que una cadena suelta no se recorra letra por letra.
    if not isinstance(textos, (list, tuple)) or not textos:
        raise ValueError("Se necesita una lista o tupla con al menos una respuesta.")
    # strip() detecta respuestas hechas solo de espacios. Al tokenizador le pasamos el texto original, con su formato.
    if any(not isinstance(texto, str) or not texto.strip() for texto in textos):
        raise ValueError("Cada respuesta debe contener texto.")
    # En Python, True y False también cuentan como enteros. Los excluimos para evitar límites accidentales de 1 o 0.
    if isinstance(limite, bool) or not isinstance(limite, int) or limite < 1:
        raise ValueError("El límite de tokens debe ser un entero positivo.")

    # Cada fila del lote es una respuesta. Se corta en el límite y se rellena hasta la longitud de la fila más larga.
    return tokenizador(
        list(textos),
        add_special_tokens=False,
        padding=True,
        truncation=True,
        # La máscara marca con 1 los tokens del texto y con 0 el relleno. pt devuelve ambos tensores en formato PyTorch.
        max_length=limite,
        return_attention_mask=True,
        return_tensors="pt",
        return_token_type_ids=False,
    )


def crear_cabeza_individual(coordenadas, autores, *, normalizar=False, dropout=0.0):
    """El lector se ajusta con un pasaje por paso y la cabeza FIT con el pliegue completo."""
    capas = [nn.Linear(coordenadas, 128, bias=not normalizar)]
    if normalizar:
        capas.append(nn.BatchNorm1d(128, momentum=1.0))
    activacion = nn.GELU()
    if dropout:
        # Agrupar GELU y dropout conserva las claves de la lineal de salida de los checkpoints previos.
        activacion = nn.Sequential(activacion, nn.Dropout(dropout))
    return nn.Sequential(*capas, activacion, nn.Linear(128, len(autores)))


def crear_alumno(base, autores, dropout_lora=DROPOUT_LORA):
    torch.manual_seed(44)
    # LoRA aprende pequeños ajustes en las proyecciones de consulta y valor de la atención. El
    # optimizador actualizará esos adaptadores y la cabeza de autor.
    adaptadores = LoraConfig(r=8, lora_alpha=16, lora_dropout=dropout_lora, target_modules=["q_proj", "v_proj"])
    lector = get_peft_model(base, adaptadores)
    cabeza = crear_cabeza_individual(CAPAS * COMPONENTES, autores, dropout=DROPOUT_CABEZA_LECTOR)
    return lector, cabeza.to(lector.get_input_embeddings().weight.device)


@torch.no_grad()
def calibrar_pca(tokenizador, lector, train):
    """Aprende las bases con el Qwen inicial y solo los pasajes oficiales de FIT."""
    dispositivo = lector.get_input_embeddings().weight.device
    muestras = torch.empty(len(train), CAPAS, lector.config.hidden_size, dtype=torch.float32, device="cpu")
    lector.eval()
    with lector.disable_adapter():
        for i, texto in enumerate(tqdm(train.text, desc="Calibración PCA en FIT")):
            entrada = preparar_lote(tokenizador, [texto]).to(dispositivo)
            muestras[i].copy_(ultimos_tokens(lector, entrada)[0])
    return ajustar_pca(muestras, SEMILLA)


def representar_lote(tokenizador, autores, lector, cabeza, pca, tabla):
    dispositivo = lector.get_input_embeddings().weight.device
    entrada = preparar_lote(tokenizador, tabla.text.tolist()).to(dispositivo)
    h = pca(ultimos_tokens(lector, entrada))
    objetivos = torch.tensor(autores.get_indexer(tabla.model), device=h.device)
    return h, cabeza(h), objetivos


def cargar_lector(autores, cache_hf=CACHE_HF, *, dropout_lora=DROPOUT_LORA):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("El ajuste Qwen3-32B requiere una GPU CUDA con soporte BF16.")
    carpeta = snapshot_download(
        MODELO, revision=REVISION, cache_dir=cache_hf, allow_patterns=["*.json", "*.safetensors"]
    )
    tokenizador = AutoTokenizer.from_pretrained(
        carpeta, local_files_only=True, split_special_tokens=True
    )
    tokenizador.padding_side = tokenizador.truncation_side = "right"
    base = AutoModel.from_pretrained(
        carpeta, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16, device_map={"": 0}
    )
    assert base.config.hidden_size == 5120
    lector, cabeza = crear_alumno(base, autores, dropout_lora)
    parametros = [p for p in lector.parameters() if p.requires_grad] + list(cabeza.parameters())
    optimizador = torch.optim.AdamW(parametros, lr=TASA_LECTOR)
    return tokenizador, lector, cabeza, optimizador


def estado_lector(lector, cabeza, pca):
    # La revisión de Qwen identifica los pesos base. Del lector guardamos los parámetros LoRA
    # aprendidos y de la cabeza guardamos todos sus pesos.
    lora = get_peft_model_state_dict(lector, save_embedding_layers=False)
    return {
        "adaptadores": {k: v.detach().cpu() for k, v in lora.items()},
        "cabeza_autor": {k: v.detach().cpu() for k, v in cabeza.state_dict().items()},
        "pca": {k: v.cpu() for k, v in pca.state_dict().items()},
        "lora": {
            "r": 8,
            "lora_alpha": 16,
            "lora_dropout": lector.peft_config["default"].lora_dropout,
            "target_modules": ["q_proj", "v_proj"],
        },
    }


def reanudar(previo, lector, cabeza, optimizador):
    if previo is None:
        return 0, []
    esperadas = get_peft_model_state_dict(lector, save_embedding_layers=False)
    assert esperadas.keys() == previo["adaptadores"].keys()
    set_peft_model_state_dict(lector, previo["adaptadores"])
    cabeza.load_state_dict(previo["cabeza_autor"])
    # AdamW guarda estadísticas de los gradientes anteriores. Al recuperar esas estadísticas, los
    # pesos y el estado aleatorio podemos continuar en el siguiente paso.
    optimizador.load_state_dict(previo["optimizador"])
    torch.set_rng_state(previo["rng_cpu"])
    if torch.cuda.is_available():
        torch.cuda.set_rng_state(previo["rng_cuda"])
    return previo["paso"], previo.get("historial", [])


@torch.no_grad()
def evaluar(tokenizador, autores, lector, cabeza, pca, tabla, lote, devolver_vectores=False):
    lector.eval()
    cabeza.eval()
    perdida_total, aciertos = 0.0, 0
    vectores = []
    for inicio in range(0, len(tabla), lote):
        h, logits, objetivos = representar_lote(
            tokenizador, autores, lector, cabeza, pca, tabla.iloc[inicio : inicio + lote]
        )
        perdida_total += nn.functional.cross_entropy(logits.float(), objetivos, reduction="sum").item()
        aciertos += logits.argmax(1).eq(objetivos).sum().item()
        if devolver_vectores:
            vectores.append(h.detach().float().cpu())
    return perdida_total / len(tabla), aciertos / len(tabla), torch.cat(vectores) if vectores else None


def pasajes_pendientes(pasos_por_epoca, epocas, inicio):
    epoca_inicial, posicion = divmod(inicio, pasos_por_epoca)
    for epoca in range(epoca_inicial, epocas):
        orden = np.random.default_rng(SEMILLA + epoca).permutation(pasos_por_epoca)
        yield from orden[posicion:]
        posicion = 0


def ajustar_lector(datos, salida, ruta_paso, ruta_vectores, previo, epocas, cache_hf):
    tokenizador, lector, cabeza, optimizador = cargar_lector(datos.autores, cache_hf)
    ampliado = datos.ampliado
    validation = datos.validation
    firma = FIRMA_PCA + ((datos.huella_equilibrado,) if datos.huella_equilibrado else ()) + (epocas,)
    pca = calibrar_pca(tokenizador, lector, datos.train) if previo is None else PCAPorCapa(**previo["pca"])
    pca.to(lector.get_input_embeddings().weight.device)
    inicio, historial = reanudar(previo, lector, cabeza, optimizador)
    exportar_historial(historial, salida)
    perdida_acumulada, aciertos_intervalo, n_intervalo = 0.0, 0, 0
    lector.train()
    cabeza.train()
    pendientes = pasajes_pendientes(len(ampliado), epocas, inicio)
    barra = tqdm(pendientes, initial=inicio, total=len(ampliado) * epocas, desc="Respuestas")
    for paso, fila in enumerate(barra, start=inicio + 1):
        optimizador.zero_grad(set_to_none=True)
        _, logits, objetivo = representar_lote(
            tokenizador, datos.autores, lector, cabeza, pca, ampliado.iloc[[fila]]
        )
        # Aunque un autor sea el primero por puntuación, la pérdida también tiene en cuenta con qué
        # margen lo hemos favorecido. Su gradiente ajusta LoRA y la cabeza.
        perdida = nn.functional.cross_entropy(logits.float(), objetivo)
        if not perdida.isfinite():
            raise FloatingPointError(f"Pérdida no finita en el paso {paso}")
        perdida.backward()
        optimizador.step()
        perdida_acumulada += perdida.detach().item()
        aciertos_intervalo += logits.detach().argmax(1).eq(objetivo).sum().item()
        n_intervalo += len(objetivo)
        # En el último paso de cada época guardamos y validamos aunque caiga entre intervalos.
        fin_epoca = paso % len(ampliado) == 0
        if paso % GUARDAR_CADA == 0 or fin_epoca:
            dev_loss, dev_accuracy = None, None
            if paso % VALIDAR_CADA == 0 or fin_epoca:
                dev_loss, dev_accuracy, _ = evaluar(
                    tokenizador, datos.autores, lector, cabeza, pca, validation, 1
                )
                lector.train()
                cabeza.train()
            historial.append(
                dict(
                    paso=paso,
                    lora_dropout=DROPOUT_LORA,
                    dropout_cabeza=DROPOUT_CABEZA_LECTOR,
                    train_n=n_intervalo,
                    train_loss=perdida_acumulada / n_intervalo,
                    train_accuracy=aciertos_intervalo / n_intervalo,
                    dev_loss=dev_loss,
                    dev_accuracy=dev_accuracy,
                    dev_n=len(validation) if dev_loss is not None else 0,
                )
            )
            guardar(
                ruta_paso,
                dict(
                    estado_lector(lector, cabeza, pca),
                    paso=paso,
                    firma=firma,
                    optimizador=optimizador.state_dict(),
                    rng_cpu=torch.get_rng_state(),
                    rng_cuda=torch.cuda.get_rng_state() if torch.cuda.is_available() else None,
                    perdida=float(perdida.detach()),
                    historial=historial,
                ),
            )
            exportar_historial(historial, salida)
            perdida_acumulada, aciertos_intervalo, n_intervalo = 0.0, 0, 0
    # La segunda etapa necesita una fila h por pasaje oficial. Leemos FIT y desarrollo con el mismo
    # lector ya ajustado y conservamos el orden de las tablas.
    _, _, h_train = evaluar(
        tokenizador, datos.autores, lector, cabeza, pca, datos.train, 1, devolver_vectores=True
    )
    _, _, h_validation = evaluar(
        tokenizador, datos.autores, lector, cabeza, pca, validation, 1, devolver_vectores=True
    )
    assert h_train.isfinite().all() and h_validation.isfinite().all()
    guardar(
        ruta_vectores,
        dict(estado_lector(lector, cabeza, pca), firma=firma, h_train=h_train, h_validation=h_validation),
    )


def obtener_lecturas(datos, salida, epocas=EPOCAS, *, cache_hf=CACHE_HF):
    if type(epocas) is not int or epocas < 1:
        raise ValueError("El número total de épocas debe ser un entero positivo.")
    ruta_paso = salida / "progreso.pt"
    ruta_vectores = salida / "lecturas.pt"
    total = epocas * len(datos.ampliado)
    previo = None
    if ruta_paso.exists():
        previo = torch.load(ruta_paso, map_location="cpu", weights_only=True)
        paso = previo["paso"]
        limite_previo = epocas_de_firma(previo["firma"], datos.huella_equilibrado) * len(datos.ampliado)
        if type(paso) is not int or not 0 <= paso <= limite_previo:
            raise ValueError("El paso de progreso.pt está fuera del intervalo de su receta.")
        if paso > total:
            raise ValueError(f"progreso.pt ya lleva {paso} pasos. Aumenta el total de épocas o usa otra carpeta.")

    lecturas = None
    if ruta_vectores.exists():
        candidatas = torch.load(ruta_vectores, map_location="cpu", weights_only=True)
        completadas = epocas_de_firma(candidatas["firma"], datos.huella_equilibrado)
        if completadas > epocas:
            raise ValueError(f"lecturas.pt ya contiene {completadas} épocas. Aumenta el total o usa otra carpeta.")
        if completadas == epocas and (previo is None or previo["paso"] == total):
            lecturas = candidatas
        elif previo is None:
            raise FileNotFoundError(f"Para ampliar el entrenamiento se necesita {ruta_paso}.")
    if lecturas is None:
        ajustar_lector(datos, salida, ruta_paso, ruta_vectores, previo, epocas, cache_hf)
        torch.cuda.empty_cache()
        lecturas = torch.load(ruta_vectores, map_location="cpu", weights_only=True)
    elif previo is not None:
        exportar_historial(previo.get("historial", []), salida)
    h = lecturas["h_train"]
    assert h.shape == (len(datos.train), CAPAS * COMPONENTES)
    assert lecturas["h_validation"].shape == (len(datos.validation), CAPAS * COMPONENTES)
    return lecturas
