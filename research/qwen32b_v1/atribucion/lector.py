"""Ajuste LoRA, checkpoints reanudables y extracción del último token válido."""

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
from .datos import HUELLAS
from .evaluacion import exportar_historial

MODELO = "Qwen/Qwen3-32B"
REVISION = "9216db5781bf21249d130ec9da846c4624c16137"
VENTANA = 384
SEMILLA = 44
TASA_LECTOR = 2e-5
GUARDAR_CADA = 500
VALIDAR_CADA = 5000

# Esta firma vincula los checkpoints con la revisión de Qwen, la receta y los cinco archivos de
# entrada. El notebook 13 utiliza la misma firma.
FIRMA = (MODELO, REVISION, SEMILLA, VENTANA, TASA_LECTOR, tuple(HUELLAS.values()), "receta-13-v1")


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


def estados_de_tokens(lector, lote):
    """Devuelve los estados tras el último bloque y la normalización final del lector."""
    # El lote ya contiene toda la respuesta. Podemos prescindir de la caché de generación.
    salida = lector(
        input_ids=lote["input_ids"],
        attention_mask=lote["attention_mask"],
        use_cache=False,
        return_dict=True,
    )
    return salida.last_hidden_state


def ultimo_token_valido(estados, mascara):
    """Selecciona el estado de la última posición de texto de cada fila."""
    if estados.ndim != 3 or mascara.shape != estados.shape[:2]:
        raise ValueError("La máscara debe coincidir con las dos primeras dimensiones de los estados.")
    validos = mascara.to(device=estados.device, dtype=torch.bool)
    if not validos.any(dim=1).all():
        raise ValueError("Cada respuesta necesita al menos un token válido.")
    # Ejemplo: con máscara [1, 1, 0, 0] elegimos el estado de la posición 1. En un lector causal,
    # ese último token válido ya ha atendido a los anteriores.
    posiciones = torch.arange(estados.shape[1], device=estados.device)
    ultimo = posiciones.expand_as(validos).masked_fill(~validos, -1).amax(dim=1)
    filas_lote = torch.arange(estados.shape[0], device=estados.device)
    return estados[filas_lote, ultimo]


def crear_cabeza_individual(coordenadas, autores):
    """Construye la cabeza de autor con 128 unidades ocultas y activación GELU."""
    return nn.Sequential(
        nn.Linear(coordenadas, 128),
        nn.GELU(),
        nn.Linear(128, len(autores)),
    )


def crear_alumno(base, autores):
    torch.manual_seed(44)
    # LoRA aprende pequeños ajustes en las proyecciones de consulta y valor de la atención. El
    # optimizador actualizará esos adaptadores y la cabeza de autor.
    adaptadores = LoraConfig(r=8, lora_alpha=16, lora_dropout=0.0, target_modules=["q_proj", "v_proj"])
    lector = get_peft_model(base, adaptadores)
    cabeza = crear_cabeza_individual(lector.config.hidden_size, autores)
    return lector, cabeza.to(lector.get_input_embeddings().weight.device)


def representar_lote(tokenizador, autores, lector, cabeza, tabla):
    dispositivo = lector.get_input_embeddings().weight.device
    entrada = preparar_lote(tokenizador, tabla.text.tolist()).to(dispositivo)
    estados = estados_de_tokens(lector, entrada)
    # Por cada pasaje obtenemos h (5.120 coordenadas) y cabeza(h) (18 puntuaciones). h también será
    # la entrada de la segunda etapa.
    h = ultimo_token_valido(estados, entrada.attention_mask).to(cabeza[0].weight)
    objetivos = torch.tensor(autores.get_indexer(tabla.model), device=h.device)
    return h, cabeza(h), objetivos


def cargar_lector(autores):
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("El ajuste Qwen3-32B requiere una GPU CUDA con soporte BF16.")
    carpeta = snapshot_download(MODELO, revision=REVISION, allow_patterns=["*.json", "*.safetensors"])
    tokenizador = AutoTokenizer.from_pretrained(
        carpeta, local_files_only=True, split_special_tokens=True
    )
    tokenizador.padding_side = tokenizador.truncation_side = "right"
    base = AutoModel.from_pretrained(
        carpeta, local_files_only=True, use_safetensors=True, dtype=torch.bfloat16, device_map={"": 0}
    )
    assert base.config.hidden_size == 5120
    lector, cabeza = crear_alumno(base, autores)
    parametros = [p for p in lector.parameters() if p.requires_grad] + list(cabeza.parameters())
    optimizador = torch.optim.AdamW(parametros, lr=TASA_LECTOR)
    return tokenizador, lector, cabeza, optimizador


def estado_lector(lector, cabeza):
    # La revisión de Qwen identifica los pesos base. Del lector guardamos los parámetros LoRA
    # aprendidos y de la cabeza guardamos todos sus pesos.
    lora = get_peft_model_state_dict(lector, save_embedding_layers=False)
    return {
        "adaptadores": {k: v.detach().cpu() for k, v in lora.items()},
        "cabeza_autor": {k: v.detach().cpu() for k, v in cabeza.state_dict().items()},
        "lora": {"r": 8, "lora_alpha": 16, "lora_dropout": 0.0, "target_modules": ["q_proj", "v_proj"]},
    }


def reanudar(ruta_paso, lector, cabeza, optimizador):
    if not ruta_paso.exists():
        return 0, []
    previo = torch.load(ruta_paso, map_location="cpu", weights_only=True)
    if previo["firma"] != FIRMA:
        raise ValueError("El punto de reanudación corresponde a otra receta o a otros datos.")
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
def evaluar(tokenizador, autores, lector, cabeza, tabla, lote, devolver_vectores=False):
    lector.eval()
    cabeza.eval()
    perdida_total, aciertos = 0.0, 0
    vectores = []
    for inicio in range(0, len(tabla), lote):
        h, logits, objetivos = representar_lote(
            tokenizador, autores, lector, cabeza, tabla.iloc[inicio : inicio + lote]
        )
        perdida_total += nn.functional.cross_entropy(logits.float(), objetivos, reduction="sum").item()
        aciertos += logits.argmax(1).eq(objetivos).sum().item()
        if devolver_vectores:
            vectores.append(h.detach().float().cpu())
    return perdida_total / len(tabla), aciertos / len(tabla), torch.cat(vectores) if vectores else None


def ajustar_lector(datos, salida, ruta_paso, ruta_vectores):
    tokenizador, lector, cabeza, optimizador = cargar_lector(datos.autores)
    ampliado = datos.ampliado
    validation = datos.validation
    # Una época visita una vez cada pasaje del ampliado. La semilla reconstruye el mismo orden al
    # reanudar y «inicio» señala cuántos ya procesamos.
    orden = np.random.default_rng(SEMILLA).permutation(len(ampliado))
    inicio, historial = reanudar(ruta_paso, lector, cabeza, optimizador)
    exportar_historial(historial, salida)
    perdida_acumulada, aciertos_intervalo, n_intervalo = 0.0, 0, 0
    assert 0 <= inicio <= len(orden)
    lector.train()
    cabeza.train()
    for i in tqdm(range(inicio, len(orden)), initial=inicio, total=len(orden), desc="Respuestas"):
        optimizador.zero_grad(set_to_none=True)
        _, logits, objetivo = representar_lote(
            tokenizador, datos.autores, lector, cabeza, ampliado.iloc[[orden[i]]]
        )
        # Aunque un autor sea el primero por puntuación, la pérdida también tiene en cuenta con qué
        # margen lo hemos favorecido. Su gradiente ajusta LoRA y la cabeza.
        perdida = nn.functional.cross_entropy(logits.float(), objetivo)
        if not perdida.isfinite():
            raise FloatingPointError(f"Pérdida no finita en el paso {i + 1}")
        perdida.backward()
        optimizador.step()
        perdida_acumulada += perdida.detach().item()
        aciertos_intervalo += logits.detach().argmax(1).eq(objetivo).sum().item()
        n_intervalo += len(objetivo)
        # Cada 500 pasos resumimos el intervalo. Cada 5.000 y al final medimos también el lector
        # sobre las 432 respuestas de desarrollo con los pesos de ese momento.
        if (i + 1) % GUARDAR_CADA == 0 or i + 1 == len(orden):
            dev_loss, dev_accuracy = None, None
            if (i + 1) % VALIDAR_CADA == 0 or i + 1 == len(orden):
                dev_loss, dev_accuracy, _ = evaluar(
                    tokenizador, datos.autores, lector, cabeza, validation, 1
                )
                lector.train()
                cabeza.train()
            historial.append(
                dict(
                    paso=i + 1,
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
                    estado_lector(lector, cabeza),
                    paso=i + 1,
                    firma=FIRMA,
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
        tokenizador, datos.autores, lector, cabeza, datos.train, 1, devolver_vectores=True
    )
    _, _, h_validation = evaluar(
        tokenizador, datos.autores, lector, cabeza, validation, 1, devolver_vectores=True
    )
    assert h_train.isfinite().all() and h_validation.isfinite().all()
    guardar(
        ruta_vectores,
        dict(estado_lector(lector, cabeza), firma=FIRMA, h_train=h_train, h_validation=h_validation),
    )


def obtener_lecturas(datos, salida):
    ruta_paso = salida / "progreso.pt"
    ruta_vectores = salida / "lecturas.pt"
    # Si el corte ocurrió durante el ajuste, se retoma progreso.pt. Una vez guardado lecturas.pt,
    # las cabezas pueden entrenarse directamente con esos vectores.
    if not ruta_vectores.exists():
        ajustar_lector(datos, salida, ruta_paso, ruta_vectores)
        torch.cuda.empty_cache()
    elif ruta_paso.exists():
        previo = torch.load(ruta_paso, map_location="cpu", weights_only=True)
        if previo["firma"] != FIRMA:
            raise ValueError("El checkpoint de progreso corresponde a otros datos o receta.")
        exportar_historial(previo.get("historial", []), salida)
    lecturas = torch.load(ruta_vectores, map_location="cpu", weights_only=True)
    if lecturas["firma"] != FIRMA:
        raise ValueError("Las lecturas corresponden a otros datos o receta.")
    h = lecturas["h_train"]
    assert h.shape[0] == len(datos.train) and lecturas["h_validation"].shape == (
        len(datos.validation),
        h.shape[1],
    )
    return lecturas
