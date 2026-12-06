"""Relaciona bloques del texto original con los tokens que leyó Qwen."""

from bisect import bisect_left
import re


def preparar_pasaje(tokenizador, texto, ventana, palabras_por_bloque):
    """Devuelve los IDs, el final visible y los intervalos [inicio, fin) de caracteres y tokens."""
    if not isinstance(texto, str) or not texto.strip():
        raise ValueError("Cada respuesta debe contener texto.")
    if any(type(n) is not int or n < 1 for n in (ventana, palabras_por_bloque)):
        raise ValueError("La ventana y las palabras por bloque deben ser enteros positivos.")
    if not tokenizador.is_fast or tokenizador.truncation_side != "right":
        raise ValueError("Se necesita el tokenizador rápido del lector con truncamiento a la derecha.")
    entrada = tokenizador(
        texto, add_special_tokens=False, padding=False, truncation=True, max_length=ventana,
        return_offsets_mapping=True, return_token_type_ids=False, return_attention_mask=False,
    )
    ids = entrada["input_ids"]
    offsets = entrada["offset_mapping"]
    if not ids or len(ids) != len(offsets):
        raise ValueError("Se necesita un intervalo de caracteres por token del lector.")

    # Un carácter Unicode puede producir varios tokens con el mismo offset.
    # Una frontera admisible separa tokens sin cortar un carácter compartido.
    fronteras = []
    fin_visible = 0
    for i, (inicio, fin) in enumerate(offsets):
        if not 0 <= inicio <= fin <= len(texto):
            raise ValueError("El tokenizador devolvió un intervalo fuera del texto.")
        if i and fin_visible <= inicio:
            fronteras.append((inicio, fin_visible, i))
        fin_visible = max(fin_visible, fin)
    if not fin_visible:
        raise ValueError("El tokenizador no ha asociado caracteres visibles a la entrada.")

    palabras = list(re.finditer(r"\S+", texto[:fin_visible]))
    tamano = palabras_por_bloque
    if 1 < len(palabras) <= tamano:
        tamano = (len(palabras) + 1) // 2
    bloques = []
    origen_texto = origen_token = palabras_previas = 0
    for n, (actual, siguiente) in enumerate(zip(palabras, palabras[1:]), start=1):
        if n - palabras_previas < tamano:
            continue
        # Buscamos un corte entre dos palabras enteras. Si un token abarca ambas,
        # el bloque se prolonga hasta el siguiente corte admisible.
        j = bisect_left(fronteras, (actual.end(),))
        if j == len(fronteras):
            break
        _, fin_anterior, token = fronteras[j]
        corte = max(actual.end(), fin_anterior)
        if token > origen_token and corte <= siguiente.start():
            bloques.append((origen_texto, corte, origen_token, token))
            origen_texto, origen_token, palabras_previas = corte, token, n
    bloques.append((origen_texto, fin_visible, origen_token, len(ids)))
    return ids, fin_visible, bloques
