"""Colorea el texto según el cambio de margen al retirar grupos de palabras."""

import argparse
from bisect import bisect_right
from itertools import groupby
import math
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from entrenar_32b import PROJECT_DATA, ROOT, load_prediction_model, positive_int, read_csv
from informe_oclusiones import render_case, render_report
from validacion_explicaciones import load_validation_cases


def word_blocks(text, offsets, words_per_block):
    # Los offsets de dos subtokens de un carácter Unicode pueden coincidir.
    visible = [(i, start, end) for i, (start, end) in enumerate(offsets) if end > start]
    end_seen = max((end for _, _, end in visible), default=0)
    words = list(re.finditer(r"\S+", text[:end_seen]))
    if 1 < len(words) <= words_per_block:
        words_per_block = (len(words) + 1) // 2
    cuts = [word.end() for word in words[words_per_block - 1:-1:words_per_block]]
    for _, group in groupby(visible, key=lambda token: bisect_right(cuts, token[1])):
        block = list(group)
        yield [i for i, _, _ in block], block[0][1], max(end for _, _, end in block)


def measure_blocks(text, ids, offsets, classes, target, rival, words_per_block, get_logits, *, true_model=None):
    logits = get_logits(ids)
    order = sorted(range(len(classes)), key=logits.__getitem__, reverse=True)
    a = order[0] if target is None else classes.index(target)
    if rival is not None:
        b = classes.index(rival)
    elif a == order[0] and true_model is not None and classes[a] != true_model:
        b = classes.index(true_model)
    else:
        b = next(i for i in order if i != a)
    if a == b:
        raise ValueError("El objetivo y el rival deben ser clases distintas")
    margin = logits[a] - logits[b]
    blocks = []
    for indices, start, end in word_blocks(text, offsets, words_per_block):
        removed = set(indices)
        remaining = [token for i, token in enumerate(ids) if i not in removed]
        change = None
        if remaining:
            modified = get_logits(remaining)
            change = margin - (modified[a] - modified[b])
        blocks.append((start, end, change))
    return classes[order[0]], classes[a], classes[b], margin, blocks


def heatmap(text, predicted, a, b, margin, blocks, *, true_model=None):
    return render_report(render_case(text, predicted, a, b, margin, blocks, true_model=true_model))


def input_cases(args, parser):
    if args.text is not None:
        if not args.text.strip():
            parser.error("El texto está vacío")
        return [{"text": args.text, "true_model": args.modelo_real}]
    if args.id_val is not None:
        rows = read_csv(args.val_csv)
        row = next((row for row in rows if row["id"] == args.id_val), None)
        if row is None:
            parser.error(f"ID ausente de validación: {args.id_val}")
        if args.modelo_real is not None and args.modelo_real != row["model"]:
            parser.error(f"Para {args.id_val} el modelo real en validación es {row['model']}")
        return [{"text": row["text"], "true_model": row["model"]}]
    if any(label is not None for label in (args.modelo_real, args.objetivo, args.rival)):
        parser.error("Usa --text o --id-val para elegir las clases de un texto individual. "
                     "En el informe completo se eligen por separado para cada predicción.")
    predictions_path = args.predicciones or args.adapter.parent / "validation_predictions.csv"
    return load_validation_cases(predictions_path, args.val_csv)


def main():
    parser = argparse.ArgumentParser(description=__doc__ + " Por defecto analiza todas las predicciones de validación.")
    parser.add_argument("--adapter", type=Path, required=True)
    inputs = parser.add_mutually_exclusive_group()
    inputs.add_argument("--text")
    inputs.add_argument("--id-val", help="ID de un único texto de validación")
    inputs.add_argument("--predicciones", type=Path, help="CSV completo (por defecto, validation_predictions.csv junto a adapter/)")
    parser.add_argument("--val-csv", type=Path, default=PROJECT_DATA / "splits" / "val.csv", help="CSV con los textos y etiquetas por ID")
    parser.add_argument("--modelo-real", help="Modelo que escribió el texto (con --id-val se lee de validación)")
    parser.add_argument("--objetivo", help="Clase A (por defecto, la predicción original)")
    parser.add_argument("--rival", help="Clase B manual. Por defecto, si falla la predicción se usa el modelo real conocido")
    parser.add_argument("--palabras", type=positive_int, default=4, help="Máximo de palabras por bloque (por defecto, 4)")
    parser.add_argument("--output", type=Path, help="HTML de salida (explicaciones_validacion.html para el lote)")
    parser.add_argument("--cache-dir", type=Path, default=ROOT / "models/hf_cache")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--precision", choices=("auto", "bfloat16", "float16", "float32"), default="auto")
    parser.add_argument("--allow-download", action="store_true", help="Permitir la descarga de los pesos base")
    args = parser.parse_args()
    bulk = args.text is None and args.id_val is None
    rows = input_cases(args, parser)
    output = args.output or Path("explicaciones_validacion.html" if bulk else "explicacion.html")

    import torch

    model, tokenizer, metadata, dtype = load_prediction_model(args)
    classes = metadata["classes"]
    labels = {row.get(key) for row in rows for key in ("true_model", "predicted_model", "rival")}
    unknown = (labels | {args.objetivo, args.rival}) - set(classes) - {None}
    if unknown:
        parser.error(f"Clases desconocidas: {', '.join(sorted(unknown))}. Clases disponibles: {', '.join(classes)}")
    mixed_precision = args.device == "cuda" and dtype in (torch.bfloat16, torch.float16)

    def get_logits(ids):
        tokens = torch.tensor([ids], device=args.device)
        values = model(input_ids=tokens, attention_mask=torch.ones_like(tokens)).logits[0].float().tolist()
        if not all(map(math.isfinite, values)):
            raise FloatingPointError("Los logits contienen valores no finitos")
        return values

    cases = []
    with torch.inference_mode(), torch.autocast(args.device, dtype=dtype, enabled=mixed_precision):
        for index, row in enumerate(rows, 1):
            text, true_model = row["text"], row["true_model"]
            encoded = tokenizer(text, truncation=True, max_length=metadata["max_length"], return_offsets_mapping=True)
            predicted, a, b, margin, blocks = measure_blocks(
                text, encoded["input_ids"], encoded["offset_mapping"], classes,
                row.get("predicted_model", args.objetivo), row.get("rival", args.rival),
                args.palabras, get_logits, true_model=true_model,
            )
            cases.append(render_case(
                text, row.get("predicted_model", predicted), a, b, margin, blocks, true_model=true_model,
                row_id=row.get("id"), prompt_id=row.get("prompt_id"), recomputed_prediction=predicted,
            ))
            if bulk:
                print(f"{index}/{len(rows)} · {row['id']}", file=sys.stderr, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as temporary:
        staged = Path(temporary) / "informe.html"
        staged.write_text(render_report("".join(cases), total=len(rows), bulk=bulk), encoding="utf-8")
        staged.replace(output)
    print(output.resolve())


if __name__ == "__main__":
    main()
