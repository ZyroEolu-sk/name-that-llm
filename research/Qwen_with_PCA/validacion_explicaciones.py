"""Recupera los textos y la pareja de modelos de las predicciones guardadas."""

import csv
from pathlib import Path

from entrenar_32b import read_csv


def load_validation_cases(predictions_path, validation_path):
    validation = {row["id"]: row for row in read_csv(validation_path)}
    cases = []
    seen = set()
    with Path(predictions_path).open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        missing = {"id", "prompt_id", "true_model", "predicted_model"} - set(fields)
        if missing:
            raise ValueError(f"{predictions_path}: faltan columnas {sorted(missing)}")
        classes = [field.removeprefix("prob_") for field in fields if field.startswith("prob_")]
        if len(set(fields)) != len(fields) or len(classes) < 2 or "" in classes:
            raise ValueError(f"{predictions_path}: se requieren columnas distintas y al menos dos modelos con probabilidad")
        for row in reader:
            uid = row["id"]
            if uid in seen:
                raise ValueError(f"{predictions_path}: ID repetido {uid}")
            if uid not in validation:
                raise ValueError(f"{predictions_path}: ID ausente de validación {uid!r}")
            seen.add(uid)
            source = validation[uid]
            actual, predicted = row["true_model"], row["predicted_model"]
            if (row["prompt_id"], actual) != (source["prompt_id"], source["model"]):
                raise ValueError(f"{uid}: el prompt o el modelo real difiere de {validation_path}")
            if actual not in classes or predicted not in classes:
                raise ValueError(f"{uid}: falta la columna de probabilidad del modelo real o del predicho")
            try:
                probabilities = {label: float(row["prob_" + label]) for label in classes}
            except (TypeError, ValueError) as error:
                raise ValueError(f"{uid}: probabilidad ausente o no numérica") from error
            if not all(0 <= p <= 1 for p in probabilities.values()) or not any(probabilities.values()):
                raise ValueError(f"{uid}: se requieren probabilidades finitas entre 0 y 1 con algún valor positivo")
            rival = actual
            if predicted == actual:
                rival = max((c for c in classes if c != predicted), key=probabilities.__getitem__)
            cases.append({
                "id": uid, "prompt_id": source["prompt_id"], "text": source["text"],
                "true_model": actual, "predicted_model": predicted, "rival": rival,
            })
    if not cases:
        raise ValueError(f"{predictions_path}: no contiene predicciones")
    return cases
