"""Unión de las respuestas con sus predicciones guardadas por ID."""

import csv
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from validacion_explicaciones import load_validation_cases


class ValidationCasesTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.validation = Path(directory.name) / "val.csv"
        self.predictions = Path(directory.name) / "pred.csv"
        self.validation.write_text(
            "id,prompt_id,model,text\n1,p1,A,primero\n2,p2,C,segundo\n3,p3,A,tercero\n",
            encoding="utf-8",
        )
        self.hit = dict(id="1", prompt_id="p1", true_model="A", predicted_model="A",
                        prob_A="0.5", prob_B="0.25", prob_C="0.25")
        self.miss = dict(id="2", prompt_id="p2", true_model="C", predicted_model="A",
                         prob_A="0.9", prob_B="0.1", prob_C="0")

    def load(self, *rows):
        with self.predictions.open("w", encoding="utf-8", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=self.hit)
            writer.writeheader()
            writer.writerows(rows)
        return load_validation_cases(self.predictions, self.validation)

    def test_pairs_and_texts_follow_prediction_order(self):
        error, correct = self.load(self.miss, self.hit)
        self.assertEqual(error, dict(id="2", prompt_id="p2", true_model="C", predicted_model="A",
                                     rival="C", text="segundo"))
        self.assertEqual(correct, dict(id="1", prompt_id="p1", true_model="A", predicted_model="A",
                                       rival="B", text="primero"))

    def test_invalid_predictions_name_the_problem(self):
        for changes, diagnostic in (
            ({"id": "unknown"}, "ID ausente"), ({"prompt_id": "p2"}, "prompt"),
            ({"true_model": "B"}, "modelo real"), ({"predicted_model": "D"}, "probabilidad"),
            ({"prob_B": "NaN"}, "probabilidades"), ({"prob_B": "1.2"}, "probabilidades"),
            ({"prob_B": ""}, "probabilidad"),
        ):
            with self.subTest(changes=changes), self.assertRaisesRegex(ValueError, diagnostic):
                self.load(self.hit | changes)
        with self.assertRaisesRegex(ValueError, "ID repetido"):
            self.load(self.hit, self.hit)
