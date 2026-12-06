"""Selección de las clases que se comparan al retirar fragmentos."""

import unittest

from explicar_texto import measure_blocks
from informe_oclusiones import render_case, render_report


class OcclusionTests(unittest.TestCase):
    def test_selects_rival_once_from_the_complete_text(self):
        # Con el primer fragmento retirado, B adelanta a A y a C.
        logits = {(10, 20): (7, 5, 2), (20,): (3, 9, 4), (10,): (9, 6, 1)}
        cases = [
            # Modelo real, rival explícito, rival esperado, margen original, cambios.
            ("A", None, "B", 2, (8, -1)),
            ("C", None, "C", 5, (6, -3)),
            (None, None, "B", 2, (8, -1)),
            ("C", "B", "B", 2, (8, -1)),
        ]
        for true_model, rival, expected_rival, margin, changes in cases:
            with self.subTest(true_model=true_model, rival=rival):
                predicted, a, b, original, blocks = measure_blocks(
                    "uno dos", [10, 20], [(0, 3), (3, 7)], ["A", "B", "C"],
                    target=None, rival=rival, words_per_block=1,
                    get_logits=lambda tokens: logits[tuple(tokens)], true_model=true_model,
                )
                self.assertEqual((predicted, a, b, original), ("A", "A", expected_rival, margin))
                self.assertEqual(tuple(change for _, _, change in blocks), changes)

    def test_report_includes_each_fragment_and_preserves_signed_changes(self):
        case = render_case(
            "A&B cae", "A", "A", "C", 2.0, [(0, 3, 3.0), (3, 7, -1.5)],
            true_model="C", row_id="r1", prompt_id="p1", recomputed_prediction="B",
        )
        html = render_report(case, total=1, bulk=True)
        self.assertIn("r1", html)
        self.assertIn("Prompt p1", html)
        self.assertIn('data-outcome="Error"', html)
        self.assertIn("<td>A&amp;B</td><td>-1.0000</td><td>+3.0000</td>", html)
        self.assertIn("<td> cae</td><td>+3.5000</td><td>-1.5000</td>", html)
        self.assertIn("La nueva inferencia dio <b>B</b>", html)
