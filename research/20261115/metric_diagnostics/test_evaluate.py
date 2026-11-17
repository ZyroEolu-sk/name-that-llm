"""Independent checks of metric arithmetic, pairing and prediction alignment."""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score, log_loss

from evaluate import bootstrap, load_predictions, metrics


class MetricsTests(unittest.TestCase):
    def setUp(self):
        self.labels = ["a", "b", "c"]
        self.y = np.tile(np.arange(3), 5)
        self.prompts = np.repeat(np.arange(5), 3)
        rng = np.random.default_rng(12)
        self.p = rng.dirichlet(np.ones(3), len(self.y))

    def test_against_sklearn(self):
        score, authors, cm, _ = metrics(self.y, self.p, self.labels)
        pred = self.p.argmax(1)
        self.assertAlmostEqual(score["balanced_accuracy"], balanced_accuracy_score(self.y, pred))
        self.assertAlmostEqual(score["macro_f1"], f1_score(self.y, pred, average="macro", zero_division=0))
        self.assertAlmostEqual(score["log_loss"], log_loss(self.y, self.p))
        self.assertEqual(cm.sum(), len(self.y))
        self.assertEqual(authors.support.tolist(), [5, 5, 5])

    def test_unpredicted_class(self):
        p = np.tile([1., 0., 0.], (len(self.y), 1))
        score, authors, _, _ = metrics(self.y, p, self.labels)
        self.assertAlmostEqual(score["macro_f1"], f1_score(self.y, p.argmax(1), average="macro", zero_division=0))
        self.assertEqual(authors.precision.tolist(), [1 / 3, 0, 0])
        self.assertTrue(np.isfinite(score["log_loss"]))

    def test_paired_bootstrap_matches_direct_resampling(self):
        from evaluate import POLICY
        actual = bootstrap(self.y, self.p, self.prompts, self.labels)
        same = bootstrap(self.y, self.p.copy(), self.prompts, self.labels)
        for key in actual:
            np.testing.assert_array_equal(actual[key] - same[key], 0)
        rng = np.random.default_rng(POLICY["bootstrap"]["seed"])
        draws = rng.integers(5, size=(POLICY["bootstrap"]["draws"], 5))
        for b in range(8):
            ix = np.concatenate([np.flatnonzero(self.prompts == g) for g in draws[b]])
            pred = self.p[ix].argmax(1)
            self.assertAlmostEqual(actual["balanced_accuracy"][b], balanced_accuracy_score(self.y[ix], pred))
            self.assertAlmostEqual(actual["macro_f1"][b], f1_score(self.y[ix], pred, average="macro"))
            self.assertAlmostEqual(actual["log_loss"][b], log_loss(self.y[ix], self.p[ix]))

    def test_align_rows_and_columns_and_reject_corruption(self):
        ids = [str(i) for i in range(len(self.y))]
        order = np.arange(len(ids))[::-1]
        columns = [2, 0, 1]
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "p.npz"
            np.savez(path, probabilities=self.p[order][:, columns], ids=np.array(ids)[order], labels=np.array(self.labels)[columns])
            np.testing.assert_allclose(load_predictions(path, ids, self.labels, self.y), self.p)
            np.savez(path, probabilities=self.p, ids=["duplicate"] * len(ids), labels=self.labels)
            with self.assertRaises(AssertionError):
                load_predictions(path, ids, self.labels, self.y)
            np.savez(path, probabilities=self.p * 2, ids=ids, labels=self.labels)
            with self.assertRaises(AssertionError):
                load_predictions(path, ids, self.labels, self.y)
            np.savez(path, probabilities=self.p, ids=ids, labels=self.labels, targets=(self.y + 1) % 3)
            with self.assertRaises(AssertionError):
                load_predictions(path, ids, self.labels, self.y)


if __name__ == "__main__":
    unittest.main()
