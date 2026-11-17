import unittest
import numpy as np
from threshold_check import adjust, fit_bias, select_on_development


class ThresholdTests(unittest.TestCase):
    def test_threshold_equivalence(self):
        p = np.array([[.2, .3, .5], [.45, .45, .1]])
        bias = np.array([.25, -.5, 1.])
        np.testing.assert_array_equal(adjust(p, bias).argmax(1), (p / np.exp(-bias)).argmax(1))
        np.testing.assert_allclose(adjust(p, np.zeros(3)), p)

    def test_fit_reduces_systematic_overprediction(self):
        y = np.tile([0, 1], 12)
        p = np.tile([[.8, .2], [.6, .4]], (12, 1))
        bias = fit_bias(p, y)
        self.assertGreater((adjust(p, bias).argmax(1) == y).mean(), (p.argmax(1) == y).mean())
        chosen = select_on_development(p, y, np.repeat(np.arange(12), 2), ['a', 'b'])
        for fold in chosen['folds']:
            self.assertTrue(set(fold['fit_prompts']).isdisjoint(fold['validation_prompts']))

    def test_perfect_classifier_keeps_identity(self):
        y = np.tile([0, 1], 12)
        p = np.eye(2)[y] * .8 + .1
        chosen = select_on_development(p, y, np.repeat(np.arange(12), 2), ['a', 'b'])
        self.assertEqual(chosen['strength'], 0)
        np.testing.assert_array_equal(chosen['bias'], [0, 0])


if __name__ == '__main__':
    unittest.main()
