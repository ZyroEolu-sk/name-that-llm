"""CPU checks for the private Kaggle experiment's evaluation boundaries."""

import importlib.util
from pathlib import Path
import unittest

import numpy as np
import pandas as pd

PATH = Path(__file__).resolve().parents[1] / 'notebooks/kaggle/dual_lora/run_experiment.py'
SPEC = importlib.util.spec_from_file_location('kaggle_experiment', PATH)
experiment = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(experiment)


class KaggleExperimentTests(unittest.TestCase):
    def setUp(self):
        self.frame = pd.DataFrame({'id': list('abcdef'), 'prompt_id': ['p1', 'p1', 'p2', 'p2', 'p3', 'p3'],
                                   'text': ['text'] * 6, 'model': ['A', 'B'] * 3})
        self.reference = {'partitions': {'fit': ['b', 'a'], 'selection': ['c', 'd'], 'holdout': ['e', 'f']}}

    def test_saved_ids_preserve_source_order_and_prompt_boundaries(self):
        frames = experiment.split_frames(self.frame, self.reference)
        self.assertEqual(frames['fit'].id.tolist(), ['a', 'b'])
        self.assertEqual(frames['development'].id.tolist(), list('abcd'))
        self.assertEqual(frames['holdout'].id.tolist(), list('ef'))

    def test_prompt_overlap_is_rejected_even_with_distinct_ids(self):
        self.frame.loc[2, 'prompt_id'] = 'p1'
        with self.assertRaises(AssertionError):
            experiment.split_frames(self.frame, self.reference)

    def test_duplicate_partition_membership_is_rejected(self):
        self.reference['partitions']['selection'] = ['b', 'd']
        with self.assertRaises(AssertionError):
            experiment.split_frames(self.frame, self.reference)

    def test_refit_never_uses_holdout_labels_for_selection(self):
        paths = {name: name for name in ['fit', 'selection', 'development', 'holdout', 'train', 'test']}
        for stage, source, target in [('holdout_fit', 'development', 'holdout'), ('final', 'train', 'test')]:
            job = experiment.make_jobs(stage, paths, ['A', 'B'], {'modernbert': 1.0}, {'modernbert': 5})[0]
            config = job['config']
            self.assertEqual(config['train_csv'], source)
            self.assertEqual(config['predict_csv'], target)
            self.assertIsNone(config['validation_csv'])
            self.assertEqual(config['epochs'], 5)
            self.assertEqual(config['schedule_epochs'], 12)

    def test_grid_can_drop_all_but_one_component(self):
        candidates = experiment.candidate_weights()
        for name in list(experiment.NEURAL) + experiment.CLASSICAL:
            self.assertIn({name: 1.0}, candidates)
        self.assertTrue(all(np.isclose(sum(weights.values()), 1) for weights in candidates))

    def test_combination_is_invariant_to_logit_scale_and_offset(self):
        scores = np.array([[0.0, 1.0, 2.0], [-2.0, 3.0, 1.0]])
        actual = experiment.combine({'a': scores, 'b': 10 * scores + 100}, {'a': 0.5, 'b': 0.5})
        np.testing.assert_allclose(actual, experiment.normalized(scores), atol=1e-6)
        with self.assertRaises(ValueError):
            experiment.normalized(np.array([[np.nan, 1]]))


if __name__ == '__main__':
    unittest.main()
