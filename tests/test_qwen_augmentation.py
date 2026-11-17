import unittest
import pandas as pd
from tools.evaluate_qwen_augmentation import ROOT, CFG, make_plan, split_data

class QwenAugmentationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.original = pd.read_csv(ROOT / 'data/train.csv')
        # Assertions below describe the completed v004 experiment, not a mutable
        # collection whose CLI rows the user has since requested deleting.
        cls.extra = pd.read_csv(ROOT / 'outputs/augmentation_v004/kaggle_v3_results/samples_evaluated.csv')
        cls.test = pd.read_csv(ROOT / 'data/test.csv')

    def test_derivatives_of_held_out_prompts_are_excluded(self):
        fit, valid, extra, excluded = split_data(self.original, self.extra, self.test)
        self.assertEqual((len(fit), len(valid), len(extra), len(excluded)), (2159, 540, 700, 156))
        self.assertFalse(set(valid.prompt_id) & set(extra.source_prompt_group))
        self.assertTrue(set(excluded.source_prompt_group) <= set(valid.prompt_id))
        self.assertEqual(len(extra[extra.model != extra.target]), 46)

    def test_unsupported_label_substitution_is_rejected(self):
        extra = self.extra.copy()
        extra.loc[0, 'training_target'] = 'kimi-k3'
        with self.assertRaises(AssertionError):
            split_data(self.original, extra, self.test)

    def test_training_batches_preserve_prompt_and_distinct_authors(self):
        fit, _, extra, _ = split_data(self.original, self.extra, self.test)
        mixed = pd.concat([fit, extra], ignore_index=True)
        plan = make_plan(mixed, steps=300)
        self.assertEqual(len(plan), 300 * CFG['accum'])
        self.assertEqual(plan, make_plan(mixed, steps=300))
        for idx in plan:
            batch = mixed.iloc[idx]
            self.assertEqual(batch.sampling_group.nunique(), 1)
            self.assertEqual(batch.target.nunique(), CFG['group'])

if __name__ == '__main__':
    unittest.main()
