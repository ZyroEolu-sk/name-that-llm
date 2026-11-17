import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
from scipy import sparse

p=Path(__file__).resolve().parents[1]/'research/20261108/methods.py'
spec=importlib.util.spec_from_file_location('research_methods',p)
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)

class ResearchMethodsTests(unittest.TestCase):
    def test_stable_author_contrast_and_prompt_only_nuisance(self):
        y=np.tile(np.arange(4),12);g=np.repeat(np.arange(12),4)
        X=sparse.csr_matrix(np.column_stack([y.astype(float),g.astype(float)]))
        w,diag=m.cross_prompt_reliability(X,y,g,4,42)
        np.testing.assert_allclose(w,[1.,0.],atol=1e-6)
        self.assertEqual(diag['complete_training_prompts'],12)

    def test_missing_author_group_does_not_bias_contrasts(self):
        y=np.r_[np.tile(np.arange(4),12),[0,1,2]];g=np.r_[np.repeat(np.arange(12),4),[99]*3]
        selected,complete=m.balanced_prompt_rows(y,g,4)
        self.assertEqual(len(complete),12);self.assertEqual(len(selected),48)

    def test_zero_intervention_is_exact_control(self):
        X=sparse.csr_matrix([[1.,2.],[0.,1.]])
        self.assertIs(m.representation(X,None,np.zeros(2),'stability',0.),X)
        self.assertIs(m.representation(X,None,None,'distortion',0.),X)

    def test_distortion_preserves_function_words_punctuation_and_case(self):
        self.assertEqual(m.distort('The remarkable discovery, in 2026.'),'The x x, in #.')
        self.assertEqual(m.distort('The CAT, in 2026.',multiple=True),'The XXX, in ####.')

    def test_target_vocabulary_is_not_fitted(self):
        v=m.Views(False);v.fit_transform(['the unique training alpha.']*3+['we use beta.']*3)
        v.transform(['unseenquasar heldouttoken'])
        self.assertNotIn('heldouttoken',v.word.vocabulary_)
        self.assertNotIn('unseenquasar',v.word.vocabulary_)

if __name__=='__main__': unittest.main()
