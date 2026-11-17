import importlib.util
from pathlib import Path
import unittest
import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location('style_memory_core',ROOT/'research/20261108/style_adapter_memory/implementation.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
torch.set_num_threads(2)


class MemoryTests(unittest.TestCase):
    def test_batches_cover_each_original_once_including_single_group_tail(self):
        frame=pd.DataFrame({'prompt_id':np.repeat(np.arange(34),18)})
        batch=m.grouped_batches(frame,42)
        self.assertTrue(np.array_equal(np.sort(np.concatenate(batch)),np.arange(len(frame))))
        self.assertTrue(all(frame.iloc[x].prompt_id.nunique()>=2 for x in batch))

    def test_padding_does_not_change_linguistic_representation(self):
        m.seed_all(42);encoder=m.LinguisticEncoder().eval()
        numeric=torch.randn(2,129);seq=torch.zeros(2,12,3,dtype=torch.long)
        seq[:,:7,0]=5;seq[:,:7,1]=3;seq[:,:7,2]=2
        longer=torch.cat([seq,torch.zeros(2,20,3,dtype=torch.long)],dim=1)
        with torch.no_grad():
            a=encoder(numeric,seq);b=encoder(numeric,longer)
            blank=encoder(numeric,torch.zeros_like(seq))
        self.assertTrue(torch.allclose(a,b,atol=2e-6))
        self.assertTrue(torch.isfinite(blank).all())

    def test_contrast_favors_author_signal_over_prompt_signal(self):
        y=torch.tensor([0,1,2,0,1,2]);g=torch.tensor([0,0,0,1,1,1])
        authors=torch.eye(3)[y];topics=torch.eye(2)[g]
        self.assertLess(float(m.contrastive_loss(authors,y,g)),float(m.contrastive_loss(topics,y,g)))
        z=torch.randn(6,8,requires_grad=True);m.contrastive_loss(z,y,g).backward()
        self.assertTrue(torch.isfinite(z.grad).all())
        self.assertEqual(float(m.contrastive_loss(z,y,torch.zeros_like(g))),0.)

    def test_common_parameters_have_identical_initialization(self):
        m.seed_all(42);a=m.StyleMemoryClassifier('control',context_dim=16)
        m.seed_all(42);b=m.StyleMemoryClassifier('memory',context_dim=16)
        self.assertTrue(all(torch.equal(a.state_dict()[k],v) for k,v in b.state_dict().items()))

    def test_memory_learns_and_inference_does_not_write(self):
        m.seed_all(42);model=m.StyleMemoryClassifier('memory',context_dim=16)
        args=(torch.randn(6,16),torch.randn(6,18),torch.randn(6,129),torch.zeros(6,12,3,dtype=torch.long))
        logits,z,mem,gate=model(*args)
        loss=torch.nn.functional.cross_entropy(logits,torch.arange(6))+torch.nn.functional.cross_entropy(mem,torch.arange(6))
        loss.backward();self.assertTrue(torch.isfinite(model.slots.grad).all())
        self.assertGreater(float(model.slots.grad.abs().sum()),0)
        model.eval();before={k:v.clone() for k,v in model.state_dict().items()}
        with torch.no_grad():out=model(*args)
        self.assertTrue(all(torch.equal(before[k],v) for k,v in model.state_dict().items()))
        self.assertTrue(torch.isfinite(out[0]).all())
        self.assertTrue((out[3]>0).all() and (out[3]<.5).all())

    def test_feature_inventory_is_exact_and_finite(self):
        extractor=m.load_style_definitions()['extract_style']
        for text in ['', 'The cat, the dog.', 'x = 3.0; f(x) = α']:
            f=extractor(text);self.assertEqual(len(f),129)
            self.assertTrue(np.isfinite(list(f.values())).all())


if __name__=='__main__':unittest.main()
