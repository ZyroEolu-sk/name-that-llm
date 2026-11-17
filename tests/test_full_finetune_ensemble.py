import importlib.util
from pathlib import Path
import sys
import unittest
import numpy as np
import pandas as pd
import torch
from transformers import ModernBertConfig

ROOT=Path(__file__).resolve().parents[1]
def module(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m
module('linguistic_library',ROOT/'research/20261108/style_adapter_memory/implementation.py')
c=module('full_core',ROOT/'research/20261109/full_finetune_ensemble/core.py')

class EnsembleTests(unittest.TestCase):
    def test_groups_and_scaling_exclude_reserved(self):
        frame=pd.read_csv(ROOT/'data/train.csv');s=c.split_indices(frame)
        self.assertFalse(set(frame.prompt_id.iloc[s['inner_fit']])&set(frame.prompt_id.iloc[s['outer_valid']]))
        x=np.zeros((len(frame),129),np.float32);x[s['outer_valid']]=999
        mean,scale=c.scale_fit(x,s['inner_fit']);self.assertTrue(np.all(mean==0));self.assertTrue(np.all(scale==1))

    def test_weights_and_standardization(self):
        rng=np.random.RandomState(4);a=rng.randn(100,18)
        self.assertTrue(np.allclose(c.normalize(a),c.normalize(7*a+19)))
        y=a.argmax(-1);b=-a
        weights,grid=c.choose_weights([a,b,a],y)
        self.assertTrue(np.isclose(sum(weights),1));self.assertGreaterEqual(np.count_nonzero(weights),2)
        self.assertEqual(c.balanced_accuracy_score(y,c.weighted_scores([a,b,a],weights).argmax(-1)),1.)

    def test_full_backbone_and_style_gradients_update(self):
        torch.set_num_threads(2)
        cfg=ModernBertConfig(vocab_size=100,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,
                            max_position_embeddings=64,local_attention=16,global_attn_every_n_layers=2,reference_compile=False,pad_token_id=0)
        for arm in ['plain','linguistic_memory']:
            model=c.FullClassifier(cfg,arm);self.assertTrue(all(p.requires_grad for p in model.parameters()))
            data=dict(input_ids=torch.randint(1,99,(4,16)),attention_mask=torch.ones(4,16,dtype=torch.long),
                      numeric=torch.randn(4,129),seq=torch.ones(4,16,3,dtype=torch.long))
            initial=model.backbone.embeddings.tok_embeddings.weight.detach().clone()
            optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
            logits,memory=model(**data);loss=torch.nn.functional.cross_entropy(logits,torch.arange(4))
            if memory is not None:loss=loss+.05*torch.nn.functional.cross_entropy(memory,torch.arange(4))
            loss.backward()
            self.assertEqual([n for n,p in model.named_parameters() if p.grad is None],[])
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters()))
            optimizer.step();self.assertFalse(torch.equal(initial,model.backbone.embeddings.tok_embeddings.weight))

if __name__=='__main__':unittest.main()
