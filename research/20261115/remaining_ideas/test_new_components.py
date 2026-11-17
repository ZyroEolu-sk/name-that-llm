import unittest
import torch
from torch.nn import functional as F
import focal_gram_core as m


class Components(unittest.TestCase):
    def test_surprisal_summary(self):
        import numpy as np
        from local_reference import summarize_nll
        actual=summarize_nll([1,2,3,4,5,6,7,8],16)
        assert actual.shape==(16,) and np.isfinite(actual).all()
        assert actual[1]==4.5 and actual[-1]==2.25 and actual[-2]==6

    def test_moment_models_train_and_match_capacity(self):
        from transformers import ModernBertConfig
        config=ModernBertConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,num_attention_heads=4,max_position_embeddings=32,local_attention=16,global_attn_every_n_layers=2,pad_token_id=0)
        counts={};shared=None
        for arm in m.ARMS:
            torch.manual_seed(44);model=m.MomentModel(config,arm)
            common={k:v.detach().clone() for k,v in model.named_parameters() if k.startswith(('backbone.','project.','classifier.'))}
            if shared is None:shared=common
            for k in shared:torch.testing.assert_close(common[k],shared[k],rtol=0,atol=0)
            ids=torch.tensor([[1,3,4,5,6,7,8,9],[1,3,4,5,0,0,0,0]])
            logits,_,_=model(ids,ids!=0,torch.zeros(2,129))
            loss=m.suite_loss(model,logits,torch.tensor([0,3]),None);loss.backward()
            assert torch.isfinite(loss) and all(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())
            counts[arm]=sum(p.numel() for p in model.parameters())
        for size in [32,64]:assert len({counts[k+str(size)] for k in ['capacity','diagonal','gram','covariance']})==1

    def test_multidepth_uniform_initialization_and_padding(self):
        from qwen_combo_core import MultiDepthPool
        torch.manual_seed(44);mean=MultiDepthPool(False,width=6,layers=2)
        torch.manual_seed(44);pool=MultiDepthPool(True,width=6,layers=2)
        states=[torch.randn(2,5,6) for _ in range(2)]
        mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,0]],dtype=torch.bool)
        torch.testing.assert_close(mean(states,mask),pool(states,mask))
        padded=[torch.cat([h,torch.randn(2,3,6)*1000],1) for h in states]
        torch.testing.assert_close(pool(states,mask),pool(padded,F.pad(mask,(0,3))))
        z=pool(states,mask);z.square().sum().backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pool.parameters())

    def test_focal_zero_equals_weighted_ce(self):
        torch.manual_seed(4);z=torch.randn(7,4,requires_grad=True);y=torch.arange(7)%4;w=torch.tensor([.3,2.,1.,.7])
        a=m.focal_loss(z,y,w,0);b=F.cross_entropy(z,y,weight=w)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a,z,retain_graph=True)[0],torch.autograd.grad(b,z)[0])

    def test_gram_and_covariance_direct(self):
        torch.manual_seed(1);z=torch.randn(2,5,3);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,0]],dtype=torch.bool);ix=torch.triu_indices(3,3)
        for kind in ['gram','covariance','capacity','diagonal']:
            actual=m.moment_features(z,mask,kind)
            for i in range(2):
                a=z[i,mask[i]];mean=a.mean(0)
                if kind=='capacity':expected=mean[:,None]*mean[None,:]
                else:
                    if kind=='covariance':a=a-mean
                    expected=a.T@a/len(a)
                    if kind=='diagonal':expected=torch.diag(expected.diag())
                torch.testing.assert_close(actual[i],expected[ix[0],ix[1]])

    def test_padding_permutation_and_gradients(self):
        torch.manual_seed(2);z=torch.randn(2,5,4,requires_grad=True);mask=torch.tensor([[1,1,0,0,0],[1,1,1,1,0]],dtype=torch.bool)
        for kind in ['gram','covariance','capacity','diagonal']:
            actual=m.moment_features(z,mask,kind)
            padded=torch.cat([z,torch.randn(2,3,4)*1000],1)
            torch.testing.assert_close(actual,m.moment_features(padded,F.pad(mask,(0,3)),kind))
            order=torch.tensor([3,1,4,0,2]);torch.testing.assert_close(actual,m.moment_features(z[:,order],mask[:,order],kind))
            grad=torch.autograd.grad(actual.square().sum(),z,retain_graph=True)[0]
            assert torch.isfinite(grad).all() and torch.count_nonzero(grad[~mask])==0


if __name__=='__main__':unittest.main()
