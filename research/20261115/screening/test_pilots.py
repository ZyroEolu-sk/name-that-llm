import unittest
import torch
import focal_gram as f
import qwen_combo as q


class Pilots(unittest.TestCase):
    def test_short_budgets_and_isolated_paths(self):
        self.assertEqual(f.ARMS,['ce_smooth','ce','focal2','capacity32','gram32'])
        self.assertEqual(f.POLICY['max_steps'],1200)
        self.assertEqual(f.POLICY['minimum_steps'],300)
        self.assertIs(f.plateau_update.__defaults__[0],f.POLICY)
        self.assertEqual(q.LORA_SPEC['max_steps'],300)
        self.assertEqual(q.FOLLOW_SPEC['gpu_arms'],['many8_mean','many8_pool'])
        self.assertIn('screening_',str(f.CAMPAIGN))
        self.assertIn('screening_',str(q.FOLLOWUP))

    def test_focal_zero_is_ce(self):
        torch.manual_seed(1);z=torch.randn(5,3,requires_grad=True);y=torch.tensor([0,1,2,1,0]);w=torch.tensor([1.,2.,.5])
        a=f.focal_loss(z,y,w,0);b=torch.nn.functional.cross_entropy(z,y,weight=w)
        torch.testing.assert_close(a,b)
        torch.testing.assert_close(torch.autograd.grad(a,z,retain_graph=True)[0],torch.autograd.grad(b,z)[0])

    def test_pool_starts_as_mean(self):
        torch.manual_seed(44);a=q.MultiDepthPool(False,width=6,layers=2)
        torch.manual_seed(44);b=q.MultiDepthPool(True,width=6,layers=2)
        h=[torch.randn(2,5,6) for _ in range(2)];mask=torch.tensor([[1,1,1,0,0],[1,1,1,1,0]],dtype=torch.bool)
        torch.testing.assert_close(a(h,mask),b(h,mask))


if __name__=='__main__':unittest.main()
