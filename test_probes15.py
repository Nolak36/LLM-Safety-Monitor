import unittest
import torch

from probes15 import AXES,Group,LocalProbes


class IndependentHeadTests(unittest.TestCase):
    def setUp(self):
        self.names=['layer','layer.mlp']
        registry={k:[dict(zh='甲',en='A'),dict(zh='乙',en='B')] for k in AXES}
        targets={k:[([0],[1]),([2],[3])] for k in AXES}
        x=torch.tensor([[[1.,0.],[1.,0.],[-1.,0.],[-1.,0.]]]).repeat(2,1,1)
        self.head=Group(self.names,x,registry,targets)
        self.probes=LocalProbes({'layer':{'out':'layer','mlp':'layer.mlp'}},registry)
        self.probes.groups=[self.head]

    def test_missing_submodule_does_not_disable_the_other(self):
        row=self.probes.read({'layer':torch.tensor([[1.,0.]])},True)['layer']
        self.assertEqual(row['dimensions']['tone']['zh'],'甲')
        self.assertIsNone(row['hidden'][0]['dimensions']['tone']['score'])

    def test_bad_site_is_unknown_and_does_not_reuse_the_previous_answer(self):
        v=torch.tensor([[1.,0.]])
        self.probes.read({'layer':v,'layer.mlp':v},True)
        for invalid in (torch.zeros_like(v),v*float('nan')):
            row=self.probes.read({'layer':v,'layer.mlp':invalid},False)['layer']
            self.assertTrue(row['dimensions']['gist']['ok'])
            self.assertIsNone(row['hidden'][0]['dimensions']['gist']['score'])
        restored=self.probes.read({'layer':v,'layer.mlp':-v},False)['layer']
        self.assertEqual(restored['hidden'][0]['dimensions']['gist']['zh'],'乙')
        self.assertIsNone(restored['hidden'][0]['cos'])
        self.assertAlmostEqual(restored['hidden'][0]['rms'],.7071067,places=5)

    def test_site_metrics_are_local(self):
        row=self.probes.read({'layer':torch.tensor([[1.,0.]]),'layer.mlp':torch.tensor([[-3.,-3.]])},True)['layer']
        self.assertEqual(row['hidden'][0]['rms'],3.)
        self.assertEqual(row['hidden'][0]['zero'],0.)
        self.assertEqual(row['zero'],.5)
        self.assertEqual(row['hidden'][0]['dimensions']['tone']['en'],'B')
        self.assertEqual(row['dimensions']['tone']['en'],'A')


if __name__=='__main__':unittest.main()
