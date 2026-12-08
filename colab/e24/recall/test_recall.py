"""Check the guardrail, inference rule and paired interval mechanics."""
import itertools
import unittest

import numpy as np
import torch
from run_recall import EPOCHS, OFFSETS, decision, key, paired_intervals, qualifies, select
from metrics import counts


def row(miou,fpr,recall):
    return {'miou_18':miou,'background_point_fpr':fpr,'any_foreground_recall':recall}


class TestRecall(unittest.TestCase):
    def test_offset_only_recovers_background(self):
        s=torch.zeros(3,19)
        s[0,5]=1
        s[0,18]=1.15
        s[1,6]=1
        s[1,18]=.5
        s[2,2]=1
        s[2,18]=1
        self.assertTrue(torch.equal(s.argmax(-1),decision(s,0)))
        self.assertEqual(decision(s,.25).tolist(),[5,6,2])

    def test_development_limit_and_deterministic_selection(self):
        base=row(.40,.30,.90)
        table={'baseline':base}|{key(c):base for c in itertools.product(EPOCHS,OFFSETS)}
        table[key((10,0))]=row(.50,.10,.879)
        self.assertIsNone(select(table))
        self.assertTrue(qualifies(row(.41,.29,.88),base))
        self.assertFalse(qualifies(row(.40,.29,.99),base))
        self.assertFalse(qualifies(row(.41,.30,.99),base))
        table[key((5,.25))]=table[key((2,.25))]=row(.41,.29,.88)
        self.assertEqual(select(table),(2,.25))

    def test_bootstrap_uses_correct_background_and_recall_denominators(self):
        gt=np.array([0,0,18,18])
        a=np.tile(counts(gt,np.array([0,0,0,18])),(3,1,1))
        b=np.tile(counts(gt,np.array([0,18,18,18])),(3,1,1))
        ci=paired_intervals(a,b)
        np.testing.assert_allclose(ci['foreground_recall_difference'],[-.5,-.5])
        np.testing.assert_allclose(ci['background_point_fpr_difference'],[-.5,-.5])
        np.testing.assert_allclose(ci['miou_18_difference'],[-1/108,-1/108])


if __name__=='__main__': unittest.main()
