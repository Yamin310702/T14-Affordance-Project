import unittest
import numpy as np
from corruptions import corrupt,restrict,CONDITIONS
class CorruptionTests(unittest.TestCase):
 def setUp(self):
  self.xyz=np.random.default_rng(7).normal(size=(4,2048,3)).astype(np.float32);self.gt=np.tile(np.arange(2048)%19,(4,1)).astype(np.uint8)
 def test_clean_and_inputs_unchanged(self):
  before=self.xyz.copy();x,y,i=corrupt(self.xyz,self.gt,'a','clean');np.testing.assert_array_equal(x,self.xyz);np.testing.assert_array_equal(y,self.gt)
  for cond in CONDITIONS:corrupt(self.xyz,self.gt,'a',cond)
  np.testing.assert_array_equal(before,self.xyz)
 def test_removal_is_nested_unique_and_labels_follow_points(self):
  _,_,big=corrupt(self.xyz,self.gt,'a','drop_25');x,y,small=corrupt(self.xyz,self.gt,'a','drop_50')
  self.assertEqual(small.shape,(4,1024))
  for v in range(4):
   self.assertEqual(len(set(small[v])),1024);self.assertTrue(set(small[v])<=set(big[v]));np.testing.assert_array_equal(y[v],self.gt[v,small[v]]);np.testing.assert_array_equal(x[v],self.xyz[v,small[v]])
  np.testing.assert_array_equal(restrict(self.gt,small),y)
 def test_noise_deterministic_shared_severity_and_labels(self):
  a,y,i=corrupt(self.xyz,self.gt,'a','noise_001');b,_,_=corrupt(self.xyz,self.gt,'a','noise_002');again,_,_=corrupt(self.xyz,self.gt,'a','noise_001')
  np.testing.assert_array_equal(a,again);np.testing.assert_array_equal(y,self.gt);np.testing.assert_allclose(b-self.xyz,2*(a-self.xyz),atol=5e-7)
 def test_invalid_condition_rejected(self):
  with self.assertRaises(ValueError):corrupt(self.xyz,self.gt,'a','selected_after_results')
 def test_clean_reference_has_zero_degradation(self):
  from run_robustness import statistics
  ct=np.zeros((2,19,3),dtype=np.int64);ct[:,0,0]=100;ct[:,18,0]=100
  result=statistics({k:ct for k in ['baseline','e24','clean_baseline','clean_e24']})
  for values in result['changes'].values():self.assertTrue(all(v==0 for v in values.values()))
 def test_degradation_difference_signs(self):
  from run_robustness import statistics
  clean=np.zeros((2,19,3),dtype=np.int64);clean[:,0,0]=100;clean[:,18,0]=100
  base=np.zeros_like(clean);base[:,0]=[50,20,50];base[:,18]=[80,50,20]
  ours=np.zeros_like(clean);ours[:,0]=[80,10,20];ours[:,18]=[90,20,10]
  result=statistics({'baseline':base,'e24':ours,'clean_baseline':clean,'clean_e24':clean})
  d=result['changes']['degradation_difference']
  self.assertGreater(d['miou_18'],0);self.assertLess(d['background_point_fpr'],0);self.assertGreater(d['foreground_recall'],0)
if __name__=='__main__':unittest.main()
