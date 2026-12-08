import unittest
import numpy as np
from run_e20 import predict,counts,score,select_setting

class E20Tests(unittest.TestCase):
 def test_zero_bias_preserves_argmax_ties(self):
  logits=np.full((3,19),-2.0);logits[0,3]=.2;logits[0,18]=.2;logits[1,0]=.3;logits[1,18]=.1;logits[2,2]=.1;logits[2,18]=.3
  fg=logits[:,:18].argmax(1);margin=logits[np.arange(3),fg]-logits[:,18]
  np.testing.assert_array_equal(predict(margin,fg,0),logits.argmax(1))
 def test_bias_can_remove_false_positives_without_losing_true_positives(self):
  gt=np.array([0,0,18,18]);fg=np.array([0,0,0,0]);m=np.array([1.,1.,.1,.1])
  a=score(counts(gt,predict(m,fg,0)));b=score(counts(gt,predict(m,fg,.2)))
  self.assertEqual((a['miou_18'],a['background_point_fpr']),(.5,1.))
  self.assertEqual((b['miou_18'],b['background_point_fpr']),(1.,0.))
 def test_conservative_bias_never_adds_or_switches_foreground(self):
  rng=np.random.default_rng(1);margin=rng.normal(size=1000);fg=rng.integers(0,18,1000)
  a=predict(margin,fg,0);b=predict(margin,fg,.3)
  self.assertTrue(np.all((b==18)|(b==a)))
 def test_selector_requires_both_gains_and_uses_smallest_tied_bias(self):
  table=[{'b':0,'miou_18':.4,'background_point_fpr':.3},{'b':.1,'miou_18':.45,'background_point_fpr':.2},{'b':.2,'miou_18':.45,'background_point_fpr':.1},{'b':.3,'miou_18':.3,'background_point_fpr':0.}]
  self.assertEqual(select_setting(table),.1)
  self.assertEqual(select_setting([table[0],table[-1]]),0.)
if __name__=='__main__':unittest.main()
