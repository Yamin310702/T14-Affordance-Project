"""Label/input alignment, strict selection, fixed locks and confirmation export."""
import copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import run_e27_cpu as r
from noise import perturb,CONDITIONS
class E27Tests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2)
 def table(self):
  table={}
  for condition in CONDITIONS:
   base={'miou_18':.4,'background_point_fpr':.3,'any_foreground_recall':.9}
   old={'miou_18':.41,'background_point_fpr':.29,'any_foreground_recall':.895}
   table[condition]={'baseline':base,'e24_fixed':old}
   for m in r.METHODS:
    for e in r.EPOCHS:
     for b in r.OFFSETS:table[condition][r.key(m,e,b)]=old.copy()
  return table
 def candidate(self,table,method='noise_aug'):
  for cond in CONDITIONS:
   table[cond][r.key(method,5,.5)]={'miou_18':.42,'background_point_fpr':.28,'any_foreground_recall':.895}
 def test_mixed_inputs_preserve_view_label_order(self):
  f=torch.stack([torch.full((4,8),float(i)) for i in range(6)])
  self.assertEqual(r.inputs(f,'noise_aug')[:,0,0].tolist(),[4,5,2,3])
  self.assertEqual(r.inputs(f,'clean_continue')[:,0,0].tolist(),[0,1,2,3])
 def test_noise_deterministic_phase_separated_and_nonmutating(self):
  x=np.zeros((4,2048,3),np.float32);a=perturb(x,'shape','development',.01)
  np.testing.assert_array_equal(a,perturb(x,'shape','development',.01))
  self.assertFalse(np.array_equal(a,perturb(x,'shape','confirmation',.01)))
  np.testing.assert_allclose(perturb(x,'shape','development',.02),2*a,atol=1e-7)
  self.assertTrue(np.all(x==0))
 def test_no_gain_blocks_confirmation(self):
  t=self.table();chosen,q=r.select(t);self.assertIsNone(chosen['noise_aug']);self.assertFalse(q['noise_aug'])
  with self.assertRaises(ValueError):r.locked_choices({'results':t,'selected_candidates':chosen,'qualified':q,'training_record_sha256':'a'},'a')
 def test_clean_or_any_noise_failure_disqualifies(self):
  for cond,field,value in [('clean','miou_18',.40),('noise_001','background_point_fpr',.31),('noise_002','any_foreground_recall',.87)]:
   t=self.table();self.candidate(t);t[cond][r.key('noise_aug',5,.5)][field]=value
   self.assertIsNone(r.select(t)[0]['noise_aug'])
 def test_selection_and_changed_lock_rejection(self):
  t=self.table();self.candidate(t);chosen,q=r.select(t)
  self.assertEqual(chosen['noise_aug'],[5,.5]);self.assertFalse(q['clean_continue'])
  dev={'results':t,'selected_candidates':chosen,'qualified':q,'training_record_sha256':'fixed'}
  self.assertEqual(r.locked_choices(dev,'fixed')['noise_aug'],[(5,.5)])
  changed=copy.deepcopy(dev);changed['selected_candidates']['noise_aug']=[10,1.]
  with self.assertRaises(ValueError):r.locked_choices(changed,'fixed')
  with self.assertRaises(ValueError):r.locked_choices(dev,'different')
 def test_joint_verdict_requires_both_noises_and_clean_guard(self):
  good={'miou_18_difference':[.001,.01],'background_point_fpr_difference':[-.02,-.001],'foreground_recall_difference':[-.01,0.]}
  ci={c:{name:copy.deepcopy(good) for name in ['baseline','e24_fixed','clean_continue']} for c in CONDITIONS}
  self.assertTrue(r.verdict(ci)['augmentation_attribution_vs_clean_control'])
  ci['noise_002']['e24_fixed']['miou_18_difference']=[-.001,.01]
  self.assertFalse(r.verdict(ci)['joint_noise_improvement_vs_E24'])
 def test_checkpoint_integrity(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);(root/'train').mkdir();artifacts={}
   for seed in r.SEEDS:
    name=f'noise_aug_{seed}_2';p=root/'train'/(name+'.pt');torch.save(r.ResidualAdapter().state_dict(),p);artifacts[name]={'name':p.name,'sha256':r.sha(p)}
   args=SimpleNamespace(run=root);models=r.load_new(args,{'checkpoints':artifacts},{'noise_aug':[(2,.5)]},'cpu');self.assertEqual(len(models[('noise_aug',2)]),3)
   p=root/'train'/artifacts[f'noise_aug_{r.SEEDS[0]}_2']['name'];p.write_bytes(b'changed')
   with self.assertRaises(ValueError):r.load_new(args,{'checkpoints':artifacts},{'noise_aug':[(2,.5)]},'cpu')
 def test_confirmation_exports_all_conditions_and_seeds(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);out=root/'out';out.mkdir();a=SimpleNamespace(stage='confirmation')
   heads={(m,5):[r.ResidualAdapter().eval() for _ in r.SEEDS] for m in r.METHODS}
   f=torch.randn(4,2048,512);text=torch.randn(512,19);labels=np.tile(np.arange(2048)%19,(4,1)).astype(np.uint8)
   row={'shape_id':'fake','partial':{str(v):{'coordinate':np.zeros((2048,3),np.float32)} for v in range(4)}}
   with patch.object(r,'load_new',return_value=heads),patch.object(r,'inherited',side_effect=lambda *args:r.ResidualAdapter()),patch.object(r,'extract_xyz',return_value=f),patch.object(r.ref,'labels',return_value=labels):
    tables,counts,evidence=r.evaluate(a,[row,row],np.zeros((2,18),bool),SimpleNamespace(logit_scale=torch.tensor(1.)),text,lambda x:(x,None,None),'cpu',{}, {m:[(5,.5)] for m in r.METHODS},out)
   self.assertEqual(set(tables),set(CONDITIONS))
   for c in CONDITIONS:
    self.assertEqual(len(tables[c]),10);self.assertEqual(counts[c]['baseline'].shape,(2,19,3))
    self.assertEqual(evidence[c]['predictions_sha256'],r.sha(out/c/'predictions.npz'))
 def test_identical_paired_counts_zero_intervals(self):
  ct=np.zeros((2,19,3),int);ct[:,0,0]=100;ct[:,18,0]=100
  self.assertTrue(all(v==[0.,0.] for v in r.paired(ct,ct).values()))
if __name__=='__main__':unittest.main()
