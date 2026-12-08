"""Meaningful objective, alignment, selection and evidence tests."""
import copy,tempfile,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
import torch
import torch.nn.functional as F
import run_e28 as r
from losses import objective,teacher_targets,BG_WEIGHT,KD_WEIGHT,TEMPERATURE
class E28Tests(unittest.TestCase):
 def setUp(self):torch.set_num_threads(2)
 def table(self):
  out={}
  for c in r.CONDITIONS:
   out[c]={'baseline':dict(miou_18=.4,background_point_fpr=.3,any_foreground_recall=.9),'e24_fixed':dict(miou_18=.41,background_point_fpr=.29,any_foreground_recall=.895)}
   for m in r.METHODS:
    for e in r.EPOCHS:
     for b in r.OFFSETS:out[c][r.key(m,e,b)]=out[c]['e24_fixed'].copy()
  return out
 def improve(self,t,m,value=.42):
  for c in r.CONDITIONS:t[c][r.key(m,5,.5)]=dict(miou_18=value,background_point_fpr=.28,any_foreground_recall=.895)
 def test_noise_only_exact_weighted_CE(self):
  s=torch.randn(4,9,19,requires_grad=True);y=torch.randint(0,19,(4,9));w=torch.arange(1,20).float()
  loss,p=objective(s,y,w,'noise_aug');self.assertTrue(torch.equal(loss,F.cross_entropy(s.reshape(-1,19),y.reshape(-1),weight=w)))
  self.assertEqual(float(p['background']),0.);self.assertEqual(float(p['consistency']),0.)
 def test_background_penalty_does_not_use_foreground_points(self):
  s=torch.randn(1,3,19,requires_grad=True);y=torch.tensor([[18,2,4]])
  _,p=objective(s,y,torch.ones(19),'bg_protect');g=torch.autograd.grad(p['background'],s)[0]
  self.assertTrue(torch.equal(g[:,1:],torch.zeros_like(g[:,1:])));self.assertLess(float(g[0,0,18]),0.)
 def test_empty_background_and_teacher_masks_finite_zero(self):
  s=torch.randn(1,3,19,requires_grad=True);y=torch.zeros((1,3),dtype=torch.long)
  teacher=(torch.softmax(torch.randn_like(s),-1),torch.zeros_like(y,dtype=torch.bool))
  loss,p=objective(s,y,torch.ones(19),'bg_teacher',teacher);loss.backward()
  self.assertEqual(float(p['background']),0.);self.assertEqual(float(p['consistency']),0.);self.assertTrue(torch.isfinite(s.grad).all())
 def test_teacher_targets_detached_and_correct_only(self):
  s=torch.full((1,2,19),-2.,requires_grad=True);s.data[0,0,1]=5;s.data[0,1,3]=5
  probs,mask=teacher_targets(s,torch.tensor([[1,2]]));self.assertEqual(mask.tolist(),[[True,False]]);self.assertFalse(probs.requires_grad)
 def test_identical_teacher_student_zero_KL(self):
  s=torch.randn(2,8,19,requires_grad=True);y=s.argmax(-1);teacher=teacher_targets(s,y)
  _,p=objective(s,y,torch.ones(19),'bg_teacher',teacher);self.assertAlmostEqual(float(p['consistency']),0.,places=5)
 def test_coefficients_and_KL_direction(self):
  s=torch.randn(1,2,19,requires_grad=True);y=torch.tensor([[18,2]]);q=F.softmax(torch.randn_like(s)/TEMPERATURE,-1);mask=torch.tensor([[True,False]])
  total,p=objective(s,y,torch.ones(19),'bg_teacher',(q,mask));expected=(q*(q.log()-F.log_softmax(s/TEMPERATURE,-1))).sum(-1)[mask].mean()*TEMPERATURE**2
  torch.testing.assert_close(p['consistency'],expected);torch.testing.assert_close(total,p['ce']+BG_WEIGHT*p['background']+KD_WEIGHT*expected)
 def test_point_alignment_all_three_arms(self):
  f=torch.stack([torch.full((3,8),float(i)) for i in range(6)])
  for m in r.METHODS:self.assertEqual(r.inputs(f,m)[:,0,0].tolist(),[4,5,2,3])
 def test_no_qualified_protected_arm_blocks_confirmation(self):
  t=self.table();self.improve(t,'noise_aug');chosen,q,winner=r.select(t);self.assertIsNone(winner)
  with self.assertRaises(ValueError):r.locked_choices(dict(results=t,selected_candidates=chosen,qualified=q,winner=winner,training_record_sha256='a'),'a')
 def test_winner_selection_tie_and_lock_tampering(self):
  t=self.table();self.improve(t,'bg_protect');self.improve(t,'bg_teacher');chosen,q,winner=r.select(t);self.assertEqual(winner,'bg_protect')
  self.improve(t,'bg_teacher',.43);chosen,q,winner=r.select(t);self.assertEqual(winner,'bg_teacher')
  d=dict(results=t,selected_candidates=chosen,qualified=q,winner=winner,training_record_sha256='fixed');self.assertEqual(len(r.locked_choices(d,'fixed')),3)
  d['winner']='bg_protect'
  with self.assertRaises(ValueError):r.locked_choices(d,'fixed')
 def test_any_condition_failure_disqualifies(self):
  for cond,field,value in [('clean','miou_18',.40),('noise_001','background_point_fpr',.31),('noise_002','any_foreground_recall',.87)]:
   t=self.table();self.improve(t,'bg_protect');t[cond][r.key('bg_protect',5,.5)][field]=value;self.assertIsNone(r.select(t)[2])
 def test_confirmation_exports_14_outputs_per_condition(self):
  with tempfile.TemporaryDirectory() as tmp:
   out=Path(tmp);heads={(m,5):[r.ResidualAdapter().eval() for _ in r.SEEDS] for m in r.METHODS}
   f=torch.randn(4,2048,512);text=torch.randn(512,19);labels=np.tile(np.arange(2048)%19,(4,1)).astype(np.uint8)
   row={'shape_id':'fake','partial':{str(v):{'coordinate':np.zeros((2048,3),np.float32)} for v in range(4)}}
   with patch.object(r,'load_new',return_value=heads),patch.object(r,'inherited',side_effect=lambda *a:r.ResidualAdapter()),patch.object(r,'extract_xyz',return_value=f),patch.object(r.ref,'labels',return_value=labels):
    tables,ct,ev=r.evaluate(SimpleNamespace(stage='confirmation'),[row,row],np.zeros((2,18),bool),SimpleNamespace(logit_scale=torch.tensor(1.)),text,lambda x:(x,None,None),'cpu',{}, {m:[(5,.5)] for m in r.METHODS},out)
   for c in r.CONDITIONS:self.assertEqual(len(tables[c]),14);self.assertEqual(ev[c]['predictions_sha256'],r.sha(out/c/'predictions.npz'))
 def test_joint_verdict_rejects_noisy_or_recall_failure(self):
  good=dict(miou_18_difference=[.001,.01],background_point_fpr_difference=[-.02,-.001],foreground_recall_difference=[-.01,0.])
  ci={c:{n:copy.deepcopy(good) for n in ['baseline','e24_fixed','noise_aug']} for c in r.CONDITIONS}
  self.assertTrue(r.verdict(ci)['benefit_vs_noise_only_control']);ci['noise_002']['e24_fixed']['miou_18_difference']=[-.001,.01];self.assertFalse(r.verdict(ci)['joint_noise_improvement_vs_E24'])
 def test_noise_samples_identical_to_E27(self):
  import hashlib
  original=Path(__file__).resolve().parents[1]/'e27_noise/noise.py'
  self.assertEqual(hashlib.sha256(original.read_bytes()).digest(),hashlib.sha256(Path(r.__file__).with_name('noise.py').read_bytes()).digest())
 def run_main_fixture(self,root,stage,tables):
  import json
  ident={'gpu':'Tesla T4'}
  if stage=='development':
   for name in ('smoke','train'):
    folder=root/name;folder.mkdir();(folder/'run.json').write_text(json.dumps(dict(status='complete',stage=name,identity=ident,frozen_encoders_verified=True)))
  counts={c:{n:np.ones((2,19,3),int) for n in t} for c,t in tables.items()}
  args=['run_e28.py','--stage',stage,'--assets',str(root/'assets'),'--repo',str(root/'repo'),'--run',str(root)]
  good=dict(miou_18_difference=[.001,.01],background_point_fpr_difference=[-.02,-.001],foreground_recall_difference=[-.01,0.])
  with patch.object(r.sys,'argv',args),patch.object(r.torch.cuda,'is_available',return_value=True),patch.object(r.torch.cuda,'get_device_name',return_value='Tesla T4'),patch.object(r,'verify',return_value={}),patch.object(r,'identity',return_value=ident),patch.object(r.ref,'setup_model',return_value=(None,None,None,None)),patch.object(r.ref,'load_rows',return_value=([None,None],None)),patch.object(r,'evaluate',return_value=(tables,counts,{})),patch.object(r,'paired',return_value=good):
   r.main()
  return json.loads((root/stage/'run.json').read_text())
 def test_main_negative_development_finishes_without_confirmation_code(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);record=self.run_main_fixture(root,'development',self.table())
   self.assertEqual(record['status'],'complete');self.assertIsNone(record['winner']);self.assertNotIn('paired_95_intervals',record);self.assertFalse((root/'confirmation').exists())
 def test_main_confirmation_branch_still_calculates_intervals(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);t=self.table();self.improve(t,'bg_teacher')
   dev=self.run_main_fixture(root,'development',t);self.assertEqual(dev['winner'],'bg_teacher')
   conf=self.run_main_fixture(root,'confirmation',t);self.assertEqual(conf['status'],'complete');self.assertIn('paired_95_intervals',conf);self.assertIn('teacher_increment_vs_background_only',conf)
if __name__=='__main__':unittest.main()
