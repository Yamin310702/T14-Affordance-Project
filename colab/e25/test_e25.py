"""Architecture, metric and selection safeguards; no CUDA required."""
import copy,sys,unittest,tempfile
from types import SimpleNamespace
from unittest.mock import patch
from pathlib import Path
import numpy as np
import torch
import run_e25 as run
from query_head import SmallHead

class E25Tests(unittest.TestCase):
 def setUp(self):
  torch.set_num_threads(2);torch.manual_seed(25)
  self.f=torch.randn(2,32,512);self.text=torch.randn(512,19)
 def test_parameter_count_and_identity_match(self):
  a=run.fresh('residual','cpu',25);b=run.fresh('query','cpu',25)
  self.assertEqual(sum(p.numel() for p in a.parameters()),66112)
  self.assertEqual(run.ref.state_digest(a),run.ref.state_digest(b))
  self.assertTrue(torch.equal(a(self.f,self.text),self.f))
  self.assertTrue(torch.equal(b(self.f,self.text),self.f))
 def test_query_context_responds_to_text_and_is_point_permutation_equivariant(self):
  h=SmallHead('query');torch.nn.init.normal_(h.down.weight,std=.05)
  a=h(self.f,self.text);b=h(self.f,torch.randn_like(self.text))
  self.assertGreater(float((a-b).abs().max().detach()),1e-5)
  perm=torch.randperm(32)
  torch.testing.assert_close(h(self.f[:,perm],self.text),a[:,perm],atol=1e-5,rtol=1e-5)
  # View independence: processing together equals separately.
  torch.testing.assert_close(a,torch.cat([h(view[None],self.text) for view in self.f]),atol=1e-5,rtol=1e-5)
 def test_two_updates_send_gradient_into_query_projection(self):
  h=SmallHead('query');opt=run.ref.optimizer(h);y=torch.randint(0,19,(2,32))
  for _ in range(2):run.step(h,opt,self.f,y,self.text,torch.tensor(1.),torch.ones(19))
  self.assertTrue(torch.count_nonzero(h.up.weight.grad)>0)
 def table(self):
  row={'miou_18':.4,'background_point_fpr':.3,'any_foreground_recall':.9}
  t={'baseline':row.copy()}
  for m in run.METHODS:
   for e in run.EPOCHS:
    for b in run.OFFSETS:t[run.key(m,e,b)]=row.copy()
  return t
 def test_selection_refuses_recall_tradeoff_and_locks_offsets(self):
  t=self.table();t[run.key('query',10,.5)]={'miou_18':.45,'background_point_fpr':.2,'any_foreground_recall':.85}
  self.assertIsNone(run.select(t)[0]['query'])
  t[run.key('query',5,.25)]={'miou_18':.42,'background_point_fpr':.29,'any_foreground_recall':.89}
  choice,qualified=run.select(t)
  self.assertEqual(choice['query'],[5,.25]);self.assertFalse(qualified['residual'])
  dev={'results':t,'selected_candidates':choice,'qualified':qualified,'training_record_sha256':'fixed'}
  self.assertEqual(run.confirmation_lock(dev,'fixed')['query'],[(5,.25)])
  for change in [{'training_record_sha256':'changed'},{'selected_candidates':{'query':[10,.5],'residual':choice['residual']}}]:
   altered=copy.deepcopy(dev);altered.update(change)
   with self.assertRaises(ValueError):run.confirmation_lock(altered,'fixed')
 def test_no_qualifying_query_blocks_confirmation(self):
  t=self.table();choice,q=run.select(t)
  with self.assertRaises(ValueError):run.confirmation_lock({'results':t,'selected_candidates':choice,'qualified':q,'training_record_sha256':'x'},'x')
 def test_fixed_18_class_denominator(self):
  ct=np.zeros((19,3),dtype=int);ct[0,0]=100;ct[18,0]=100
  scores=run.fixed_score(ct)
  self.assertAlmostEqual(scores[0],1/18);self.assertEqual(scores[1],0);self.assertEqual(scores[2],1)
 def test_offset_zero_matches_argmax_and_does_not_relabel_existing_actions(self):
  s=torch.randn(2,32,19)
  self.assertTrue(torch.equal(run.shifted(s,0),s.argmax(-1)))
  before=run.shifted(s,0);after=run.shifted(s,.5)
  self.assertTrue(torch.equal(before[before<18],after[before<18]))
 def test_confirmation_export_contains_paired_and_seed_predictions(self):
  with tempfile.TemporaryDirectory() as tmp:
   root=Path(tmp);weights=root/'e24_lock/lock/train';weights.mkdir(parents=True)
   for seed in (20261115,20261116,20261117):
    torch.save(run.ResidualAdapter().state_dict(),weights/f'e22_style_{seed}_10.pt')
   features=torch.randn(4,32,512);labels=np.tile(np.arange(32)%19,(4,1)).astype(np.uint8)
   rows=[{'shape_id':'a'},{'shape_id':'b'}];out=root/'out';out.mkdir()
   heads={(method,5):[run.fresh(method,'cpu',s) for s in run.SEEDS] for method in run.METHODS}
   choices={m:[(5,.5)] for m in run.METHODS}
   a=SimpleNamespace(assets=root,stage='confirmation')
   with patch.object(run,'load_heads',return_value=heads),patch.object(run.ref,'extract',return_value=features),patch.object(run.ref,'labels',return_value=labels):
    table,counts=run.evaluate(a,rows,np.zeros((2,18),dtype=bool),SimpleNamespace(logit_scale=torch.tensor(1.)),self.text,None,'cpu',{},choices,out)
   self.assertEqual(len(table),10)
   with np.load(out/'predictions.npz',allow_pickle=False) as z:
    self.assertEqual(z['gt'].shape,(2,128));self.assertEqual(z['query_e5_b0.5'].shape,(2,128))
   self.assertEqual(counts['baseline'].shape,(2,19,3))
 def test_identical_predictions_have_zero_paired_intervals(self):
  ct=np.zeros((2,19,3),dtype=int);ct[:,0,0]=100;ct[:,18,0]=100
  ci=run.pair_intervals(ct,ct)
  self.assertTrue(all(v==[0.,0.] for v in ci.values()))

if __name__=='__main__':unittest.main()
