import ast,json,tempfile,unittest
from pathlib import Path
from prepare import patched,prepare
from launch import compare_run,tasks
from check_assets import verify

class ReplayContracts(unittest.TestCase):
 def test_cuda_device_transform_and_offline_preservation(self):
  s="import torch\nassert torch.backends.mps.is_available()\nx=x.to('mps')\ntorch.mps.synchronize()\nDEVICE='mps' if torch.backends.mps.is_available() else 'cpu'\nHF_HUB_OFFLINE='1'\n"
  out=patched(s,Path('/tmp/OpenAD'));ast.parse(out)
  self.assertNotIn('torch.backends.mps',out);self.assertIn('torch.cuda.is_available()',out)
  self.assertIn("DEVICE = 'cuda'",out);self.assertIn("HF_HUB_OFFLINE = '1'",out)
 def test_cpu_output_conversion_is_not_replaced(self):
  out=patched("y=x.sigmoid().cpu().numpy()\nmodel=load_espresso(w,device='cpu').eval().to('mps')",Path('/tmp/OpenAD'))
  self.assertIn('.cpu().numpy()',out);self.assertIn("device='cpu'",out);self.assertIn(".to('cuda')",out)
  meta=patched('meta.update(mps_current_allocated_bytes=torch.mps.current_allocated_memory())',Path('/tmp/OpenAD'))
  self.assertIn('cuda_allocated_after_bytes=torch.cuda.memory_allocated()',meta)
 def test_manifest_mismatch_is_visible(self):
  a={'objects':[{'shape_id':'a'}],'queries':['fixed']};b={'objects':[{'shape_id':'b'}],'queries':['fixed']}
  result=compare_run(a,b);self.assertFalse(result['same_object_manifest']);self.assertTrue(result['same_queries'])
 def test_metric_delta(self):
  a={'mean_metrics':[{'condition':'original','aiou':.2}]};b={'mean_metrics':[{'condition':'original','aiou':.23}]}
  self.assertAlmostEqual(compare_run(a,b)['metric_differences'][0]['cuda_minus_mac'],.03)
 def test_missing_asset_blocks(self):
  with tempfile.TemporaryDirectory() as d:
   self.assertEqual(verify(d,{'data/x':{'bytes':1,'sha256':'unused'}})[0]['status'],'missing')
 def test_e04_is_explicit_analogue_and_cpu_check_stays_cpu(self):
  with tempfile.TemporaryDirectory() as d:
   paths={'workspace':d,'pilot':d+'/pilot','replay':d+'/replay','openad':d+'/OpenAD'}
   p={x['key']:x for x in tasks(paths,Path(d))}
   self.assertIn('E04_cuda_analogue',p)
   self.assertEqual(p['E03_cpu_sample452']['command'][-1],'cpu')
   self.assertIn('E15',p['E16']['depends'])

if __name__=='__main__':unittest.main()
