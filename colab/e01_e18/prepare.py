"""Stage auditable CUDA copies; never modify the Mac archive or old results."""
from __future__ import annotations
import argparse, ast, difflib, hashlib, json, shutil
from pathlib import Path

SCRIPTS = {
 'E07':'run_espresso_real.py', 'E08':'run_query_sensitivity.py',
 'E09':'run_multobject_query_sensitivity.py','E10':'run_heldout_query_sensitivity.py',
 'E11':'run_grab_query_sensitivity.py','E12':'run_multiaffordance_prompt_study.py',
 'E13':'run_e13_confirmation.py','E14':'run_e14_mixed_presence.py',
 'E15':'run_e15_threshold_calibration.py','E16':'run_e16_operating_point.py',
 'E17':'run_seen_query_comparison.py','E18':'run_e18_openad_prompt_transfer.py',
 'E06':'test_espresso_device.py'}
OLD_REPO='/Users/yaminmyataung/Open-Vocabulary-Affordance-Detection-in-3D-Point-Clouds'

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

class CudaCopy(ast.NodeTransformer):
 def __init__(self, repo):self.repo=str(repo)
 def visit_Constant(self,n):
  if isinstance(n.value,str):
   v=n.value.replace(OLD_REPO,self.repo)
   if v=='mps':v='cuda'
   elif v=='--require-mps':v='--require-cuda'
   elif v=='mps_available':v='cuda_available'
   elif v=='mps_current_allocated_bytes':v='cuda_allocated_after_bytes'
   # Explanatory strings in the new copy only. Diff is retained for inspection.
   else:v=v.replace('MPS','CUDA').replace('torch.backends.mps.is_available()', 'torch.cuda.is_available()')
   n.value=v
  return n
 def visit_Dict(self,n):
  n=self.generic_visit(n)
  for i,k in enumerate(n.keys):
   if isinstance(k,ast.Constant) and k.value in ('sample_note','calibration_device_note'):
    n.values[i]=ast.Constant('CUDA adaptation in a separate workspace. Calibration and validation outputs are regenerated here; no Mac predictions are reused. Exploratory cross-dataset study, not an official benchmark.')
  return n
 def visit_keyword(self,n):
  n=self.generic_visit(n)
  if n.arg=='mps_available':n.arg='cuda_available'
  if n.arg=='mps_current_allocated_bytes':n.arg='cuda_allocated_after_bytes'
  return n
 def visit_Attribute(self,n):
  n=self.generic_visit(n)
  value=ast.unparse(n)
  replacements={'torch.backends.mps.is_available':'torch.cuda.is_available',
                'torch.mps.synchronize':'torch.cuda.synchronize',
                'torch.mps.current_allocated_memory':'torch.cuda.memory_allocated'}
  if value in replacements:return ast.copy_location(ast.parse(replacements[value],mode='eval').body,n)
  return n

def patched(source, repo):
 tree=CudaCopy(repo).visit(ast.parse(source));ast.fix_missing_locations(tree)
 result=ast.unparse(tree)+'\n'
 # These scripts are CUDA reruns; do not preserve CPU fallback expressions.
 result=result.replace("DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'", "DEVICE = 'cuda'")
 return result

def prepare(project, workspace):
 project=Path(project).resolve();workspace=Path(workspace).resolve()
 if project==workspace or project in workspace.parents:
  raise ValueError('Use a separate workspace outside the source checkout.')
 workspace.mkdir(parents=True,exist_ok=False)
 replay=workspace/'replay';pilot=replay/'pilot';pilot.mkdir(parents=True)
 openad=workspace/'OpenAD';espresso=pilot/'espresso-3d-reimplementation'
 archive=project/'research_archive/2026-10-05/code'
 shutil.copytree(archive/'openad',openad)
 shutil.copytree(archive/'espresso_unofficial',espresso)
 diffs=[];manifest=[]
 def save_copy(src,dst,transform):
  before=src.read_text();after=transform(before)
  ast.parse(after);dst.write_text(after)
  manifest.append({'source':str(src.relative_to(project)),'source_sha256':sha(src),
                   'staged':str(dst.relative_to(workspace)),'staged_sha256':sha(dst)})
  if before!=after:diffs.extend(difflib.unified_diff(before.splitlines(True),after.splitlines(True),fromfile=str(src.relative_to(project)),tofile=str(dst.relative_to(workspace))))
 for name in SCRIPTS.values():save_copy(project/'pilot'/name,pilot/name,lambda s:patched(s,openad))
 # Preserve the exact archived dataset loader and point geometry implementation.
 # OpenAD CLIP normally selects half precision on CUDA. Match the float32 Mac policy explicitly.
 for name in ['openad_pn2.py','openad_dgcnn.py']:
  src=archive/'openad/models'/name;dst=openad/'models'/name
  def fp32(s):
   target='self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
   if s.count(target)!=1:raise ValueError('Unexpected CLIP construction; inspect source rather than silently patching.')
   return s.replace(target,target+'\n        self.clip_model.float()  # Explicit float32 cross-device rerun policy')
  save_copy(src,dst,fp32)
 src=archive/'espresso_unofficial/espresso/model.py';dst=espresso/'espresso/model.py'
 def no_amp(s):
  target='(torch.autocast("cuda", dtype=torch.bfloat16) if xyz.device.type == "cuda" else nullcontext())'
  if s.count(target)!=2:raise ValueError('Expected exactly two archived BF16 contexts.')
  return s.replace(target,'nullcontext()')
 save_copy(src,dst,no_amp)
 # E18 reads the original fixed exclusion manifests, not Mac predictions.
 for rel in ['2026-10-08/E09_multobject_query_sensitivity','2026-10-08/E10_heldout_query_sensitivity',
             '2026-10-11/E11_grab_query_sensitivity','2026-10-11/E12_multiaffordance_prompt_study','2026-10-11/E13_heldout_prompt_confirmation']:
  dest=replay/'research_archive'/rel;dest.mkdir(parents=True)
  shutil.copy(project/'research_archive'/rel/'run.json',dest/'run.json')
 (workspace/'adaptations.patch').write_text(''.join(diffs))
 (workspace/'staging_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 # Archives include no complete upstream checkout or data. Scripts here do not call git in OpenAD.
 conf={'project':str(project),'workspace':str(workspace),'replay':str(replay),'openad':str(openad),'pilot':str(pilot),
       'espresso':str(espresso),'precision':'float32; no BF16, no TF32',
       'claims':'CUDA adaptation; historical E04 MPS cannot literally be reproduced on T4. E01 exact source provenance incomplete.'}
 (workspace/'paths.json').write_text(json.dumps(conf,indent=2)+'\n')
 return conf

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--project',type=Path,required=True);p.add_argument('--workspace',type=Path,required=True)
 a=p.parse_args();print(json.dumps(prepare(a.project,a.workspace),indent=2))
