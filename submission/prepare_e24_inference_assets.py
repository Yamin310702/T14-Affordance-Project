"""Reassemble exact E24 inference inputs from upstream files and our head release.
No data/model files are included in the code ZIP. This copies and verifies files;
it never loads pickle or executes a model. Original identity checks stay intact.
"""
from pathlib import Path
import argparse,hashlib,json,shutil,zipfile
ROOT=Path(__file__).resolve().parents[1]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()
def main():
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--upstream-root',type=Path,required=True);p.add_argument('--head-lock-zip',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--check-only',action='store_true');p.add_argument('--model-output',type=Path);a=p.parse_args()
 expected=json.loads((ROOT/'colab/e24/recall/official_validation/official_assets.json').read_text());prepared={}
 with zipfile.ZipFile(a.head_lock_zip) as z:
  for rel,spec in expected.items():
   if rel.startswith('e24_lock/'):
    data=z.read(rel)
    if len(data)!=spec['bytes'] or hashlib.sha256(data).hexdigest()!=spec['sha256']:raise ValueError('Head/lock mismatch: '+rel)
    prepared[rel]=data
   else:
    source=a.upstream_root/rel
    if source.stat().st_size!=spec['bytes'] or sha(source)!=spec['sha256']:raise ValueError('Upstream input mismatch: '+rel)
 staged={}
 if a.model_output:
  lock=json.loads(prepared['e24_lock/confirmation/run.json']);wanted=lock['identity']['model_python_files'];archive=ROOT/'research_archive/2026-10-05/code/openad'
  for rel,h in wanted.items():
   data=(archive/rel).read_bytes()
   if rel in ('models/openad_pn2.py','models/openad_dgcnn.py'):
    marker=b'self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
    if data.count(marker)!=1:raise ValueError('Unexpected source patch site')
    data=data.replace(marker,marker+b'\n        self.clip_model.float()  # Explicit float32 policy for E22 CUDA')
   if hashlib.sha256(data).hexdigest()!=h:raise ValueError('Staged model-source mismatch: '+rel)
   staged[rel]=data
 if a.check_only:print('All E24 upstream, head/lock and requested model-source identities verified; no copies written.');return
 if a.model_output:
  a.model_output.mkdir(parents=True,exist_ok=False)
  for rel,data in staged.items():
   target=a.model_output/rel;target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(data)
 a.output.mkdir(parents=True,exist_ok=False)
 for rel in expected:
  dest=a.output/rel;dest.parent.mkdir(parents=True,exist_ok=True)
  if rel in prepared:dest.write_bytes(prepared[rel])
  else:shutil.copy2(a.upstream_root/rel,dest)
 print('Exact E24 input folder:',a.output)
if __name__=='__main__':main()
