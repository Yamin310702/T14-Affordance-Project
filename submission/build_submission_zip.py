"""Package committed source/configuration/results, excluding data and weights."""
from pathlib import Path
import subprocess,tarfile,zipfile,hashlib,json
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'output/submission';OUT.mkdir(parents=True,exist_ok=True)
commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=ROOT,text=True).strip();target=OUT/'team07_T14_final_code.zip';manifest={};prefix='team07_T14_final_code/'
def include(name):
 p=Path(name)
 if p.suffix.lower() in {'.pkl','.t7','.pt','.pth','.ckpt','.safetensors','.bin','.zip','.pptx','.mp4'}:return False
 if p.suffix=='.npz' and p.name not in {'paired_counts.npz','object_counts.npz','aggregates.npz'}:return False
 if p.suffix=='.pdf' and not name.startswith('final_report/'):return False
 if any(x.startswith('.') or x in {'__pycache__','source_zips','venv'} for x in p.parts):return False
 return True
proc=subprocess.Popen(['git','archive','--format=tar',commit],cwd=ROOT,stdout=subprocess.PIPE)
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,compresslevel=6) as z:
 with tarfile.open(fileobj=proc.stdout,mode='r|') as tar:
  for item in tar:
   if not item.isfile() or not include(item.name):continue
   data=tar.extractfile(item).read();z.writestr(prefix+item.name,data);manifest[item.name]={'bytes':len(data),'sha256':hashlib.sha256(data).hexdigest()}
 text=(commit+'\nRepository: https://github.com/Yamin310702/T14-Affordance-Project\nEvidence release: cse-project-final-2026-12-09\n').encode();z.writestr(prefix+'GIT_COMMIT.txt',text);manifest['GIT_COMMIT.txt']={'bytes':len(text),'sha256':hashlib.sha256(text).hexdigest()};z.writestr(prefix+'PACKAGE_FILES_SHA256.json',json.dumps(manifest,indent=2)+'\n')
assert proc.wait()==0
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None
 for name,spec in manifest.items():assert hashlib.sha256(z.read(prefix+name)).hexdigest()==spec['sha256']
 assert prefix+'submission/README.md' in z.namelist() and prefix+'colab/e28_background/run_e28.py' in z.namelist()
report={'commit':commit,'file_count':len(manifest)+1,'bytes':target.stat().st_size,'sha256':hashlib.sha256(target.read_bytes()).hexdigest(),'zip_crc':'passed','dataset_checkpoint_environment_exclusion':'passed','source':'git archive of exact committed snapshot'}
(OUT/'code_zip_verification.json').write_text(json.dumps(report,indent=2)+'\n');print(json.dumps(report,indent=2))
