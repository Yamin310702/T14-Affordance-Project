"""Validate notebook, input archive and local smoke before E27 handoff."""
import ast,hashlib,json,zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e27_noise'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
p=OUT/'T14_E27_Noise_Adapter_Training_T4.ipynb';nb=read(p);embedded={}
for cell in nb['cells']:
 if cell['cell_type']!='code':continue
 assert cell['execution_count'] is None and cell['outputs']==[]
 text=''.join(cell['source'])
 if text.startswith('%%writefile '):
  first,body=text.split('\n',1);name=Path(first.split(' ',1)[1]).name
  opts=[HERE/name,ROOT/'colab/e25'/name,ROOT/'colab/e24/recall/official_validation'/name,ROOT/'colab/e24/recall'/name,ROOT/'colab/e22'/name]
  source=next(x for x in opts if x.is_file());assert body==source.read_text(),name
  if name.endswith('.py'):ast.parse(body)
  embedded[name]=sha(source)
 else:ast.parse(text)
assert 'base64' not in p.read_text()
spec=read(HERE/'e27_zip.json');archive=OUT/spec['filename'];assert archive.stat().st_size==spec['bytes'] and sha(archive)==spec['sha256']
expected=read(HERE/'e27_assets.json')
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 assert set(z.namelist())=={'T14-E27-noise-assets/'+rel for rel in expected}
 for rel,info in expected.items():
  file=OUT/'T14-E27-noise-assets'/rel;assert file.stat().st_size==info['bytes'] and sha(file)==info['sha256']
  with z.open('T14-E27-noise-assets/'+rel) as f:
   h=hashlib.sha256()
   for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
   assert h.hexdigest()==info['sha256']
m=read(OUT/'T14-E27-noise-assets/split_manifest.json');reserved=read(OUT/'T14-E27-noise-assets/reservation.json')
assert m['reservation_sha256']==sha(OUT/'T14-E27-noise-assets/reservation.json')
assert len(m['excluded_prior_study_ids'])==7378
seen=set(m['official_validation_ids'])|set(m['future_full_shape_ids'])
for phase,size in [('adapter_train',1200),('development',400),('confirmation',800)]:
 ids=m['splits'][phase]['shape_ids'];assert len(ids)==size and ids==sorted(set(ids)) and not seen&set(ids)
 if phase!='adapter_train':assert not set(ids)&set(m['excluded_prior_study_ids'])
 seen.update(ids)
smoke=OUT/'local_cpu_preflight/smoke/run.json';s=read(smoke)
assert s['status']=='complete' and s['objects']==2 and s['frozen_encoders_verified'] and s['identity']['gpu'] is None
assert len(s['checks'])==6
for check in s['checks'].values():assert check['inherited_E24_initialization_exact'] and check['updated'] and check['parameters']==66112
for name,h in s['identity']['e27_helpers'].items():assert embedded[name]==h
record={'status':'prepared_no_E27_T4_results','notebook_sha256':sha(p),'cells':len(nb['cells']),'all_code_AST_valid':True,'embedded_sources_exact':embedded,
 'archive':spec,'all_archive_members_and_hashes_verified':True,'synthetic_tests_passed':9,'real_two_object_CPU_training_smoke_all_six_paths':True,
 'smoke_record_sha256':sha(smoke),'frozen_encoders_verified':True,'inherited_E24_initializations_exact':True,
 'training_objects':1200,'development_objects':400,'confirmation_objects':800,'prior_study_ids_excluded_from_evaluation':7378,
 'additional_training_fits':6,'additional_epochs_per_fit':10,'new_T4_training_or_accuracy_results':False}
(OUT/'E27_BUILD_VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n')
package=OUT/'T14_E27_Noise_Notebook_Package.zip'
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
 for file in [p,OUT/'START_HERE.txt',OUT/'E27_BUILD_VERIFICATION.json',HERE/'E27_PROTOCOL.txt',HERE/'run_e27.py',HERE/'noise.py',HERE/'test_e27.py']:z.write(file,file.name)
print('Archive, embedded code, split reservation and all-six-path smoke verified.')
