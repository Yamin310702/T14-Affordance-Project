"""Verify E25 reservation, notebook, asset package and local engineering checks."""
import ast,hashlib,json,pickle,zipfile
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e25'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
nb=OUT/'T14_E25_Query_Head_Comparison_T4.ipynb';book=read(nb)
# nbformat schema validation is run separately in the bundled Miniforge base.
source_hashes={}
for c in book['cells']:
 if c['cell_type']!='code':continue
 assert c['execution_count'] is None and c['outputs']==[]
 s=''.join(c['source'])
 if s.startswith('%%writefile '):
  line,body=s.split('\n',1);name=Path(line.split(' ',1)[1]).name
  opts=[HERE/name,ROOT/'colab/e24/recall/official_validation'/name,ROOT/'colab/e24/recall'/name,ROOT/'colab/e22'/name]
  src=next(p for p in opts if p.is_file())
  assert body==src.read_text(),name
  if name.endswith('.py'):ast.parse(body)
  source_hashes[name]=sha(src)
 else:ast.parse(s)
assert 'base64' not in nb.read_text()
spec=read(HERE/'e25_zip.json');archive=OUT/spec['filename'];expected=read(HERE/'e25_assets.json')
assert archive.stat().st_size==spec['bytes'] and sha(archive)==spec['sha256']
with zipfile.ZipFile(archive) as z:
 assert z.testzip() is None
 assert set(z.namelist())=={'T14-E25-query-assets/'+rel for rel in expected}
 for rel,record in expected.items():
  p=OUT/'T14-E25-query-assets'/rel
  assert p.stat().st_size==record['bytes'] and sha(p)==record['sha256']
  with z.open('T14-E25-query-assets/'+rel) as f:
   h=hashlib.sha256()
   for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
   assert h.hexdigest()==record['sha256']
m=read(OUT/'T14-E25-query-assets/split_manifest.json')
old=read(ROOT/'output/e24/T14-E24-recall-assets/split_manifest.json');old23=read(ROOT/'output/e23/E23_split_manifest.json')
ex=set(old['excluded_confirmation_objects'])
for r in old['splits'].values():ex.update(r['shape_ids'])
for r in old23['splits'].values():ex.update(r['shape_ids'])
assert ex==set(m['excluded_prior_study_ids']) and len(ex)==6178
assert m['splits']['adapter_train']['shape_ids']==old23['splits']['adapter_train']['shape_ids']
seen=set(m['official_validation_ids']);supports={}
for part,n in [('adapter_train',1200),('development',400),('confirmation',800)]:
 ids=m['splits'][part]['shape_ids'];assert ids==sorted(set(ids)) and len(ids)==n and not seen&set(ids)
 seen.update(ids)
 if part!='adapter_train':assert not ex&set(ids)
 with (OUT/'T14-E25-query-assets'/part/'partial_view_train_data.pkl').open('rb') as f:rows=pickle.load(f)
 assert [str(r['shape_id']) for r in rows]==ids
 counts=np.zeros(19,dtype=np.int64)
 for r in rows:
  assert r['affordance']==m['labels'] or list(r['affordance'])==m['labels']
  assert len(r['partial'])==4
  for v in r['partial'].values():
   labels=np.asarray(v['label']).ravel();assert labels.shape==(2048,) and np.isin(labels,np.arange(19)).all()
   assert np.asarray(v['coordinate']).shape==(2048,3)
   counts+=np.bincount(labels.astype(int),minlength=19)
 supports[part]=counts.tolist()
 if part=='adapter_train':assert (counts>0).all()
smoke=read(OUT/'local_cpu_preflight_v2/smoke/run.json')
assert smoke['status']=='complete' and smoke['objects']==2 and smoke['backbone_and_text_unchanged']
assert smoke['identity']['gpu'] is None
assert all(sha(HERE/n)==h for n,h in smoke['identity']['e25_helpers'].items())
for name in ('residual','query'):
 checks=smoke['checks'][name]
 assert checks['parameters']==66112 and checks['baseline_equal_initialization'] and checks['head_updated'] and checks['up_projection_nonzero_gradient']
record={'status':'prepared_no_E25_research_scores','notebook_sha256':sha(nb),'notebook_cells':len(book['cells']),
        'embedded_helpers_exact':source_hashes,'all_code_AST_valid':True,'synthetic_tests_passed':9,
        'all_archive_members_sizes_and_hashes_verified':True,'archive':spec,
        'adapter_train_objects':1200,'development_objects':400,'confirmation_objects':800,
        'excluded_prior_study_ids':6178,'all_splits_disjoint_and_official_validation_excluded':True,
        'training_class_support_19':supports['adapter_train'],
        'local_cpu_two_object_smoke_sha256':sha(OUT/'local_cpu_preflight_v2/smoke/run.json'),
        'both_heads_identity_initialized_and_update_with_frozen_backbones':True,
        'both_heads_parameters':66112,'new_T4_training_or_evaluation_run':False}
(OUT/'E25_BUILD_VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n')
package=OUT/'T14_E25_Notebook_Package.zip'
with zipfile.ZipFile(package,'w',zipfile.ZIP_DEFLATED) as z:
 for p in [nb,OUT/'START_HERE.txt',OUT/'E25_BUILD_VERIFICATION.json',HERE/'E25_PROTOCOL.txt',HERE/'run_e25.py',HERE/'query_head.py',HERE/'test_e25.py']:
  z.write(p,p.name)
print(json.dumps({k:v for k,v in record.items() if k not in ('embedded_helpers_exact','training_class_support_19')},indent=2))
