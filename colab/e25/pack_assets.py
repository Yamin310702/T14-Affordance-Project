"""Reserve fresh E25 subsets by IDs only, and package trusted input assets."""
from pathlib import Path
import hashlib,json,pickle,shutil,sys,zipfile
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e25'
sys.path.insert(0,str(ROOT/'colab/e22'))
from metrics import LABELS,CHECKPOINT_SHA,sha
SOURCE=Path('/Users/yaminmyataung/Open-Vocabulary-Affordance-Detection-in-3D-Point-Clouds')
DEST=OUT/'T14-E25-query-assets'
assert not DEST.exists(),'Preserve existing reservation; do not silently regenerate.'
old=json.loads((ROOT/'output/e24/T14-E24-recall-assets/split_manifest.json').read_text())
e23=json.loads((ROOT/'output/e23/E23_split_manifest.json').read_text())
ref=json.loads((ROOT/'output/e21/T14-E21-assets/subset_manifest.json').read_text())
excluded=set(old['excluded_confirmation_objects'])
for v in old['splits'].values():excluded.update(v['shape_ids'])
for v in e23['splits'].values():excluded.update(v['shape_ids'])
for filename in ('partial_view_train_data.pkl','full_shape_train_data.pkl'):
 assert sha(SOURCE/'data'/filename)==ref['source_files'][filename]
with (SOURCE/'data/partial_view_train_data.pkl').open('rb') as f:partial=pickle.load(f)
byid={str(r['shape_id']):r for r in partial};assert len(byid)==16082
with (SOURCE/'data/full_shape_val_data.pkl').open('rb') as f:val=pickle.load(f)
val_ids={str(r['shape_id']) for r in val};assert len(val_ids)==2285
assert not set(byid)&val_ids
order=sorted(set(byid)-excluded-val_ids,key=lambda s:(hashlib.sha256(('E25-20261203|'+s).encode()).hexdigest(),s))
assert len(order)>=1200
splits={'adapter_train':e23['splits']['adapter_train']['shape_ids'],'development':sorted(order[:400]),'confirmation':sorted(order[400:1200])}
assert not set(splits['adapter_train'])&set(order[:1200])
manifest={'status':'reserved_before_E25_model_scores','labels':LABELS,'scope':'official training; fresh to adapter-study evaluation, backbone may have seen these objects',
 'excluded_prior_study_ids':sorted(excluded),'official_validation_ids':sorted(val_ids),'source_sha256':{n:ref['source_files'][n] for n in ('partial_view_train_data.pkl','full_shape_train_data.pkl')},
 'reservation_order':'SHA256(E25-20261203|shape_id), first 400 development, next 800 confirmation',
 'splits':{k:{'shape_ids':ids,'views':len(ids)*4} for k,ids in splits.items()},
 'prior_manifest_sha256':{'e23':sha(ROOT/'output/e23/E23_split_manifest.json'),'e24':sha(ROOT/'output/e24/T14-E24-recall-assets/split_manifest.json')}}
DEST.mkdir(parents=True)
(DEST/'split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
checkpoint=ROOT/'output/e24/T14-E24-official-validation-assets/checkpoints/best_model_openad_pn2_partial.t7'
assert sha(checkpoint)==CHECKPOINT_SHA;shutil.copy2(checkpoint,DEST/checkpoint.name)
old_assets=ROOT/'output/e24/T14-E24-official-validation-assets/e24_lock'
for rel in ['development/run.json','confirmation/run.json','lock/train/run.json','pip-freeze.txt']+[f'lock/train/e22_style_{s}_10.pt' for s in (20261115,20261116,20261117)]:
 target=DEST/'e24_lock'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(old_assets/rel,target)
for name,ids in splits.items():
 folder=DEST/name;folder.mkdir()
 with (folder/'partial_view_train_data.pkl').open('wb') as f:pickle.dump([byid[s] for s in ids],f,protocol=4)
del partial,byid,val
with (SOURCE/'data/full_shape_train_data.pkl').open('rb') as f:full=pickle.load(f)
byid={str(r['shape_id']):r for r in full}
for name in ('development','confirmation'):
 rows=[]
 for sid in splits[name]:
  r=byid[sid]
  rows.append({**{k:r[k] for k in ('shape_id','semantic class','affordance')},'full_shape':{'label':r['full_shape']['label']}})
 with (DEST/name/'full_shape_train_data.pkl').open('wb') as f:pickle.dump(rows,f,protocol=4)
files=sorted(p for p in DEST.rglob('*') if p.is_file())
expected={p.relative_to(DEST).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files}
(HERE/'e25_assets.json').write_text(json.dumps(expected,indent=2)+'\n')
archive=DEST.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in files:z.write(p,DEST.name+'/'+p.relative_to(DEST).as_posix())
identity={'filename':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive)}
(HERE/'e25_zip.json').write_text(json.dumps(identity,indent=2)+'\n')
(OUT/'E25_split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
print(json.dumps({'archive':str(archive),**identity,'excluded_prior_ids':len(excluded),'eligible_new_ids':len(order)},indent=2))
