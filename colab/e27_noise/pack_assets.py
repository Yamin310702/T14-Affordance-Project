"""Package the pre-reserved E27 data; no score-driven selection."""
from pathlib import Path
import json,pickle,shutil,sys,zipfile
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e27_noise'
sys.path.insert(0,str(ROOT/'colab/e22'))
from metrics import sha,LABELS
reserved=ROOT/'output/followup_studies/Prospective_E27_E28_Subsets.json';r=json.loads(reserved.read_text())
DEST=OUT/'T14-E27-noise-assets';assert not DEST.exists(),'Do not overwrite the input reservation'
prior=ROOT/'output/e25/T14-E25-query-assets'
splits={'adapter_train':r['training_ids'],**r['prospective_noise_study']}
m={'status':'reserved_before_E27_scores','labels':LABELS,'excluded_prior_study_ids':r['excluded_prior_study_ids'],'official_validation_ids':r['official_validation_ids'],
 'future_full_shape_ids':sorted(r['prospective_full_shape_study']['development']+r['prospective_full_shape_study']['confirmation']),
 'scope':r['scope'],'reservation_sha256':sha(reserved),'splits':{k:{'shape_ids':ids,'views':len(ids)*4} for k,ids in splits.items()}}
DEST.mkdir(parents=True);(DEST/'split_manifest.json').write_text(json.dumps(m,indent=2)+'\n')
shutil.copy2(prior/'best_model_openad_pn2_partial.t7',DEST/'best_model_openad_pn2_partial.t7');shutil.copytree(prior/'e24_lock',DEST/'e24_lock')
shutil.copy2(reserved,DEST/'reservation.json')
for name in splits:(DEST/name).mkdir()
shutil.copy2(prior/'adapter_train/partial_view_train_data.pkl',DEST/'adapter_train/partial_view_train_data.pkl')
source=Path('/Users/yaminmyataung/Open-Vocabulary-Affordance-Detection-in-3D-Point-Clouds/data')
expected=json.loads((ROOT/'output/e21/T14-E21-assets/subset_manifest.json').read_text())['source_files']
for filename in ['partial_view_train_data.pkl','full_shape_train_data.pkl']:
 assert sha(source/filename)==expected[filename]
 with (source/filename).open('rb') as f:raw=pickle.load(f)
 byid={str(row['shape_id']):row for row in raw}
 for name in ['development','confirmation']:
  rows=[]
  for sid in splits[name]:
   row=byid[sid];assert list(row['affordance'])==LABELS
   if filename.startswith('full_'):row={**{k:row[k] for k in ['shape_id','semantic class','affordance']},'full_shape':{'label':row['full_shape']['label']}}
   rows.append(row)
  with (DEST/name/filename).open('wb') as f:pickle.dump(rows,f,protocol=4)
 del raw,byid,rows
files=sorted(p for p in DEST.rglob('*') if p.is_file());records={p.relative_to(DEST).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in files}
(HERE/'e27_assets.json').write_text(json.dumps(records,indent=2)+'\n')
archive=DEST.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
 for p in files:z.write(p,DEST.name+'/'+p.relative_to(DEST).as_posix())
identity={'filename':archive.name,'bytes':archive.stat().st_size,'sha256':sha(archive)}
(HERE/'e27_zip.json').write_text(json.dumps(identity,indent=2)+'\n');print(json.dumps(identity,indent=2))
