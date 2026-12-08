"""Verify user-supplied E21 evidence using reviewed local code and input identities."""
from pathlib import Path
import csv, hashlib, json, pickle, shutil, sys, zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2]
HERE=ROOT/'colab/e21'
sys.path.insert(0,str(HERE))
from metrics import sha, intervals, LABELS
from decision import fit_candidates,evaluate,choose_candidate
from audit_labels import audit_annotations,is_negative
OUT=ROOT/'output/e21'
ARCH=ROOT/'research_archive/2026-11-15/E21_colab_T4_development'
DOWNLOADS=Path('/Users/yaminmyataung/Downloads')
NAMES=[f'T14-E21-20261114-211300-evidence-{s}.zip' for s in ['212048','212207','212342','212356']]

def equal(a,b,path='root'):
 if isinstance(a,dict):
  assert set(a)==set(b),(path,'keys')
  for k in a:equal(a[k],b[k],path+'.'+k)
 elif isinstance(a,list):
  assert len(a)==len(b),(path,'length')
  for i,(x,y) in enumerate(zip(a,b)):equal(x,y,path+f'[{i}]')
 elif isinstance(a,(float,np.floating)):
  assert np.isclose(a,b,rtol=0,atol=1e-12,equal_nan=True),(path,a,b)
 else:assert a==b,(path,a,b)

def dump(p,r):p.write_text(json.dumps(r,indent=2)+'\n')
def main():
 ARCH.mkdir(parents=True,exist_ok=True)
 (ARCH/'source_zips').mkdir(exist_ok=True)
 inventory=[]; maps=[]
 for name in NAMES:
  source=DOWNLOADS/name
  target=ARCH/'source_zips'/name
  if not target.exists():shutil.copy2(source,target)
  assert sha(source)==sha(target)
  with zipfile.ZipFile(target) as z:
   assert z.testzip() is None
   content={n:hashlib.sha256(z.read(n)).hexdigest() for n in z.namelist() if not n.endswith('/')}
   maps.append(content)
   phases={}
   for phase in ['fit','selection','confirmation']:
    member=f'results/{phase}/run.json'
    if member in content:phases[phase]=json.loads(z.read(member))['status']
  inventory.append({'file':name,'sha256':sha(target),'bytes':target.stat().st_size,'files':len(content),'phases':phases})
 assert maps[-1]==maps[-2],'Latest snapshots differ.'
 for old in maps[:-1]:
  assert all(maps[-1].get(k)==v for k,v in old.items()),'Earlier snapshot differs from latest.'
 evidence=ARCH/'evidence';evidence.mkdir(exist_ok=True)
 with zipfile.ZipFile(ARCH/'source_zips'/NAMES[-1]) as z:
  for n in z.namelist():
   p=Path(n)
   assert not p.is_absolute() and '..' not in p.parts
   if not n.endswith('/'):z.extract(n,evidence)
 records={p:json.loads((evidence/f'results/{p}/run.json').read_text()) for p in ['fit','selection','confirmation']}
 identity=records['fit']['identity']
 for name,digest in identity['helpers'].items():
  assert sha(evidence/'code'/name)==digest
  assert sha(HERE/name)==digest,('Changed local helper',name)
 for r in records.values():
  assert r['status']=='complete' and r['identity']==identity
 assert identity['gpu']=='Tesla T4' and identity['torch']=='2.5.1+cu121'
 assert identity['checkpoint']=='cbcfe9ff70448d97a7047f1ade817645a9be29dd2782fba57776792a8210f2ae'
 assert 'numpy==1.26.4' in identity['pip_freeze'] and 'd05afc436d78f1c48dc0dbf8e5980a9d471f35f6' in identity['pip_freeze']
 assert (evidence/'pip-freeze.txt').read_text()==identity['pip_freeze']
 staging=json.loads((evidence/'staging_manifest.json').read_text())
 assert staging['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
 archive=ROOT/'research_archive/2026-10-05/code/openad'
 for rel,digest in staging['archived_files'].items():assert sha(archive/rel)==digest,rel
 for rel,digest in identity['model_python_files'].items():
  source=(archive/rel).read_text()
  if rel in ['models/openad_pn2.py','models/openad_dgcnn.py']:
   marker='self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
   assert source.count(marker)==1
   source=source.replace(marker,marker+'\n        self.clip_model.float()  # Explicit float32 policy for E21 CUDA')
  assert hashlib.sha256(source.encode()).hexdigest()==digest,rel
  assert staging['staged_files'][rel]==digest
 assert staging['helper_files']==identity['helpers']
 assets=OUT/'T14-E21-assets'
 manifest=json.loads((assets/'subset_manifest.json').read_text())
 assert sha(assets/'subset_manifest.json')==identity['manifest']
 expected=json.loads((HERE/'assets_expected.json').read_text())
 asset_record=json.loads((evidence/'asset_verification.json').read_text())
 assert set(asset_record)==set(expected)
 for rel,info in expected.items():
  assert asset_record[rel]['bytes']==info['bytes'] and asset_record[rel]['sha256']==info['sha256']
  assert (assets/rel).stat().st_size==info['bytes'] and sha(assets/rel)==info['sha256']
 assert records['selection']['fit_record_sha256']==sha(evidence/'results/fit/run.json')
 assert records['confirmation']['fit_record_sha256']==sha(evidence/'results/fit/run.json')
 assert records['confirmation']['selection_record_sha256']==sha(evidence/'results/selection/run.json')
 old_manifest=ROOT/'output/e20/T14-E20-training-data/subset_manifest.json'
 assert manifest['e20_manifest_sha256']==sha(old_manifest)
 old=json.loads(old_manifest.read_text())
 excluded={s for r in old['splits'].values() for s in r['shape_ids']}
 assert excluded==set(manifest['excluded_e20_ids']) and len(excluded)==400
 seen=set(excluded); caches={}; audits={}; summaries={}; action_rows=[]; allcounts={}
 for phase,n in [('fit',600),('selection',200),('confirmation',300)]:
  folder=evidence/f'results/{phase}/cache'
  cr=json.loads((folder/'run.json').read_text())
  assert cr['status']=='complete' and not cr['smoke_only'] and cr['device']=='cuda' and cr['gpu_name']=='Tesla T4' and cr['max_objects']==0
  for key,name in [('protocol_sha256','PROTOCOL.md'),('runner_sha256','cache.py'),('geometry_sha256','e19_geometry.py'),('audit_sha256','audit_labels.py')]:assert cr[key]==identity['helpers'][name]
  assert cr['subset_manifest_sha256']==identity['manifest'] and cr['checkpoint_sha256']==identity['checkpoint']
  assert sha(folder/'cached_margins.npz')==cr['cache_sha256']
  assert records[phase]['cache_record_sha256']==sha(folder/'run.json')
  with np.load(folder/'cached_margins.npz',allow_pickle=False) as z:cache={k:z[k] for k in z.files}
  caches[phase]=cache
  ids=cache['shape_ids'].tolist()
  assert ids==manifest['splits'][phase]['shape_ids'] and len(ids)==n
  assert not set(ids)&seen
  seen.update(ids)
  assert len(cache['gt'])==n*8192 and np.isfinite(cache['margin']).all()
  np.testing.assert_array_equal(cache['offsets'],np.arange(n+1)*8192)
  assert cr['objects']==records[phase]['objects']==n and cr['views']==records[phase]['views']==n*4
  # Only trusted, locally generated, identity-verified PKLs are loaded.
  with (assets/phase/'data/partial_view_train_data.pkl').open('rb') as f:partial=pickle.load(f)
  with (assets/phase/'data/full_shape_train_data.pkl').open('rb') as f:full=pickle.load(f)
  byid={str(r['shape_id']):r for r in partial}
  for oi,sid in enumerate(ids):
   gt=np.concatenate([np.asarray(v['label']).ravel() for v in byid[sid]['partial'].values()]).astype(np.uint8)
   np.testing.assert_array_equal(cache['gt'][cache['offsets'][oi]:cache['offsets'][oi+1]],gt)
  fullrows=[dict(shape_id=r['shape_id'],affordance=r['affordance'],**{'semantic class':r['semantic class']},data_info=r['full_shape']) for r in full]
  partialrows=[dict(shape_id=r['shape_id'],affordance=r['affordance'],**{'semantic class':r['semantic class']},data_info=v) for r in partial for v in r['partial'].values()]
  presence,conflicts,details,audit=audit_annotations(fullrows,partialrows,LABELS)
  equal(audit,json.loads((folder/'label_audit.json').read_text()))
  np.testing.assert_array_equal(cache['negative'],np.array([[is_negative(presence,conflicts,sid,ci) for ci in range(18)] for sid in ids]))
  audits[phase]=audit
 print('Hashes, locks, partitions, cached labels and annotation audits verified.',flush=True)
 candidates,fitinfo=fit_candidates(caches['fit'])
 equal(candidates,records['fit']['candidates'])
 equal(fitinfo,records['fit']['fitting'])
 for phase in ['selection','confirmation']:
  record=records[phase]; results=[]; countlist=[]
  expected_candidates=candidates if phase=='selection' else [candidates[0],records['selection']['winner'],candidates[1]]
  assert len(record['results'])==len(expected_candidates)
  basealarm=basefractions=None
  for candidate,saved in zip(expected_candidates,record['results']):
   ct,result,alarms,fractions,_=evaluate(caches[phase],candidate['thresholds'])
   result=dict(candidate,**result)
   equal(result,saved)
   if basealarm is None:basealarm,basefractions=alarms,fractions
   assert not np.any(alarms>basealarm) and not np.any(fractions>basefractions+1e-15)
   results.append(result);countlist.append(ct)
   for row in result['per_action']:action_rows.append(dict(phase=phase,candidate=candidate['name'],**row))
  if phase=='selection':
   best=choose_candidate(results)
   winner=next(c for c in candidates if c['name']==best['name'])
   equal(winner,record['winner'])
  else:
   equal(record['winner'],records['selection']['winner'])
   ci=intervals(countlist[0],countlist[1]);equal(ci,record['paired_95_intervals'])
   assert record['joint_interval_criterion_met']==bool(ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
   paired=np.load(evidence/'results/confirmation/paired_counts.npz',allow_pickle=False)
   for key,array in [('baseline',countlist[0]),('adjusted',countlist[1]),('fit_global',countlist[2])]:np.testing.assert_array_equal(paired[key],array)
  summaries[phase]=results;allcounts[phase]=countlist
  print(phase,'all candidate metrics and counts recomputed.',flush=True)
 base,adjusted=summaries['confirmation'][:2]
 delta={k:adjusted[k]-base[k] for k in ['miou_18','miou_19','background_point_fpr','any_foreground_recall','macro_negative_object_any_alarm','macro_negative_object_fp_fraction']}
 analysis={'experiment':'E21','scope':'official-training development; checkpoint may have trained on these objects; no full validation performed',
  'winner':records['selection']['winner'],'selection':summaries['selection'],'confirmation':summaries['confirmation'],
  'confirmation_differences':delta,'paired_95_intervals':records['confirmation']['paired_95_intervals'],
  'joint_interval_criterion_met':records['confirmation']['joint_interval_criterion_met'],
  'fitting_support':fitinfo,'annotation_audits':audits,
  'conclusion':'Global b=0.5 won selection; action-specific candidates did not improve selection mIoU. Confirmation reduces alarms but mIoU improvement is uncertain. Joint interval criterion not met.'}
 verification={'status':'verified','source_archives':inventory,'latest_two_identical_content':True,'earlier_snapshots_are_identical_subsets':True,
  'helper_hashes_match_prepared_local_source':True,'model_source_and_float32_patch_verified':True,
  'input_and_checkpoint_identity_verified':True,'all_phase_locks_verified':True,'T4_and_pinned_stack_recorded':True,
  'phase_object_counts':{'fit':600,'selection':200,'confirmation':300},'e20_object_overlap':0,
  'cached_gt_matches_original_subset_labels':True,'label_audits_and_negative_masks_recomputed':True,
  'fitting_candidates_and_selection_recomputed':True,'all_metrics_counts_and_alarm_monotonicity_recomputed':True,
  'confirmation_bootstrap_recomputed':True,'no_new_model_inference_performed_by_analysis':True,
  'duplicate_confirmation_global_rows':'Winner equals secondary global comparator; identical rows are expected, not independent experiments.'}
 dump(OUT/'E21_T4_Analysis.json',analysis);dump(OUT/'E21_T4_Verification.json',verification)
 dump(ARCH/'ANALYSIS.json',analysis);dump(ARCH/'VERIFICATION.json',verification)
 with (OUT/'E21_Per_Action.csv').open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(action_rows[0]));w.writeheader();w.writerows(action_rows)
 print(json.dumps({'winner':analysis['winner'],'confirmation_differences':delta,'intervals':analysis['paired_95_intervals'],'joint_interval_criterion_met':analysis['joint_interval_criterion_met']},indent=2),flush=True)
if __name__=='__main__':main()
