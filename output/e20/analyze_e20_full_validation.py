from pathlib import Path
import csv,hashlib,json,shutil,sys,zipfile
import numpy as np

ROOT=Path('/Users/yaminmyataung/Documents/ChatGPT/3D Vision Research')
SRC=ROOT/'colab/e20';OUT=ROOT/'output/e20';ARCHIVE=ROOT/'research_archive/2026-11-15/E20_colab_T4_validation'
ARCHIVE.mkdir(parents=True,exist_ok=True);(ARCHIVE/'source_zips').mkdir(exist_ok=True)
NAMES=['T14-E20-Validation-20261114-201924-evidence-204613.zip','T14-E20-Validation-20261114-201924-evidence-204602.zip','T14-E20-Validation-20261114-201924-evidence-203731.zip','T14-E20-Validation-20261114-201924-evidence-202813.zip']
sha=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
archive_index=[]
for name in NAMES:
 source=Path('/Users/yaminmyataung/Downloads')/name;target=ARCHIVE/'source_zips'/name;shutil.copy2(source,target)
 with zipfile.ZipFile(target) as z:
  assert z.testzip() is None
  runs={path:json.loads(z.read(path))['status'] for path in z.namelist() if path.endswith('/run.json')}
 archive_index.append({'file':name,'bytes':target.stat().st_size,'sha256':sha(target),'zip_crc_valid':True,'run_statuses':runs})
EVIDENCE=ARCHIVE/'evidence';EVIDENCE.mkdir(exist_ok=True)
with zipfile.ZipFile(ARCHIVE/'source_zips'/NAMES[0]) as z:
 for info in z.infolist():
  rel=Path(info.filename);assert not rel.is_absolute() and '..' not in rel.parts
  path=EVIDENCE/rel;path.parent.mkdir(parents=True,exist_ok=True);path.write_bytes(z.read(info))
with zipfile.ZipFile(ARCHIVE/'source_zips'/NAMES[0]) as a,zipfile.ZipFile(ARCHIVE/'source_zips'/NAMES[1]) as b:
 assert set(a.namelist())==set(b.namelist())
 changed=[name for name in a.namelist() if a.read(name)!=b.read(name)]
 assert not changed

# Numerical code is from our reviewed local source, never executed from the ZIP.
sys.path.insert(0,str(SRC))
from run_e20 import evaluate,intervals,LABELS
from run_e20_validation import load_lock
cal,con=load_lock(EVIDENCE/'code')
assert cal['selected_b']==con['selected_b']==.75
DEVELOPMENT=ROOT/'research_archive/2026-11-15/E20_colab_T4_development/evidence'
for phase in ['calibration','confirmation']:
 assert (EVIDENCE/'code'/f'locked_{phase}_t4.json').read_bytes()==(DEVELOPMENT/'results'/phase/'run.json').read_bytes()
for file in ['run_e20.py','e19_geometry.py','audit_labels.py','PROTOCOL.md','run_e20_validation.py','VALIDATION_PROTOCOL.md']:
 assert sha(EVIDENCE/'code'/file)==sha(SRC/file)
expected=json.loads((SRC/'validation_assets_expected.json').read_text())
assets=json.loads((EVIDENCE/'asset_verification.json').read_text())
for name,identity in expected.items():assert assets[name]['sha256']==identity['sha256'] and assets[name]['bytes']==identity['bytes']
manifest=json.loads((EVIDENCE/'staging_manifest.json').read_text())
for file,identity in manifest['helper_files'].items():assert sha(EVIDENCE/'code'/file)==identity

records={};analysis={};action_rows=[];case_rows=[]
E19=ROOT/'research_archive/2026-11-15/E19_colab_T4_labelaudit_v2/evidence/results'
for split in ['partial','full']:
 folder=EVIDENCE/'results'/split;r=json.loads((folder/'run.json').read_text());records[split]=r
 assert r['status']=='complete' and r['max_shapes']==0 and r['objects']==2285 and r['device']=='cuda' and r['gpu_name']=='Tesla T4' and r['selected_b']==.75
 assert r['views']==(9140 if split=='partial' else 2285) and r['bootstrap_resamples']==2000
 assert r['torch_version']==cal['torch_version']
 assert r['calibration_record_sha256']==sha(EVIDENCE/'code/locked_calibration_t4.json')
 assert r['confirmation_record_sha256']==sha(EVIDENCE/'code/locked_confirmation_t4.json')
 assert r['runner_sha256']==sha(EVIDENCE/'code/run_e20_validation.py')
 assert r['validation_protocol_sha256']==sha(EVIDENCE/'code/VALIDATION_PROTOCOL.md')
 for key,file in [('geometry_sha256','e19_geometry.py'),('audit_sha256','audit_labels.py')]:assert r[key]==sha(EVIDENCE/'code'/file)
 with np.load(folder/'cached_margins.npz',allow_pickle=False) as pack:cache={k:pack[k] for k in pack.files}
 assert len(cache['shape_ids'])==2285 and len(set(cache['shape_ids']))==2285
 assert cache['shape_ids'].astype(str).tolist()==(folder/'shape_ids.txt').read_text().splitlines()
 assert len(cache['offsets'])==2286 and cache['offsets'][0]==0 and cache['offsets'][-1]==len(cache['gt'])
 assert np.all(np.diff(cache['offsets'])==(8192 if split=='partial' else 2048))
 assert len(cache['gt'])==(18718720 if split=='partial' else 4679680)
 assert cache['negative'].shape==(2285,18) and cache['negative'].dtype==bool and np.isfinite(cache['margin']).all()
 base,baseline,alarm0,fp0=evaluate(cache,0);adjusted_counts,adjusted,alarm1,fp1=evaluate(cache,.75)
 assert np.all(alarm1<=alarm0) and np.all(fp1<=fp0+1e-15)
 # The action deletion property is checked pointwise, independent of labels.
 from run_e20 import predict
 pred0=predict(cache['margin'],cache['foreground'],0);pred1=predict(cache['margin'],cache['foreground'],.75)
 assert np.all((pred1==18)|(pred1==pred0))
 with np.load(folder/'paired_counts.npz',allow_pickle=False) as saved:
  np.testing.assert_array_equal(saved['baseline'],base);np.testing.assert_array_equal(saved['adjusted'],adjusted_counts)
 assert np.array_equal(base[...,0]+base[...,2],adjusted_counts[...,0]+adjusted_counts[...,2])
 for key,computed in [('baseline',baseline),('adjusted',adjusted)]:
  for field in computed:
   if field=='per_action_negative':
    for x,y in zip(computed[field],r[key][field]):
     assert x['action']==y['action'] and x['negative_objects']==y['negative_objects']
     np.testing.assert_allclose([x['any_alarm_rate'],x['mean_false_positive_point_fraction']],[y['any_alarm_rate'],y['mean_false_positive_point_fraction']],rtol=0,atol=1e-14)
   else:np.testing.assert_allclose(computed[field],r[key][field],rtol=0,atol=1e-14)
 ci=intervals(base,adjusted_counts)
 for key in ci:np.testing.assert_allclose(ci[key],r['paired_95_intervals'][key],rtol=0,atol=1e-14)
 criterion=ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0
 assert bool(criterion)==r['joint_interval_criterion_met']==False
 # Independently match baseline counts and negative eligibility to verified E19.
 with np.load(E19/split/'object_counts.npz',allow_pickle=False) as old:
  np.testing.assert_array_equal(base,old['counts'][:,0]);np.testing.assert_array_equal(cache['shape_ids'],old['shape_ids'])
 assert r['baseline_matches_E19_reference'] is True
 index={str(s):i for i,s in enumerate(cache['shape_ids'])};label_index={name:i for i,name in enumerate(LABELS)}
 negative=np.zeros((2285,18),dtype=bool)
 for row in csv.DictReader((E19/split/'negative_object_action.csv').open()):
  if row['condition']=='A_canonical':negative[index[row['shape_id']],label_index[row['action']]]=True
 np.testing.assert_array_equal(cache['negative'],negative)
 assert r['label_audit']==json.loads((E19/split/'label_audit.json').read_text())
 assert r['label_audit']['conflicting_object_action_pairs']==14
 saved_class={(row['condition'],row['action']):row for row in csv.DictReader((folder/'per_action_summary.csv').open())}
 global0=base.sum(0);global1=adjusted_counts.sum(0)
 class_iou0=global0[:,0]/global0.sum(1);class_iou1=global1[:,0]/global1.sum(1)
 for ci_index,label in enumerate(LABELS):
  for condition,values,summary in [('baseline',class_iou0,baseline),('adjusted',class_iou1,adjusted)]:
   saved=saved_class[condition,label]
   np.testing.assert_allclose(float(saved['global_iou']),values[ci_index],rtol=0,atol=1e-14)
   np.testing.assert_allclose([float(saved['any_alarm_rate']),float(saved['mean_false_positive_point_fraction'])],[summary['per_action_negative'][ci_index]['any_alarm_rate'],summary['per_action_negative'][ci_index]['mean_false_positive_point_fraction']],rtol=0,atol=1e-14)
  action_rows.append({'split':split,'action':label,'baseline_iou_percent':100*class_iou0[ci_index],'adjusted_iou_percent':100*class_iou1[ci_index],'delta_iou_pp':100*(class_iou1[ci_index]-class_iou0[ci_index]),'removed_true_positive_points':int(global0[ci_index,0]-global1[ci_index,0]),'removed_false_positive_points':int(global0[ci_index,1]-global1[ci_index,1]),'negative_objects':baseline['per_action_negative'][ci_index]['negative_objects'],'baseline_negative_any_alarm_percent':100*baseline['per_action_negative'][ci_index]['any_alarm_rate'],'adjusted_negative_any_alarm_percent':100*adjusted['per_action_negative'][ci_index]['any_alarm_rate']})
 # Predefine a balanced illustrative selection; do not tune b from examples.
 gt_counts=base[:,0,0]+base[:,0,2] # only used below via complete class arrays
 for oi,sid in enumerate(cache['shape_ids'].astype(str)):
  for cond,ct in [('baseline',base),('adjusted',adjusted_counts)]:
   if cond=='baseline':
    un=ct[oi,:18].sum(1);bscore=np.nanmean(np.divide(ct[oi,:18,0],un,out=np.full(18,np.nan),where=un>0))
   else:
    un=ct[oi,:18].sum(1);ascore=np.nanmean(np.divide(ct[oi,:18,0],un,out=np.full(18,np.nan),where=un>0))
  case_rows.append({'split':split,'shape_id':sid,'baseline_object_macro_iou_percent':100*float(bscore),'adjusted_object_macro_iou_percent':100*float(ascore),'delta_object_macro_iou_pp':100*float(ascore-bscore),'selection_scope':'diagnostic examples only; object-macro is not the primary pooled metric'})
 analysis[split]={'baseline':baseline,'adjusted':adjusted,'delta_miou_pp':100*(adjusted['miou_18']-baseline['miou_18']),'delta_background_fpr_pp':100*(adjusted['background_point_fpr']-baseline['background_point_fpr']),'paired_intervals_pp':{k:[100*x for x in value] for k,value in ci.items()},'recall_change_pp':100*(adjusted['any_foreground_recall']-baseline['any_foreground_recall']),'primary_joint_criterion_met':False,'objects':2285,'views':r['views'],'all_points_recomputed':len(cache['gt']),'per_action_improved_count':int(np.sum(class_iou1[:18]>class_iou0[:18])),'per_action_worse_count':int(np.sum(class_iou1[:18]<class_iou0[:18])),'evaluation_seconds':r['evaluation_seconds']}
 print('Verified',split,': all cached predictions, paired counts, metrics, primary intervals, original baseline and negative eligibility.',flush=True)
for key in ['selected_b','checkpoint_sha256','calibration_record_sha256','confirmation_record_sha256','geometry_sha256','audit_sha256','dataset_files','label_audit']:
 assert records['partial'][key]==records['full'][key]
assert (EVIDENCE/'results/partial/shape_ids.txt').read_bytes()==(EVIDENCE/'results/full/shape_ids.txt').read_bytes()
verification={'source_zips':archive_index,'latest_two_are_identical_file_for_file':True,'complete_T4_partial_and_full_runs':True,'locked_b':.75,'development_records_identical_to_verified_T4_evidence':True,'calibration_not_repeated_or_changed':True,'data_and_helper_hashes_match':True,'baseline_counts_exactly_match_E19_for_both_inputs':True,'every_prediction_recomputed_from_cached_margins':True,'pairing_and_action_deletion_property_verified':True,'all_negative_eligibility_masks_match_E19_v2':True,'metrics_per_action_tables_and_2000_bootstrap_intervals_verified':True,'primary_joint_validation_criterion_met':False,'scope':'exploratory reused validation; one T4 inference seed; no new model inference in this analysis'}
(ARCHIVE/'VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n');(OUT/'E20_Full_Validation_Verification.json').write_text(json.dumps(verification,indent=2)+'\n')
(ARCHIVE/'ANALYSIS.json').write_text(json.dumps(analysis,indent=2)+'\n');(OUT/'E20_Full_Validation_Analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
for name,rows in [('E20_Validation_Per_Action.csv',action_rows),('E20_Validation_Object_Diagnostics.csv',case_rows)]:
 with (OUT/name).open('w',newline='') as f:
  writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
print('Verified evidence and analysis saved to:',ARCHIVE,flush=True)
