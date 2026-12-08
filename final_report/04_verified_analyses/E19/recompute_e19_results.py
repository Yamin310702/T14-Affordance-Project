from pathlib import Path
import csv,hashlib,io,json,shutil,zipfile
import numpy as np

ROOT=Path('/Users/yaminmyataung/Documents/ChatGPT/3D Vision Research')
DOWNLOADS=Path('/Users/yaminmyataung/Downloads')
ARCHIVE=ROOT/'research_archive/2026-11-15/E19_colab_T4_labelaudit_v2'
REPORT=ROOT/'output/e19'
ARCHIVE.mkdir(parents=True,exist_ok=True);REPORT.mkdir(parents=True,exist_ok=True)
(ARCHIVE/'source_zips').mkdir(exist_ok=True)
names=['T14-E19-20261114-175818-labelaudit-v2-190953-evidence-192858.zip','T14-E19-20261114-175818-labelaudit-v2-190953-evidence-192850.zip','T14-E19-20261114-175818-labelaudit-v2-190953-evidence-192101.zip','T14-E19-20261114-175818-evidence-190953.zip','T14-E19-20261114-175818-evidence-185632.zip']
sha=lambda b:hashlib.sha256(b).hexdigest()
inventory=[]
for name in names:
 p=DOWNLOADS/name;shutil.copy2(p,ARCHIVE/'source_zips'/name)
 with zipfile.ZipFile(p) as z:
  assert z.testzip() is None
  statuses={f:json.loads(z.read(f)).get('status') for f in z.namelist() if f.endswith('/run.json')}
  inventory.append({'file':name,'bytes':p.stat().st_size,'sha256':sha(p.read_bytes()),'zip_crc_valid':True,'statuses':statuses})
LATEST=DOWNLOADS/names[0]
EVIDENCE=ARCHIVE/'evidence'
EVIDENCE.mkdir(exist_ok=True)
with zipfile.ZipFile(LATEST) as z:
 for info in z.infolist():
  relative=Path(info.filename)
  assert not relative.is_absolute() and '..' not in relative.parts
  target=EVIDENCE/relative;target.parent.mkdir(parents=True,exist_ok=True)
  target.write_bytes(z.read(info))
with zipfile.ZipFile(DOWNLOADS/names[0]) as a,zipfile.ZipFile(DOWNLOADS/names[1]) as b:
 common=set(a.namelist())&set(b.namelist())
 assert all(a.read(n)==b.read(n) for n in common if n.startswith('results/'))
 duplicate={'result_files_identical_between_latest_two':True,'latest_extra_files':sorted(set(a.namelist())-set(b.namelist())),'changed_common_files':[n for n in sorted(common) if a.read(n)!=b.read(n)]}

labels=[a['canonical'] for a in json.loads((EVIDENCE/'code/prompts.json').read_text())['actions']]
conditions=['A_canonical','B_single_paraphrase','C_three_map_average']
asset_expected=json.loads((ROOT/'colab/e19/assets_expected.json').read_text())
verified_assets=json.loads((EVIDENCE/'asset_verification.json').read_text())
assert all(verified_assets[k]['sha256']==v['sha256'] and verified_assets[k]['bytes']==v['bytes'] for k,v in asset_expected.items())
manifest=json.loads((EVIDENCE/'staging_manifest.json').read_text())
assert all(sha((EVIDENCE/'code'/name).read_bytes())==identity for name,identity in manifest['helper_files'].items())
assert (EVIDENCE/'code/prompts.json').read_bytes()==(ROOT/'research_archive/2026-11-09/E19_prompt_strategies/prompts.json').read_bytes()
# Use the numerical functions already reviewed locally; never execute code from the uploaded ZIP.
import sys
sys.path.insert(0,str(ROOT/'colab/e19'))
from run_e19_cuda import ious,paired_intervals
analysis={};records={};alarm_details=[]
for split in ['partial','full']:
 folder=EVIDENCE/'results'/split
 record=json.loads((folder/'run.json').read_text());records[split]=record
 assert record['status']=='complete' and record['device']=='cuda' and record['gpu_name']=='Tesla T4'
 assert record['max_shapes']==0 and record['shape_count']==2285 and record['bootstrap_resamples']==2000
 assert record['protocol_version']=='E19_label_audit_v2'
 for key,file in [('runner_sha256','run_e19_cuda.py'),('geometry_helper_sha256','e19_geometry.py'),('label_audit_sha256','audit_labels.py'),('prompts_sha256','prompts.json')]:
  assert record[key]==sha((EVIDENCE/'code'/file).read_bytes())
 assert record['checkpoint_sha256']==asset_expected['checkpoints/best_model_openad_pn2_partial.t7']['sha256']
 assert record['dataset_files']=={Path(k).name:v['sha256'] for k,v in asset_expected.items() if k.startswith('data/')}
 with np.load(folder/'object_counts.npz',allow_pickle=False) as pack:ct=pack['counts'];ids=pack['shape_ids'].astype(str)
 assert ct.shape==(2285,3,19,3) and np.all(ct>=0)
 assert len(set(ids))==2285 and ids.tolist()==sorted(ids.tolist())
 assert (folder/'shape_ids.txt').read_text().splitlines()==ids.tolist()
 gt=ct[:,:,:,0]+ct[:,:,:,2]
 assert np.array_equal(gt[:,0],gt[:,1]) and np.array_equal(gt[:,0],gt[:,2])
 npoints=gt[:,0].sum(axis=1)
 assert np.all(npoints==(8192 if split=='partial' else 2048))
 assert record['view_count']==(9140 if split=='partial' else 2285)
 macro=np.nanmean(ious(ct.sum(axis=0))[:,:18],axis=1)
 np.testing.assert_allclose(macro,[record['macro_iou_18'][c] for c in conditions],rtol=0,atol=1e-14)
 intervals=paired_intervals(ct,20261109,2000)
 for contrast,values in intervals.items():np.testing.assert_allclose(values,record['paired_95_intervals'][contrast],rtol=0,atol=1e-14)
 audit=json.loads((folder/'label_audit.json').read_text())
 assert audit==record['label_audit'] and audit['conflicting_object_action_pairs']==14
 conflicts=list(csv.DictReader((folder/'annotation_conflicts.csv').open()))
 assert len(conflicts)==14
 excluded={(r['shape_id'],r['action']) for r in conflicts}
 class_index={name:i for i,name in enumerate(labels)};object_index={name:i for i,name in enumerate(ids)};cond_index={name:i for i,name in enumerate(conditions)}
 rows=list(csv.DictReader((folder/'per_action_summary.csv').open()))
 assert len(rows)==54
 negative_pairs={action:[] for action in labels}
 # Validate each negative-object prediction count against the NPZ counts.
 negative_rows=0
 for row in csv.DictReader((folder/'negative_object_action.csv').open()):
  sid,condition,action=row['shape_id'],row['condition'],row['action']
  oi,ki,ci=object_index[sid],cond_index[condition],class_index[action]
  assert (sid,action) not in excluded
  assert gt[oi,ki,ci]==0
  pred=int(ct[oi,ki,ci,0]+ct[oi,ki,ci,1]);total=int(npoints[oi])
  assert pred==int(row['predicted_points']) and total==int(row['evaluated_points'])
  assert int(row['any_alarm'])==int(pred>0)
  assert abs(float(row['false_positive_point_fraction'])-pred/total)<1e-14
  if ki==0:negative_pairs[action].append(sid)
  negative_rows+=1
 assert negative_rows==3*sum(audit['negative_objects_by_action'].values())
 # Validate per-object class counts and explicit unknown flags; no objects dropped.
 object_rows=0;unknown_rows=0
 for row in csv.DictReader((folder/'per_object_action.csv').open()):
  oi,ki,ci=object_index[row['shape_id']],cond_index[row['condition']],class_index[row['action']]
  assert tuple(map(int,[row['tp'],row['fp'],row['fn']]))==tuple(ct[oi,ki,ci])
  conflict=(row['shape_id'],row['action']) in excluded
  assert (row['label_reference_status']=='annotation_conflict')==conflict
  if conflict:assert row['verified_label_negative']=='False';unknown_rows+=1
  object_rows+=1
 assert object_rows==2285*3*18 and unknown_rows==42
 # Reconstruct negative-object summaries and every paired alarm interval.
 rng=np.random.default_rng(20261109)
 for ci,action in enumerate(labels):
  oi=np.array([object_index[sid] for sid in negative_pairs[action]],dtype=int)
  assert len(set(oi))==len(oi)==audit['negative_objects_by_action'][action]
  predicted=ct[oi,:,ci,0]+ct[oi,:,ci,1]
  fractions=predicted/npoints[oi,None]
  alarms=predicted>0
  for ki,condition in enumerate(conditions):
   sr=next(r for r in rows if r['condition']==condition and r['action']==action)
   assert int(sr['negative_objects'])==len(oi)
   np.testing.assert_allclose([float(sr['global_iou']),float(sr['any_alarm_rate']),float(sr['mean_false_positive_point_fraction'])],[ious(ct.sum(axis=0))[ki,ci],alarms[:,ki].mean(),fractions[:,ki].mean()],rtol=0,atol=1e-14)
  for ki in [1,2]:
   for field,values in [('any_alarm',alarms.astype(float)),('false_positive_point_fraction',fractions)]:
    delta=values[:,ki]-values[:,0]
    bs=[float(delta[rng.integers(0,len(delta),len(delta))].mean()) for _ in range(2000)]
    effect=record['negative_paired_differences'][action][conditions[ki]+'_'+field]
    np.testing.assert_allclose([delta.mean(),*np.quantile(bs,[.025,.975])],[effect['delta'],*effect['ci95']],rtol=0,atol=1e-14)
    alarm_details.append({'split':split,'action':action,'contrast':conditions[ki]+'_minus_A','measure':field,'negative_objects':len(oi),'delta_pp':100*effect['delta'],'ci95_low_pp':100*effect['ci95'][0],'ci95_high_pp':100*effect['ci95'][1]})
 totals=ct.sum(axis=0)
 measurements={}
 for ki,condition in enumerate(conditions):
  c=totals[ki];total=int((c[:,0]+c[:,2]).sum());fg=int((c[:18,0]+c[:18,2]).sum());bg=int(c[18,0]+c[18,2])
  sr=[r for r in rows if r['condition']==condition]
  measurements[condition]={'miou_18_percent':100*float(macro[ki]),'miou_19_percent':100*float(np.nanmean(ious(totals)[ki])),
   'predicted_foreground_percent':100*(total-int(c[18,0]+c[18,1]))/total,
   'correct_action_foreground_recall_percent':100*int(c[:18,0].sum())/fg,
   'any_foreground_detection_recall_percent':100*(fg-int(c[18,1]))/fg,
   'background_point_false_positive_percent':100*int(c[18,2])/bg,
   'macro_action_negative_object_any_alarm_percent':100*np.mean([float(r['any_alarm_rate']) for r in sr]),
   'macro_action_negative_object_fp_point_fraction_percent':100*np.mean([float(r['mean_false_positive_point_fraction']) for r in sr]),
   'evaluated_points':total}
 analysis[split]={'conditions':measurements,'c_minus_a_miou_pp':100*(macro[2]-macro[0]),'b_minus_a_miou_pp':100*(macro[1]-macro[0]),'paired_intervals_pp':{k:[100*x for x in v] for k,v in intervals.items()},'negative_object_rows_validated':negative_rows,'per_object_action_rows_validated':object_rows,'unknown_rows_validated':unknown_rows,'evaluation_loop_seconds':record['inference_seconds'],'per_action':rows}
 print('Verified',split,': counts, macro IoU, 2,000-resample intervals, CSVs and every alarm interval.',flush=True)
for key in ['prompts_sha256','checkpoint_sha256','runner_sha256','geometry_helper_sha256','label_audit_sha256','label_audit','dataset_files']:
 assert records['partial'][key]==records['full'][key]
assert (EVIDENCE/'results/partial/shape_ids.txt').read_bytes()==(EVIDENCE/'results/full/shape_ids.txt').read_bytes()
forward=json.loads((EVIDENCE/'native_forward_check.json').read_text())
assert forward['status']=='complete' and forward['device']=='cuda' and forward['argmax_identical']
verification={'source_zip_inventory':inventory,'latest_two_comparison':duplicate,'latest_evidence_directory':str(EVIDENCE),'latest_sha256':inventory[0]['sha256'],'full_partial_complete_on_Tesla_T4':True,'same_objects_prompts_checkpoint_runner_and_audit':True,'input_hashes_match_expected':True,'packaged_code_hashes_verified':True,'fixed_prompts_match_original':True,'metric_and_bootstrap_recomputation_passed':True,'all_per_object_and_negative_csv_counts_verified':True,'alarm_interval_recomputation_passed':True,'native_forward_check':forward,'execution_evidence_source':'user-supplied Colab ZIP; no new inference run by this analysis'}
(ARCHIVE/'VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')
(ARCHIVE/'ANALYSIS.json').write_text(json.dumps(analysis,indent=2)+'\n')
(REPORT/'E19_T4_Verification.json').write_text(json.dumps(verification,indent=2)+'\n')
(REPORT/'E19_T4_Analysis.json').write_text(json.dumps(analysis,indent=2)+'\n')
with (REPORT/'E19_Per_Action_Alarm_Contrasts.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(alarm_details[0]));w.writeheader();w.writerows(alarm_details)
print('Analysis saved:',REPORT,flush=True)
