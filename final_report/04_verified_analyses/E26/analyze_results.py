"""Audit/recompute saved E26 outputs; never execute archived code or rerun models."""
from pathlib import Path
import csv,hashlib,json,shutil,sys,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
HERE=ROOT/'colab/e26_robustness';sys.path.insert(0,str(HERE))
from corruptions import corrupt,CONDITIONS,restrict
SRC=Path('/Users/yaminmyataung/Downloads/T14-E26-robust-20261208-063138-evidence-064813-636062.zip')
ARCH=ROOT/'research_archive/2026-12-08/E26_robust_T4';EV=ARCH/'evidence'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def close(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def score(rows):
 tp,fp,fn=rows.T;u=tp[:18]+fp[:18]+fn[:18]
 return np.array([np.divide(tp[:18],u,out=np.zeros(18),where=u>0).mean(),fn[18]/(tp[18]+fn[18]),1-fp[18]/(tp[:18]+fn[:18]).sum()])
def counts(gt,p):
 out=[]
 for y,pred in zip(gt,p):
  cm=np.bincount(y.ravel().astype(np.int64)*19+pred.ravel(),minlength=361).reshape(19,19);tp=np.diag(cm)
  out.append(np.stack([tp,cm.sum(0)-tp,cm.sum(1)-tp],axis=-1))
 return np.stack(out)
ARCH.mkdir(parents=True,exist_ok=True);(ARCH/'source_zips').mkdir(exist_ok=True);target=ARCH/'source_zips'/SRC.name
if not target.exists():shutil.copy2(SRC,target)
assert sha(SRC)==sha(target);EV.mkdir(exist_ok=True)
with zipfile.ZipFile(target) as z:
 assert z.testzip() is None;names=z.namelist();assert len(names)==len(set(names))
 for name in names:
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  b=z.read(name);p=EV/rel
  if p.exists():assert p.read_bytes()==b
  else:p.parent.mkdir(parents=True,exist_ok=True);p.write_bytes(b)
for file in (EV/'code').iterdir():
 options=[HERE/file.name,ROOT/'colab/e24/recall/official_validation'/file.name,ROOT/'colab/e24/recall'/file.name,ROOT/'colab/e22'/file.name]
 trusted=next(p for p in options if p.is_file());assert sha(file)==sha(trusted),file.name
rec=read(EV/'robustness/run.json');smoke=read(EV/'smoke/run.json')
assert rec['status']==smoke['status']=='complete' and not rec['smoke_only'] and smoke['smoke_only']
assert rec['device']==smoke['device']=='cuda' and rec['gpu']==smoke['gpu']=='Tesla T4'
assert rec['objects']==400 and rec['views']==1600 and smoke['objects']==2
assert rec['torch']=='2.5.1+cu121' and rec['numpy']=='1.26.4'
assert rec['lock']==smoke['lock'] and rec['source_sha256']==smoke['source_sha256']
assert all(rec['clean_reference_match'].values()) and all(smoke['clean_reference_match'].values())
for name,h in rec['source_sha256'].items():assert h==sha(EV/'code'/name)
original=read(ROOT/'research_archive/2026-11-21/E24_official_T4/evidence/partial/run.json')
for key in ['epoch','offset','weight_hashes','e24_development_record_sha256','e24_confirmation_record_sha256','model_python_files','assets']:assert rec['lock'][key]==original['lock'][key]
assert rec['lock']['actual_pip_freeze_sha256']==sha(EV/'pip-freeze.txt')
expected=read(HERE.parent/'e24/recall/official_validation/official_assets.json');assets=read(EV/'asset_verification.json')
assert expected.keys()==assets.keys()
for rel,info in expected.items():assert all(assets[rel][k]==v for k,v in info.items())
stage=read(EV/'staging_manifest.json');assert stage['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
for rel,h in original['lock']['model_python_files'].items():assert stage['staged_files'][rel]==h
reference=read(HERE/'robustness_reference.json');oldfile=ROOT/'research_archive/2026-11-21/E24_official_T4/evidence/partial/predictions.npz'
assert sha(oldfile)==reference['source_predictions_sha256']
with np.load(oldfile,allow_pickle=False) as z:
 ids=z['shape_ids'][:400];gt=z['gt'][:400].reshape(400,4,2048);cb=z['baseline'][:400].reshape(400,4,2048);ce=z['e24_epoch10_offset0.5'][:400].reshape(400,4,2048)
assert ids.tolist()==reference['shape_ids']
keys=['miou_18','background_point_fpr','foreground_recall'];results={};flat=[]
for condition in CONDITIONS:
 folder=EV/'robustness'/condition;export=read(folder/'summary.json');assert export==rec['results'][condition]
 assert sha(folder/'predictions.npz')==export['predictions_sha256'] and sha(folder/'paired_counts.npz')==export['counts_sha256']
 with np.load(folder/'predictions.npz',allow_pickle=False) as z:data={k:z[k] for k in z.files}
 np.testing.assert_array_equal(data['shape_ids'],ids)
 for oi,sid in enumerate(ids):
  _,y,indices=corrupt(np.zeros((4,2048,3),np.float32),gt[oi],str(sid),condition)
  np.testing.assert_array_equal(data['gt'][oi],y);np.testing.assert_array_equal(data['indices'][oi],indices)
  np.testing.assert_array_equal(data['clean_baseline'][oi],restrict(cb[oi],indices));np.testing.assert_array_equal(data['clean_e24'][oi],restrict(ce[oi],indices))
 if condition=='clean':
  np.testing.assert_array_equal(data['baseline'],cb);np.testing.assert_array_equal(data['e24'],ce)
 assert data['gt'].shape[-1]==export['points_per_view']
 ct={}
 with np.load(folder/'paired_counts.npz',allow_pickle=False) as z:
  for method in ['baseline','e24','clean_baseline','clean_e24']:
   assert data[method].shape==data['gt'].shape and np.isin(data[method],np.arange(19)).all()
   ct[method]=counts(data['gt'],data[method]);np.testing.assert_array_equal(z[method],ct[method])
 with (folder/'per_action.csv').open() as f:rows=list(csv.DictReader(f))
 for row in rows:
  index=(original['helpers'] and reference is not None) # No model execution.
  labels=['grasp','contain','lift','openable','layable','sittable','support','wrap_grasp','pourable','move','displaY','pushable','pull','listen','wear','press','cut','stab','none']
  ci=labels.index(row['action']);tp,fp,fn=ct[row['method']].sum(0)[ci]
  for k,v in [('tp',tp),('fp',fp),('fn',fn),('positive_objects',np.sum(ct[row['method']][:,ci,0]+ct[row['method']][:,ci,2]>0))]:assert int(row[k])==v
  close(float(row['iou']),0 if tp+fp+fn==0 else tp/(tp+fp+fn))
 scores={k:score(v.sum(0)) for k,v in ct.items()}
 change={'e24_minus_baseline':scores['e24']-scores['baseline'],'baseline_degradation':scores['baseline']-scores['clean_baseline'],'e24_degradation':scores['e24']-scores['clean_e24']}
 change['degradation_difference']=change['e24_degradation']-change['baseline_degradation']
 for name,v in scores.items():close(v,[export['scores'][name][k] for k in keys])
 for name,v in change.items():close(v,[export['changes'][name][k] for k in keys])
 rng=np.random.default_rng(20261208);boot={name:[] for name in change}
 for _ in range(2000):
  idx=rng.integers(0,400,400);s={name:score(rows[idx].sum(0)) for name,rows in ct.items()}
  boot['e24_minus_baseline'].append(s['e24']-s['baseline']);boot['baseline_degradation'].append(s['baseline']-s['clean_baseline']);boot['e24_degradation'].append(s['e24']-s['clean_e24']);boot['degradation_difference'].append((s['e24']-s['clean_e24'])-(s['baseline']-s['clean_baseline']))
 for name,draws in boot.items():close(np.quantile(draws,[.025,.975],axis=0).T,[export['paired_95_intervals'][name][k] for k in keys])
 results[condition]=export
 for method in ('baseline','e24'):flat.append({'condition':condition,'method':method,**{k+'_percent':float(v*100) for k,v in zip(keys,scores[method])}})
with (EV/'robustness/robustness_table.csv').open() as f:table=list(csv.DictReader(f))
for a,b in zip(flat,table):
 assert a['condition']==b['condition'] and a['method']==b['method']
 for k,v in a.items():
  if k.endswith('_percent'):close(v,float(b[k]))
with (OUT/'E26_Verified_Table.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(flat[0]));w.writeheader();w.writerows(flat)
verified={'status':'verified_complete_saved_T4_robustness','archive':SRC.name,'archive_sha256':sha(SRC),'archive_files':len(names),
 'all_saved_sources_match_trusted_local_files':True,'locked_E24_and_environment_and_inputs_verified':True,
 'objects':400,'views':1600,'conditions':list(CONDITIONS),'clean_predictions_exactly_match_original_official_cache':True,
 'all_retained_indices_and_labels_verified':True,'all_matched_clean_references_verified':True,
 'all_counts_scores_class_supports_and_2000_draw_intervals_recomputed':True,'new_inference_or_training':False,
 'scope':'fixed synthetic perturbations on reused official partial-view objects; no independent unseen-data claim',
 'results':results}
(OUT/'E26_T4_Verification.json').write_text(json.dumps(verified,indent=2)+'\n')
report='''E26 synthetic robustness — verified result (8 December 2026)

Completed real Tesla T4 evaluation: 400 reused validation objects, four
partial views each, clean plus all four prespecified stress conditions.
Clean predictions reproduce the official baseline/E24 cache exactly.
Recomputed all per-object counts, main metrics, per-action localization
statistics and 2,000-draw paired whole-object intervals. Retained point indices,
GT labels and matched-clean reference predictions were checked for every
object/condition. No new inference or training was performed in this audit.

All rates are percentages; columns show canonical -> E24.
Condition         mIoU18           Background FPR     Foreground recall
'''
for condition in CONDITIONS:
 b=results[condition]['scores']['baseline'];e=results[condition]['scores']['e24']
 report+=f"{condition:<16} {b['miou_18']*100:5.2f} -> {e['miou_18']*100:5.2f}   {b['background_point_fpr']*100:5.2f} -> {e['background_point_fpr']*100:5.2f}     {b['foreground_recall']*100:5.2f} -> {e['foreground_recall']*100:5.2f}\n"
report+='''
Interpretation
1. Clean subset: E24's mIoU point estimate is higher by .75 pp, but the
   interval [-.10,+1.62] crosses zero on this reduced 400-object group.
   This does not replace the earlier full 2,285-object official result.
2. At 25% random removal, E24 has +.82 pp mIoU, interval [+0.03,+2.43],
   lower FPR, and a recall difference within the earlier two-point allowance.
   This retains a favorable operating point under this particular stress.
3. At 50% removal, the mIoU difference is uncertain: +.51 pp, interval
   [-.59,+1.54]. Background FPR is lower. For both removal levels the
   mIoU difference-of-degradation interval crosses zero: reduced mIoU
   sensitivity to point removal is not established.
4. At noise std .01, E24's mIoU advantage is uncertain: +.20 pp, interval
   [-.69,+1.04]. Its mIoU loss versus matched clean is 1.98 pp, compared
   with 1.43 pp for canonical. The degradation difference is -.55 pp,
   interval [-.99,-.0068]; this unadjusted borderline result should be
   described cautiously across multiple exploratory comparisons.
5. At noise std .02, E24's mIoU is .57 pp below canonical, interval
   [-1.13,-.0134]. Its mIoU loss from matched clean is 12.52 pp versus
   11.20 pp for canonical; the extra loss is 1.31 pp, interval
   [.53,2.02] when expressed as additional positive loss. E24 is not
   established as more robust to coordinate noise and is worse in this
   tested higher-noise comparison.
6. Background FPR is lower for E24 in every condition, but under stronger
   noise foreground recall collapses to about 49% for both models. Falling
   FPR as noise grows cannot be interpreted as improved affordance detection.

Scope and reporting
The noise is applied to unit-radius normalized coordinates, with fixed
std .01/.02 and no re-normalization. Each stress has one deterministic
realization per view. Point removal retains 1536/1024 original points with
nested subsets. Its degradation compares corrupt predictions with clean
predictions on exactly those retained points, not with the full clean cloud.
Intervals condition on these objects, corruptions and fitted model. They are
unadjusted for multiple comparisons; no overall pass/winner was prespecified.
This is a reduced T14 synthetic stress test, not PointCloud-C reproduction,
a proof of real occlusion robustness, or independent unseen-data evaluation.

Suggested final claim
E24 retained lower annotated-background false-positive rates under all tested
perturbations. Its mIoU advantage was retained at 25% random point removal,
while differences at 50% removal and mild noise were uncertain. Both models
were sensitive to stronger coordinate noise, where E24 had lower mIoU and
larger mIoU degradation. We therefore do not claim general robustness gains.

Next work
The robustness experiment is now completed with mixed/negative evidence.
Keep E24 fixed and add these limits to the final report and presentation.
Independent unseen-data generalization remains untested, and full-shape
mIoU improvement remains uncertain. Do not retune using E26 outcomes and
present a repeat on the same objects as fresh confirmation. With the final
due on 9 December, prioritize the report, slides, video and source package.
'''
(OUT/'E26_Robustness_Results.txt').write_text(report)
print('Verified E26: all five conditions, point correspondences, counts and paired intervals. Mixed robustness evidence; no new model run.')
