"""Verify and recompute supplied E25 evidence; no new model runs or fitting."""
from pathlib import Path
import csv,hashlib,json,pickle,shutil,sys,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'colab/e22'))
from audit_labels import audit_annotations,is_negative
ARCH=ROOT/'research_archive/2026-12-03/E25_query_T4';EV=ARCH/'evidence'
FILES=['T14-E25-query-20261203-053459-evidence-'+s+'.zip' for s in ['063313-181172','063646-499575','064253-813873']]
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def close(a,b):
 if a is None or b is None:assert a==b
 else:assert np.isclose(a,b,atol=1e-10,rtol=1e-10),(a,b)
def score(ct):
 tp,fp,fn=ct.T;u=tp[:18]+fp[:18]+fn[:18]
 return np.array([np.divide(tp[:18],u,out=np.zeros(18),where=u>0).mean(),fn[18]/(tp[18]+fn[18]),1-fp[18]/(tp[:18]+fn[:18]).sum()])
ARCH.mkdir(parents=True,exist_ok=True);(ARCH/'source_zips').mkdir(exist_ok=True);EV.mkdir(exist_ok=True)
exports=[];maps=[]
for i,name in enumerate(FILES):
 source=Path('/Users/yaminmyataung/Downloads')/name;target=ARCH/'source_zips'/name
 if not target.exists():shutil.copy2(source,target)
 assert sha(source)==sha(target)
 with zipfile.ZipFile(target) as z:
  assert z.testzip() is None;names=z.namelist();assert len(names)==len(set(names))
  digests={}
  for rel in names:
   p=Path(rel);assert not p.is_absolute() and '..' not in p.parts
   content=z.read(rel);digests[rel]=hashlib.sha256(content).hexdigest()
   if i==2:
    dest=EV/p
    if dest.exists():assert dest.read_bytes()==content
    else:dest.parent.mkdir(parents=True,exist_ok=True);dest.write_bytes(content)
 maps.append(digests);exports.append({'archive':name,'sha256':sha(target),'files':len(names)})
for earlier in maps[:2]:assert all(maps[2].get(k)==v for k,v in earlier.items())
for file in (EV/'code').iterdir():
 options=[ROOT/d/file.name for d in ['colab/e25','colab/e22','colab/e24/recall','colab/e24/recall/official_validation']]
 src=next(p for p in options if p.is_file());assert sha(file)==sha(src),file.name
assets=ROOT/'output/e25/T14-E25-query-assets';expected=read(ROOT/'colab/e25/e25_assets.json');uploaded=read(EV/'asset_verification.json')
assert uploaded.keys()==expected.keys()
for rel,info in expected.items():
 assert all(uploaded[rel][k]==v for k,v in info.items())
 assert (assets/rel).stat().st_size==info['bytes'] and sha(assets/rel)==info['sha256']
 if rel.startswith('e24_lock/'):assert sha(EV/rel)==info['sha256']
manifest=read(EV/'split_manifest.json');assert sha(EV/'split_manifest.json')==sha(assets/'split_manifest.json')
assert not set(manifest['splits']['development']['shape_ids'])&set(manifest['splits']['confirmation']['shape_ids'])
excluded=set(manifest['excluded_prior_study_ids']);assert len(excluded)==6178
for part in ['development','confirmation']:assert not set(manifest['splits'][part]['shape_ids'])&excluded
stages={s:read(EV/s/'run.json') for s in ['smoke','train','development','confirmation']}
identity=stages['train']['identity']
for name,rec in stages.items():
 assert rec['stage']==name and rec['status']=='complete' and rec['identity']==identity
assert identity['gpu']=='Tesla T4' and identity['torch']=='2.5.1+cu121' and identity['numpy']=='1.26.4' and identity['cuda']=='12.1'
assert identity['pip_freeze_sha256']==sha(EV/'pip-freeze.txt') and identity['manifest']==sha(EV/'split_manifest.json')
for name,h in identity['e25_helpers'].items():assert sha(EV/'code'/name)==h
for name,h in identity['helpers'].items():assert sha(EV/'code'/name)==h
assert identity['checkpoint']==expected['best_model_openad_pn2_partial.t7']['sha256']
stage=read(EV/'staging_manifest.json');assert stage['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
for rel,h in identity['model_python_files'].items():assert h==stage['staged_files'][rel]
train=stages['train'];dev=stages['development'];conf=stages['confirmation']
assert train['smoke_record_sha256']==sha(EV/'smoke/run.json')==dev['smoke_record_sha256']==conf['smoke_record_sha256']
assert train['training_runs']==6 and train['epochs_per_fit']==10 and train['object_updates']==72000
assert len(train['checkpoints'])==18 and len(train['epochs'])==30
for key,entry in train['checkpoints'].items():assert entry['name']==key+'.pt' and sha(EV/'train'/entry['name'])==entry['sha256']
assert sha(EV/'train/run.json')==dev['training_record_sha256']==conf['training_record_sha256']
assert sha(EV/'development/run.json')==conf['development_record_sha256']
assert dev['selected_candidates']==conf['selected_candidates']=={'residual':[10,.5],'query':[10,.5]}
assert dev['qualified']=={'residual':True,'query':True} and not dev['residual_fallback']
all_counts={};tables={};classrows={}
for part,n in [('development',400),('confirmation',800)]:
 rec=stages[part]
 for name in ['predictions','paired_counts']:assert sha(EV/part/(name+'.npz'))==rec[name+'_sha256']
 with np.load(EV/part/'predictions.npz',allow_pickle=False) as z:cache={k:z[k] for k in z.files}
 ids=cache['shape_ids'].tolist();assert ids==manifest['splits'][part]['shape_ids'] and len(ids)==n
 with (assets/part/'partial_view_train_data.pkl').open('rb') as f:raw=pickle.load(f)
 gt=np.stack([np.concatenate([np.asarray(v['label']).ravel() for v in r['partial'].values()]) for r in raw]).astype(np.uint8)
 np.testing.assert_array_equal(gt,cache['gt']);assert gt.shape==(n,8192)
 with (assets/part/'full_shape_train_data.pkl').open('rb') as f:full=pickle.load(f)
 labels=manifest['labels']
 wrap=lambda r,v:{'shape_id':r['shape_id'],'semantic class':r['semantic class'],'affordance':r['affordance'],'data_info':v}
 presence,contradictions,details,audit=audit_annotations([wrap(r,r['full_shape']) for r in full],[wrap(r,v) for r in raw for v in r['partial'].values()],labels)
 negative=np.array([[is_negative(presence,contradictions,sid,c) for c in range(18)] for sid in ids]);np.testing.assert_array_equal(negative,cache['negative'])
 assert audit==read(EV/part/'label_audit.json')
 with np.load(EV/part/'paired_counts.npz',allow_pickle=False) as z:exported_counts={k:z[k] for k in z.files}
 current={};tables[part]={};classrows[part]={}
 for name,pred in cache.items():
  if name in ['shape_ids','gt','negative']:continue
  assert pred.shape==gt.shape and np.isin(pred,np.arange(19)).all()
  ct=[]
  for y,p in zip(gt,pred):
   cm=np.bincount(y.astype(np.int64)*19+p,minlength=361).reshape(19,19);tp=np.diag(cm)
   ct.append(np.stack([tp,cm.sum(0)-tp,cm.sum(1)-tp],axis=-1))
  ct=np.stack(ct);np.testing.assert_array_equal(ct,exported_counts[name]);current[name]=ct
  values=score(ct.sum(0));tables[part][name]=dict(zip(['miou_18','background_point_fpr','any_foreground_recall'],values.tolist()))
  for k,v in tables[part][name].items():close(v,rec['results'][name][k])
  with (EV/part/(name+'_per_action.csv')).open() as f:rows=list(csv.DictReader(f))
  classrows[part][name]=rows
  summed=ct.sum(0)
  for c,row in enumerate(rows):
   tp,fp,fn=summed[c]
   for k,v in [('tp',tp),('fp',fp),('fn',fn),('gt_points',tp+fn),('gt_objects',np.sum(ct[:,c,0]+ct[:,c,2]>0))]:assert int(row[k])==v
   union=tp+fp+fn;close(None if not union else float(tp/union),None if row['iou']=='' else float(row['iou']))
 all_counts[part]=current
# Recompute development selection independently.
rank=lambda row:(-row[1]['miou_18'],row[1]['background_point_fpr'],-row[1]['any_foreground_recall'],row[0][1],row[0][0])
for method in ['residual','query']:
 b=tables['development']['baseline'];candidates=[]
 for e in [2,5,10]:
  for offset in [0.,.1,.25,.5,.75,1.,1.5,2.]:
   r=tables['development'][f'{method}_e{e}_b{offset:g}']
   if r['miou_18']>b['miou_18'] and r['background_point_fpr']<b['background_point_fpr'] and r['any_foreground_recall']>=b['any_foreground_recall']-.02-1e-12:candidates.append(((e,offset),r))
 assert list(min(candidates,key=rank)[0])==dev['selected_candidates'][method]
ct=all_counts['confirmation'];query='query_e10_b0.5';control='residual_e10_b0.5'
pairs=[(name,query) for name in ['baseline',control,'e24_fixed']]+[('baseline','e24_fixed')]
rng=np.random.default_rng(20261203);boot={f'{b}_minus_{a}':[] for a,b in pairs}
for _ in range(2000):
 idx=rng.integers(0,800,800)
 values={name:score(ct[name][idx].sum(0)) for name in ['baseline','e24_fixed',control,query]}
 for a,b in pairs:boot[f'{b}_minus_{a}'].append(values[b]-values[a])
intervals={key:dict(zip(['miou_18_difference','background_point_fpr_difference','foreground_recall_difference'],np.quantile(v,[.025,.975],axis=0).T.tolist())) for key,v in boot.items()}
for a,b in pairs[:3]:
 for k,v in intervals[f'{b}_minus_{a}'].items():np.testing.assert_allclose(v,conf['paired_95_intervals_query_minus'][a][k],rtol=1e-10,atol=1e-10)
assert not conf['all_three_targets_vs_canonical'] and not conf['architectural_evidence_vs_matched_control'] and not conf['improvement_over_fixed_e24']
main_names=['baseline','e24_fixed',control,query]
main_table=[{'condition':name,**{k+'_percent':v*100 for k,v in tables['confirmation'][name].items()}} for name in main_names]
with (OUT/'E25_Confirmation_Verified_Table.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(main_table[0]));w.writeheader();w.writerows(main_table)
verification={'status':'verified_complete_E25_saved_T4_results','exports':exports,'earlier_exports_unchanged_subsets':True,
 'all_visible_sources_match_trusted_local_sources':True,'split_asset_and_training_weight_identities_verified':True,
 'six_fits_ten_epochs_each':True,'training_objects':1200,'development_objects':400,'confirmation_objects':800,
 'all_saved_gt_and_per_object_counts_recomputed':True,'both_development_locks_recomputed':True,'all_primary_paired_intervals_recomputed':True,
 'new_model_inference_or_fitting':False,'confirmation_table':main_table,'paired_95_intervals':intervals,
 'scope':'fresh to the adapter-study evaluation; official-training objects may have been seen by released backbone',
 'rare_class_caution':{r['action']:int(r['gt_objects']) for r in classrows['confirmation']['baseline'] if r['action']!='none' and int(r['gt_objects'])<10}}
dump(OUT/'E25_T4_Verification.json',verification)
report='''E25 — verified result and next decision (3 December 2026)

All three ZIPs are intact. The first two are unchanged subsets of the final
export, not independent runs. All six fits, training locks, exact source and
asset identities, development selections, saved labels, per-object TP/FP/FN,
class localization statistics and primary paired intervals were checked.
No new model inference, fitting or setting selection was performed here.

Confirmation: 800 adapter-study-fresh official-training objects, four views
per object. These may have been seen by the released OpenAD backbone.
Do not compare their absolute scores with the older 2,285-object official
validation scores as a model improvement.

Condition                    mIoU18 (%)    Background FPR (%)    FG recall (%)
'''
for r in main_table:report+=f"{r['condition']:<28} {r['miou_18_percent']:9.4f} {r['background_point_fpr_percent']:20.4f} {r['any_foreground_recall_percent']:18.4f}\n"
report+='''
Query minus fixed E24: mIoU -0.4581 pp, paired 95% interval [-0.8855,-0.0457].
Its background FPR change is -0.2125 pp, with interval [-0.5700,+0.1337].
Thus query mIoU is lower in this comparison; an FPR improvement over E24 is
not established. Query vs residual control mIoU is uncertain, while FPR is
higher: +0.3122 pp, interval [+0.1523,+0.4718]. Query vs canonical mIoU change
is only +0.0424 pp and its interval crosses zero. The query's recall allowance
passes but does not rescue either required directional comparison.

E24 has the highest mIoU point estimate on these 800 objects, but its own
mIoU difference versus canonical is uncertain here: +0.5005 pp, interval
[-0.2239,+1.2458]. Its FPR difference is supported: interval [-1.0837,-0.4446]
pp. This does not replace or invalidate the earlier, separate official
partial-view evaluation; the cohorts and uncertainty differ.

Both methods selected epoch 10 / offset 0.5 on development, without fallback.
Training was real and both small heads updated while the encoders stayed
frozen. This is a negative result for this small learned-query design under
this budget. It does not test or disprove full LM-AD's BERT/AQM architecture.

Diagnostics, not proven causes
- The matched residual control also trails fixed E24 in point-estimate mIoU.
  It uses the same 1,200 training objects and recipe but different seeds.
  This makes seed/optimization sensitivity a confound in comparing either
  newly fitted ensemble with E24. Query versus matched residual is the cleaner
  architectural comparison, and it provides no gain here.
- Query seed mIoUs range from 46.16% to 48.69%; background FPR ranges from
  24.87% to 34.86%. The corresponding residual seed outcomes also vary.
  These are descriptive, not confidence intervals or grounds to pick a seed.
- Confirmation contains zero positive lift objects and only 2 layable,
  3 pull and 4 pushable objects. The fixed 18-action denominator is preserved;
  this is limited evidence for those individual actions.
- The new head does not add explicit local coordinates or new backbone
  features. Its failure does not prove that representation quality is the
  bottleneck; a controlled geometry or representation test is needed.

Recommended next experiment
Keep E24 as the current reference. Before another elaborate architecture,
run a bounded training-stability ablation on the residual head: current
learning rate 1e-3 versus one prespecified smaller rate, 3e-4, with the same
three seeds, 1,200 training objects, loss, checkpoints and offset candidates.
Reuse the verified E25 residual checkpoints as the 1e-3 reference, with
the same training objects, seeds and checkpoint/offset candidates. Only the
three lower-rate fits need new training. Apply the same selection procedure
to both rates on the new development group.
Record fixed-probe training loss at initialization and after each epoch, not
only the mean online loss over changing parameters. Compare learning-rate
ensembles and all seed outcomes on a prespecified development group.
Freeze the winner before any new confirmation evaluation. E25 confirmation
has now been inspected; it cannot be reused as fresh confirmation for E26.
Report any reuse explicitly or reserve another group excluding all prior IDs.
This is a testable optimization hypothesis, not a promised improvement.

If training is stable but no gain appears, the next architectural test is
geometry-aware neighborhood refinement with a matched nonspatial control.
This would supply explicit neighborhood/relative-coordinate information to
the small head. Avoid plain label smoothing across thin affordance regions.
A full LM-AD/OpenAD-KD reproduction is a separate larger study requiring code,
checkpoint, training-permission and evaluation-compatibility verification.

For the final report, keep E25 as an informative negative ablation alongside
E24's positive primary partial-view result and the verified T4 cost benchmark.
Neither result guarantees a grade or an improvement on unseen geometry.
'''
(OUT/'E25_Results_and_Next_Decision.txt').write_text(report)
print(json.dumps({'status':verification['status'],'confirmation_table':main_table,'paired_intervals':intervals,'rare_class_caution':verification['rare_class_caution']},indent=2))
