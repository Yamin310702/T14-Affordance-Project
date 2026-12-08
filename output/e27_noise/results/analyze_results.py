"""Verify submitted E27 snapshots, hashes, counts, metrics and selection."""
import sys,json,hashlib,csv,shutil,itertools
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'colab/e27_noise'))
import run_e27 as r
OUT=Path(__file__).resolve().parent
SOURCE=Path('/Users/yaminmyataung/Downloads')
NAMES=['145506-000541','150245-853339','150512-672621']
paths=[SOURCE/('T14-E27-noise-20261208-132104-evidence-'+n) for n in NAMES]
p=paths[-1]
def read(path):return json.loads(path.read_text())
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
checks={}
checks['successive_snapshots_same_training']=len({sha(q/'train/run.json') for q in paths})==1
checks['last_two_same_development']=sha(paths[-2]/'development/run.json')==sha(p/'development/run.json')
t=read(p/'train/run.json');d=read(p/'development/run.json');sm=read(p/'smoke/run.json')
assert all(x['status']=='complete' for x in [t,d,sm])
assert t['identity']==d['identity']==sm['identity']
assert d['training_record_sha256']==sha(p/'train/run.json')
assert t['smoke_record_sha256']==sha(p/'smoke/run.json')
assert t['training_runs']==6 and len(t['checkpoints'])==18 and len(t['epochs'])==30 and t['object_updates']==72000
assert {(x['seed'],x['additional_epoch']) for x in t['epochs']}==set(itertools.product(r.SEEDS,range(1,11)))
for info in t['checkpoints'].values():assert sha(p/'train'/info['name'])==info['sha256']
for field in ['helpers','e27_helpers']:
 for name,h in d['identity'][field].items():assert sha(p/'code'/name)==h,(field,name)
for name,h in d['identity']['e27_helpers'].items():assert sha(r.path(name))==h,('local source',name)
checks['helper_and_checkpoint_hashes']=True
m=read(p/'split_manifest.json');assert sha(p/'split_manifest.json')==d['identity']['manifest']
assert sha(p/'reservation.json')==m['reservation_sha256']
assert sha(ROOT/'output/e27_noise/T14-E27-noise-assets/split_manifest.json')==sha(p/'split_manifest.json')
checks['reserved_splits_unchanged']=True
rows=[];failures={};noise_pass_counts={}
for cond,ev in d['evidence'].items():
 for name in ['predictions','paired_counts']:assert sha(p/'development'/cond/(name+'.npz'))==ev[name+'_sha256']
 with np.load(p/'development'/cond/'predictions.npz',allow_pickle=False) as pred,np.load(p/'development'/cond/'paired_counts.npz',allow_pickle=False) as stored:
  ids=pred['shape_ids'].tolist();assert ids==m['splits']['development']['shape_ids']==stored['shape_ids'].tolist()
  gt=pred['gt'];assert gt.shape==(400,8192) and gt.max()<19
  neg=pred['negative'];assert neg.shape==(400,18)
  for ci in range(18):assert not np.any((gt==ci).any(1)&neg[:,ci])
  for name,tab in d['results'][cond].items():
   pp=pred[name];assert pp.shape==gt.shape and pp.max()<19
   cms=np.stack([np.bincount(y.astype(np.int64)*19+z,minlength=361).reshape(19,19) for y,z in zip(gt,pp)])
   tp=np.diagonal(cms,axis1=1,axis2=2);ct=np.stack([tp,cms.sum(1)-tp,cms.sum(2)-tp],axis=-1)
   np.testing.assert_array_equal(ct,stored[name])
   scores=r.fixed_score(ct.sum(0));keys=['miou_18','background_point_fpr','any_foreground_recall']
   np.testing.assert_allclose(scores,[tab[k] for k in keys],atol=1e-14,rtol=0)
   rows.append({'condition':cond,'candidate':name,**{k:float(v) for k,v in zip(keys,scores)}})
checks['all_150_prediction_tables_counts_and_core_metrics']=True
chosen,qualified=r.select(d['results']);assert chosen==d['selected_candidates'] and qualified==d['qualified']
checks['predeclared_selection_recomputed']=True
for e,b in itertools.product(r.EPOCHS,r.OFFSETS):
 name=r.key('noise_aug',e,b);why=[]
 for cond,tab in d['results'].items():
  z=tab[name];old=tab['e24_fixed'];base=tab['baseline']
  if z['miou_18']<old['miou_18']:why.append(cond+':mIoU_below_E24')
  if z['background_point_fpr']>old['background_point_fpr']:why.append(cond+':FPR_above_E24')
  if z['any_foreground_recall']<base['any_foreground_recall']-.02-1e-12:why.append(cond+':recall_guard_failed')
 failures[name]=why
checks['confirmation_absent']=not (p/'confirmation').exists()
for k,v in checks.items():assert v,k
with (OUT/'E27_Development_Verified_Table.csv').open('w') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
record={'checks':checks,'hardware':d['identity']['gpu'],'training_runs':6,'additional_epochs_per_fit':10,'checkpoints':18,'objects_development':400,'qualified':qualified,'selected_candidates':chosen,'noise_candidate_failures':failures,'feature_extraction_seconds':t['feature_extraction_seconds'],'head_update_seconds':sum(sum(x['head_update_seconds'].values()) for x in t['epochs']),'confirmation':'not run: no qualifying noise-augmented candidate','interpretation':'development-stage negative result; no confirmed robustness improvement'}
(OUT/'E27_T4_Verification.json').write_text(json.dumps(record,indent=2)+'\n')
# Diagnostic example chosen by maximum mean noisy mIoU; not an accepted method.
configs=list(itertools.product(r.EPOCHS,r.OFFSETS))
best=min(configs,key=lambda c:r.rank(d['results'],'noise_aug',c));name=r.key('noise_aug',*best)
print('Best mean-noisy-mIoU diagnostic candidate:',name)
for cond,tab in d['results'].items():
 print(cond)
 for n in ['baseline','e24_fixed',name]:print(n,[round(tab[n][k]*100,4) for k in ['miou_18','background_point_fpr','any_foreground_recall']])
print('Failures:',failures[name]);print(json.dumps({k:v for k,v in record.items() if k!='noise_candidate_failures'},indent=2))
archive=ROOT/'research_archive/2026-12-09/E27_noise_T4'
archive.mkdir(parents=True,exist_ok=True)
if not (archive/'evidence').exists():shutil.copytree(p,archive/'evidence')
