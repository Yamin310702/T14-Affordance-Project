"""CPU-only verification from archived per-object counts. No model inputs needed."""
from pathlib import Path
import hashlib,json
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def read(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def score(ct):
 tp,fp,fn=ct.T;u=tp[:18]+fp[:18]+fn[:18]
 return np.array([np.divide(tp[:18],u,out=np.zeros(18),where=u>0).mean(),fn[18]/(tp[18]+fn[18]),1-fp[18]/(tp[:18]+fn[:18]).sum()])
def check(actual,expected):np.testing.assert_allclose(actual,expected,atol=1e-12,rtol=0)
checks=0
for split in ['partial','full']:
 p=ROOT/f'research_archive/2026-11-15/E19_colab_T4_labelaudit_v2/evidence/results/{split}';d=read(p/'run.json')
 with np.load(p/'object_counts.npz',allow_pickle=False) as z:
  for i,name in enumerate(d['conditions']):check(score(z['counts'][:,i].sum(0))[0],d['macro_iou_18'][name]);checks+=1
 p=ROOT/f'research_archive/2026-11-21/E24_official_T4/evidence/{split}';d=read(p/'run.json');assert sha(p/'paired_counts.npz')==d['paired_counts_sha256']
 with np.load(p/'paired_counts.npz',allow_pickle=False) as z:
  for name,v in d['results'].items():check(score(z[name].sum(0)),[v[k] for k in ['miou_18','background_point_fpr','any_foreground_recall']]);checks+=1
  # Recompute the exact E24 bootstrap with all views grouped by object.
  a=z['baseline'];b=z['e24_epoch10_offset0.5'];rng=np.random.default_rng(20261117);delta=[]
  for _ in range(2000):
   ids=rng.integers(0,len(a),len(a));delta.append(score(b[ids].sum(0))-score(a[ids].sum(0)))
  ci=np.quantile(delta,[.025,.975],axis=0).T
  for key,row in zip(['miou_18_difference','background_point_fpr_difference','foreground_recall_difference'],ci):check(row,d['paired_95_intervals'][key])
for exp,folder in [(27,'E27_noise_T4'),(28,'E28_background_T4')]:
 p=ROOT/f'research_archive/2026-12-09/{folder}/evidence/development';d=read(p/'run.json');assert d['status']=='complete'
 for cond,table in d['results'].items():
  assert sha(p/cond/'paired_counts.npz')==d['evidence'][cond]['paired_counts_sha256']
  with np.load(p/cond/'paired_counts.npz',allow_pickle=False) as z:
   for name,v in table.items():check(score(z[name].sum(0)),[v[k] for k in ['miou_18','background_point_fpr','any_foreground_recall']]);checks+=1
 assert not any(d['qualified'].values())
print(f'PASS: {checks} core result rows, E24 exact paired intervals, E27/E28 negative qualification records. No inference/training.')
