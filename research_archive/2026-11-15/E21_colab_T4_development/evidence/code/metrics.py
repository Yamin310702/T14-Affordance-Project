"""E20: development-only selection and locked confirmation of a background margin."""
from pathlib import Path
import argparse,csv,hashlib,json,os,sys,time,traceback
import numpy as np
from audit_labels import audit_annotations,is_negative
from e19_geometry import point_features

LABELS=['grasp','contain','lift','openable','layable','sittable','support','wrap_grasp','pourable','move','displaY','pushable','pull','listen','wear','press','cut','stab']
GRID=[0,0.025,0.05,0.1,0.2,0.3,0.5,0.75,1,1.5,2]
CHECKPOINT_SHA='cbcfe9ff70448d97a7047f1ade817645a9be29dd2782fba57776792a8210f2ae'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def predict(margin,foreground,b):
 return np.where(margin>=b,foreground,18).astype(np.int64)

def counts(gt,pred):
 cm=np.bincount(gt.astype(np.int64)*19+pred,minlength=361).reshape(19,19)
 tp=np.diag(cm)
 return np.stack([tp,cm.sum(0)-tp,cm.sum(1)-tp],axis=-1)

def score(total):
 union=total.sum(-1)
 iou=np.divide(total[:,0],union,out=np.full(19,np.nan),where=union>0)
 none_gt=total[18,0]+total[18,2]
 fg_gt=(total[:18,0]+total[:18,2]).sum()
 return {'miou_18':float(np.nanmean(iou[:18])),'miou_19':float(np.nanmean(iou)),
         'background_point_fpr':float(total[18,2]/none_gt),
         'any_foreground_recall':float(1-total[18,1]/fg_gt),
         'defined_actions':int(np.isfinite(iou[:18]).sum())}

def evaluate(cache,b):
 object_counts=[];alarm=[];fractions=[]
 for oi,(start,end) in enumerate(zip(cache['offsets'][:-1],cache['offsets'][1:])):
  gt=cache['gt'][start:end];pr=predict(cache['margin'][start:end],cache['foreground'][start:end],b)
  object_counts.append(counts(gt,pr))
  pred_counts=np.bincount(pr,minlength=19)[:18]
  alarm.append(pred_counts>0);fractions.append(pred_counts/len(pr))
 ct=np.stack(object_counts);eligible=cache['negative'];alarm=np.stack(alarm);fractions=np.stack(fractions)
 means=[];pointmeans=[];per_action=[]
 for ci,label in enumerate(LABELS):
  mask=eligible[:,ci]
  ar=float(alarm[mask,ci].mean()) if mask.any() else None
  fr=float(fractions[mask,ci].mean()) if mask.any() else None
  per_action.append({'action':label,'negative_objects':int(mask.sum()),'any_alarm_rate':ar,'mean_false_positive_point_fraction':fr})
  if ar is not None:means.append(ar);pointmeans.append(fr)
 result=score(ct.sum(0));result.update(b=float(b),macro_negative_object_any_alarm=float(np.mean(means)),macro_negative_object_fp_fraction=float(np.mean(pointmeans)),per_action_negative=per_action)
 return ct,result,alarm,fractions

def select_setting(table):
 baseline=table[0]
 if baseline['b']!=0:raise ValueError('First grid candidate must be the baseline.')
 feasible=[r for r in table[1:] if r['miou_18']>baseline['miou_18']+1e-12 and r['background_point_fpr']<baseline['background_point_fpr']-1e-12]
 return min(feasible,key=lambda r:(-r['miou_18'],r['b']))['b'] if feasible else 0.0

def intervals(base,adjusted):
 rng=np.random.default_rng(20261115);miou=[];fpr=[]
 for _ in range(2000):
  chosen=rng.integers(0,len(base),len(base))
  a=score(base[chosen].sum(0));b=score(adjusted[chosen].sum(0))
  miou.append(b['miou_18']-a['miou_18']);fpr.append(b['background_point_fpr']-a['background_point_fpr'])
 return {'miou_18_difference':np.quantile(miou,[.025,.975]).tolist(),'background_point_fpr_difference':np.quantile(fpr,[.025,.975]).tolist()}

def write_csv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
