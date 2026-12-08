"""Canonical class order and matched point metrics used in E20/E21."""
from pathlib import Path
import hashlib
import numpy as np

LABELS=['grasp','contain','lift','openable','layable','sittable','support','wrap_grasp','pourable','move','displaY','pushable','pull','listen','wear','press','cut','stab']
CHECKPOINT_SHA='cbcfe9ff70448d97a7047f1ade817645a9be29dd2782fba57776792a8210f2ae'

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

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


def intervals(base,adjusted):
 rng=np.random.default_rng(20261115);miou=[];fpr=[]
 for _ in range(2000):
  chosen=rng.integers(0,len(base),len(base))
  a=score(base[chosen].sum(0));b=score(adjusted[chosen].sum(0))
  miou.append(b['miou_18']-a['miou_18']);fpr.append(b['background_point_fpr']-a['background_point_fpr'])
 return {'miou_18_difference':np.quantile(miou,[.025,.975]).tolist(),'background_point_fpr_difference':np.quantile(fpr,[.025,.975]).tolist()}

