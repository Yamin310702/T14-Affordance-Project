"""Deterministic point-preserving synthetic stress; no GT-based selection."""
import hashlib
import numpy as np
CONDITIONS=('clean','noise_001','noise_002','drop_25','drop_50')
def seed(sid,view,family):
 return int(hashlib.sha256(f'E26-20261208|{sid}|{view}|{family}'.encode()).hexdigest()[:16],16)
def corrupt(xyz,gt,sid,condition):
 if condition not in CONDITIONS:raise ValueError('Unknown condition')
 if xyz.shape!=(4,2048,3) or gt.shape!=(4,2048):raise ValueError('Expected four original partial views')
 keep={'drop_25':1536,'drop_50':1024}.get(condition,2048)
 xx=[];yy=[];indices=[]
 for view in range(4):
  if condition.startswith('drop'):
   rng=np.random.default_rng(seed(sid,view,'drop'));idx=np.sort(rng.permutation(2048)[:keep])
  else:idx=np.arange(2048)
  x=xyz[view,idx].copy()
  if condition.startswith('noise'):
   rng=np.random.default_rng(seed(sid,view,'noise'));sigma=.01 if condition=='noise_001' else .02
   x=x+np.asarray(rng.normal(size=x.shape)*sigma,dtype=np.float32)
  xx.append(x);yy.append(gt[view,idx]);indices.append(idx)
 return np.stack(xx).astype(np.float32),np.stack(yy).astype(np.uint8),np.stack(indices).astype(np.uint16)
def restrict(pred,indices):
 return np.take_along_axis(pred,indices.astype(np.int64),axis=-1)
