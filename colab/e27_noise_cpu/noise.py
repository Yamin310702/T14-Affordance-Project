"""Fixed point-aligned E27 Gaussian input augmentation."""
import hashlib
import numpy as np
CONDITIONS=('clean','noise_001','noise_002')
def perturb(xyz,sid,tag,sigma):
 if xyz.ndim!=3 or xyz.shape[1:]!=(2048,3) or len(xyz) not in (2,4):raise ValueError('Expected two/four 2048-point views')
 out=xyz.astype(np.float32).copy()
 for view in range(len(out)):
  seed=int(hashlib.sha256(f'E27-20261208|{tag}|{sid}|{view}'.encode()).hexdigest()[:16],16)
  out[view]+=np.asarray(np.random.default_rng(seed).normal(size=(2048,3))*sigma,dtype=np.float32)
 return out
