"""CUDA OpenAD E01/E02/E03/E04/E05 rerun adapters. Historical metrics are preserved, not overwritten."""
from __future__ import annotations
import argparse, csv, hashlib, json, random, sys, time, traceback
from pathlib import Path
import numpy as np

WORDS=['grab','accommodate','raise','unlock','rest','take a seat','bear','wrap','pour','reposition','demonstrate','push','drag','hear','clothe','thumb','slice','jab','none']

def main():
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 p.add_argument('--experiment',choices=['E01','E02','E03','E04','E05'],required=True)
 p.add_argument('--split',choices=['partial','full'],default='partial');p.add_argument('--batch-size',type=int,default=1)
 p.add_argument('--limit',type=int,default=0);p.add_argument('--device',choices=['cpu','cuda'],default='cuda');a=p.parse_args()
 out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
 meta={'experiment':a.experiment,'status':'loading','device':a.device,'split':a.split,'batch_size':a.batch_size,'limit':a.limit,
       'scope':'CUDA adaptation of historical diagnostics; E04 is a CUDA analogue of a Mac-only check',
       'metric':'global point IoU averaged over all 19 classes including none, denominator epsilon 1e-6',
       'precision':'float32, no AMP/TF32','historical_limit':'E01 exact original source/seed provenance not fully recorded; do not demand bitwise equality.'}
 path=out/'run.json'
 def save():path.write_text(json.dumps(meta,indent=2)+'\n')
 save()
 try:
  import torch
  from torch.utils.data import DataLoader, Subset
  sys.path.insert(0,str(a.repo.resolve()))
  from dataset import AffordNetDataset
  from models.openad_pn2 import OpenAD_PN2,cls_encoder
  if a.device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested; unavailable. No CPU fallback.')
  torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
  torch.backends.cudnn.benchmark=False
  device=torch.device(a.device);cls_encoder.clip_model.to(device).float();cls_encoder.device=device;cls_encoder.eval()
  random.seed(1);np.random.seed(1);torch.manual_seed(1)
  ckpt=a.repo/'checkpoints'/('best_model_openad_pn2_partial.t7' if a.split=='partial' else 'best_model_openad_pn2_estimation.t7')
  model=OpenAD_PN2({},19).to(device).eval();model.load_state_dict(torch.load(ckpt,map_location=device),strict=True)
  ds=AffordNetDataset(str(a.repo/'data'),'val',partial=a.split=='partial')
  single=a.experiment in ['E02','E03','E04']
  indices=[452] if single else list(range(len(ds)))
  if a.limit:indices=indices[:a.limit]
  if single:
   sample=ds[452]
   if str(sample[3])!='edb8e199485be4e968747a7f12307bdb' or int((np.asarray(sample[2])==8).sum())!=563:
    raise ValueError('Sample 452 does not match the archived Vase/563-point case. Check dataset identity.')
  loader=DataLoader(Subset(ds,indices),batch_size=a.batch_size,shuffle=False,num_workers=0)
  meta.update(checkpoint_sha256=hashlib.sha256(ckpt.read_bytes()).hexdigest(),evaluated_views=len(indices),torch=torch.__version__,
              gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None,status='running')
  save();cm=np.zeros((19,19),np.int64);regions=[];sample_ids=[];total=0
  if a.device=='cuda':torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats()
  started=time.perf_counter()
  with torch.inference_mode():
   for batch in loader:
    xyz,_,gt,sids,cats=batch;x=xyz.float().permute(0,2,1).to(device)
    pred_probs=model(x,WORDS).permute(0,2,1).exp().cpu().numpy();labels=gt.numpy().reshape(pred_probs.shape[:2]).astype(np.int64)
    if not np.isfinite(pred_probs).all():raise ValueError('Nonfinite prediction.')
    pred=pred_probs.argmax(-1);cm+=np.bincount((labels*19+pred).reshape(-1),minlength=361).reshape(19,19)
    for b,sid in enumerate(sids):
     sample_ids.append(str(sid))
     for ci in np.unique(labels[b]):
      mask=labels[b]==ci;yp=pred[b][mask];pp=pred_probs[b][mask]
      regions.append({'shape_id':str(sid),'category':str(cats[b]),'class':WORDS[ci],'gt_points':int(mask.sum()),
                      'correct_points':int((yp==ci).sum()),'none_points':int((yp==18).sum()),
                      'mean_target_score':float(pp[:,ci].mean()),'mean_none_score':float(pp[:,18].mean())})
     if single:np.savez_compressed(out/'prediction.npz',xyz=xyz[b].numpy(),labels=labels[b],probabilities=pred_probs[b])
    total+=len(sids)
    if total%100==0:print(f'{a.experiment} {a.split}: {total}/{len(indices)}',flush=True)
  if a.device=='cuda':torch.cuda.synchronize()
  elapsed=time.perf_counter()-started;tp=cm.diagonal();union=cm.sum(0)+cm.sum(1)-tp
  iou=tp/(union.astype(np.float32)+1e-6)
  np.save(out/'confusion.npy',cm)
  with (out/'sample_regions.csv').open('w',newline='') as f:
   w=csv.DictWriter(f,fieldnames=list(regions[0]));w.writeheader();w.writerows(regions)
  meta.update(status='complete',elapsed_seconds=elapsed,miou_19=float(iou.mean()),point_accuracy=float(tp.sum()/cm.sum()),
              mean_class_accuracy=float(np.mean(tp/(cm.sum(1).astype(np.float32)+1e-6))),
              per_class_iou=dict(zip(WORDS,map(float,iou))),sample_ids=sample_ids,
              cuda_peak_allocated_bytes=int(torch.cuda.max_memory_allocated()) if a.device=='cuda' else None,
              timing_note='Wall time includes input processing, inference and CPU metric/diagnostic collection. Not matched to historical one-forward timing.')
 except Exception:
  meta.update(status='failed',error=traceback.format_exc());save();raise
 save();print(json.dumps({k:meta[k] for k in ['status','experiment','device','split','miou_19','elapsed_seconds']},indent=2))
if __name__=='__main__':main()
