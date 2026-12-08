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

def main():
 p=argparse.ArgumentParser();p.add_argument('--subset-root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--phase',choices=['calibration','confirmation'],required=True);p.add_argument('--locked-setting',type=Path);p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.phase=='confirmation' and not a.locked_setting:p.error('Confirmation requires --locked-setting from calibration.')
 a.output.mkdir(parents=True,exist_ok=False)
 meta={'experiment':'E20_background_margin','status':'preflight','phase':a.phase,'device':a.device,'grid':GRID,'protocol_sha256':sha(Path(__file__).with_name('PROTOCOL.md')),'runner_sha256':sha(__file__),'geometry_sha256':sha(Path(__file__).with_name('e19_geometry.py')),'audit_sha256':sha(Path(__file__).with_name('audit_labels.py')),'checkpoint_sha256':sha(a.checkpoint),'subset_manifest_sha256':sha(a.subset_root/'subset_manifest.json'),'scope':'training-only calibration/confirmation; selected objects can belong to checkpoint training, not unseen-object validation'}
 def save(): (a.output/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
 save()
 try:
  if meta['checkpoint_sha256']!=CHECKPOINT_SHA:raise ValueError('Unexpected partial checkpoint identity.')
  subset_manifest=json.loads((a.subset_root/'subset_manifest.json').read_text())
  for relative,identity in subset_manifest['splits'][a.phase]['files'].items():
   path=a.subset_root/relative
   if path.stat().st_size!=identity['bytes'] or sha(path)!=identity['sha256']:raise ValueError('Subset hash mismatch: '+relative)
  import torch
  if a.device=='cuda' and (not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0)):raise RuntimeError('A real T4 is required; no CPU fallback.')
  torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
  meta.update(torch_version=torch.__version__,gpu_name=torch.cuda.get_device_name(0) if a.device=='cuda' else None)
  lock=None
  if a.phase=='confirmation':
   lock=json.loads(a.locked_setting.read_text())
   if lock['status']!='complete' or lock['phase']!='calibration':raise ValueError('Calibration setting is incomplete.')
   for key in ['device','torch_version','protocol_sha256','runner_sha256','geometry_sha256','audit_sha256','checkpoint_sha256','subset_manifest_sha256']:
    if lock[key]!=meta[key]:raise ValueError('Calibration/confirmation mismatch: '+key)
   meta['locked_setting_sha256']=sha(a.locked_setting)
  sys.path.insert(0,str(a.repo))
  from dataset import AffordNetDataset
  from models.openad_pn2 import OpenAD_PN2,cls_encoder
  device=torch.device(a.device);torch.manual_seed(1);np.random.seed(1)
  cls_encoder.clip_model.to(device).float();cls_encoder.device=device;cls_encoder.eval()
  model=OpenAD_PN2({},19).to(device).eval();model.load_state_dict(torch.load(a.checkpoint,map_location=device,weights_only=True),strict=True)
  for parameter in model.parameters():parameter.requires_grad_(False)
  data_root=a.subset_root/a.phase/'data'
  partial=AffordNetDataset(str(data_root),'train',partial=True);full=AffordNetDataset(str(data_root),'train',partial=False)
  presence,conflicts,details,audit=audit_annotations(full.all_data,partial.all_data,LABELS)
  groups={}
  for i,row in enumerate(partial.all_data):groups.setdefault(str(row['shape_id']),[]).append(i)
  ids=sorted(groups)
  if ids!=subset_manifest['splits'][a.phase]['shape_ids']:raise ValueError('Selected object manifest changed.')
  (a.output/'label_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
  if details:write_csv(a.output/'annotation_conflicts.csv',details)
  with torch.inference_mode():text=cls_encoder(LABELS+['none'])
  offsets=[0];margins=[];foreground=[];groundtruth=[];negatives=[];started=time.monotonic()
  meta.update(status='running',objects=len(ids),views=len(partial));save()
  for oi,sid in enumerate(ids,1):
   samples=[partial[i] for i in groups[sid]]
   xyz=np.stack([r[0] for r in samples]).astype(np.float32);gt=np.stack([r[2].reshape(-1) for r in samples]).astype(np.uint8).ravel()
   seed=(1+int(hashlib.sha256(sid.encode()).hexdigest()[:8],16))%(2**31);torch.manual_seed(seed)
   if a.device=='cuda':torch.cuda.manual_seed_all(seed)
   with torch.inference_mode():
    feat=point_features(model,torch.from_numpy(xyz).permute(0,2,1).to(device));den=torch.norm(feat,dim=2,keepdim=True)@torch.norm(text,dim=0,keepdim=True)
    logits=model.logit_scale*(feat@text)/den
    fg_value,fg=logits[...,:18].max(-1);margin=(fg_value-logits[...,18]).cpu().numpy().ravel()
    fg=fg.cpu().numpy().ravel().astype(np.uint8);native=logits.argmax(-1).cpu().numpy().ravel()
   if not np.isfinite(margin).all():raise ValueError('Nonfinite margin.')
   if not np.array_equal(predict(margin,fg,0),native):raise ValueError('b=0 differs from baseline argmax.')
   margins.append(margin);foreground.append(fg);groundtruth.append(gt);offsets.append(offsets[-1]+len(gt))
   negatives.append([is_negative(presence,conflicts,sid,ci) for ci in range(18)])
   if oi==1 or oi%25==0 or oi==len(ids):print(f'{a.phase}: {oi}/{len(ids)} objects; {time.monotonic()-started:.1f}s',flush=True)
  cache={'margin':np.concatenate(margins),'foreground':np.concatenate(foreground),'gt':np.concatenate(groundtruth),'offsets':np.asarray(offsets),'negative':np.asarray(negatives),'shape_ids':np.asarray(ids)}
  np.savez_compressed(a.output/'cached_margins.npz',**cache)
  candidates=GRID if a.phase=='calibration' else [0,float(lock['selected_b'])]
  table=[];all_counts=[];all_alarms=[];all_fractions=[]
  for b in candidates:
   ct,result,alarms,fractions=evaluate(cache,b);all_counts.append(ct);table.append(result);all_alarms.append(alarms);all_fractions.append(fractions)
   if not np.array_equal((all_counts[0][...,0]+all_counts[0][...,2]),ct[...,0]+ct[...,2]):raise ValueError('Ground-truth count mismatch.')
   if np.any(alarms>all_alarms[0]) or np.any(fractions>all_fractions[0]+1e-15):raise ValueError('A conservative bias added an alarm: implementation error.')
   print(f'b={b:g}: mIoU18={100*result["miou_18"]:.3f}% background FPR={100*result["background_point_fpr"]:.3f}%',flush=True)
  scalar_rows=[{k:v for k,v in row.items() if k!='per_action_negative'} for row in table]
  write_csv(a.output/'candidate_results.csv',scalar_rows)
  selected=select_setting(table) if a.phase=='calibration' else float(lock['selected_b'])
  selected_index=candidates.index(selected);baseline=table[0];adjusted=table[selected_index]
  meta.update(status='complete',selected_b=selected,baseline=baseline,adjusted=adjusted,evaluation_seconds=time.monotonic()-started,
              joint_point_estimate_gain=bool(adjusted['miou_18']>baseline['miou_18'] and adjusted['background_point_fpr']<baseline['background_point_fpr']),alarm_monotonicity_verified=True)
  np.savez_compressed(a.output/'paired_counts.npz',baseline=all_counts[0],adjusted=all_counts[selected_index],shape_ids=np.asarray(ids))
  if a.phase=='confirmation':
   ci=intervals(all_counts[0],all_counts[selected_index]);meta['paired_95_intervals']=ci
   meta['joint_interval_criterion_met']=bool(ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
  save();print(json.dumps({k:meta[k] for k in ['status','phase','selected_b','joint_point_estimate_gain']},indent=2),flush=True)
 except Exception:
  meta.update(status='failed',error=traceback.format_exc());save();raise
if __name__=='__main__':main()
