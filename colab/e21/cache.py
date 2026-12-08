"""Unchanged E20 canonical inference path; E21 decisions happen after caching."""
from metrics import *

def main():
 p=argparse.ArgumentParser();p.add_argument('--subset-root',type=Path,required=True);p.add_argument('--repo',type=Path,required=True);p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--phase',choices=['fit','selection','confirmation'],required=True);p.add_argument('--max-objects',type=int,default=0);p.add_argument('--device',choices=['cpu','cuda'],required=True);p.add_argument('--output',type=Path,required=True);a=p.parse_args()
 if a.max_objects<0:p.error('max-objects must be nonnegative.')
 if a.device=='cpu' and not a.max_objects:p.error('CPU is allowed only for an explicit smoke check.')
 a.output.mkdir(parents=True,exist_ok=False)
 meta={'experiment':'E21_cache','status':'preflight','phase':a.phase,'device':a.device,'max_objects':a.max_objects,'protocol_sha256':sha(Path(__file__).with_name('PROTOCOL.md')),'runner_sha256':sha(__file__),'geometry_sha256':sha(Path(__file__).with_name('e19_geometry.py')),'audit_sha256':sha(Path(__file__).with_name('audit_labels.py')),'checkpoint_sha256':sha(a.checkpoint),'subset_manifest_sha256':sha(a.subset_root/'subset_manifest.json'),'scope':'training-only calibration/confirmation; selected objects can belong to checkpoint training, not unseen-object validation'}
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
  if a.max_objects:ids=ids[:a.max_objects]
  (a.output/'label_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
  if details:write_csv(a.output/'annotation_conflicts.csv',details)
  with torch.inference_mode():text=cls_encoder(LABELS+['none'])
  offsets=[0];margins=[];foreground=[];groundtruth=[];negatives=[];started=time.monotonic()
  meta.update(status='running',objects=len(ids),views=sum(len(groups[sid]) for sid in ids));save()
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
  meta.update(status='complete',cache_sha256=sha(a.output/'cached_margins.npz'),smoke_only=bool(a.max_objects));save()
 except Exception:
  meta.update(status='failed',error=traceback.format_exc());save();raise
if __name__=='__main__':main()
