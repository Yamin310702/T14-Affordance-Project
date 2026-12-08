"""Fixed-model T4 robustness check. No training or tuning."""
import argparse,hashlib,json,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in HERE.parents if (p/'colab/e22/run_e22.py').is_file()),None)
if ROOT:sys.path[:0]=[str(ROOT/'colab/e24/recall/official_validation'),str(ROOT/'colab/e24/recall'),str(ROOT/'colab/e22')]
import run_official as original
from adapter import logits,ResidualAdapter
from e19_geometry import point_features
from run_recall import decision
from corruptions import CONDITIONS,corrupt,restrict
ref=original.ref

def digest(a):return hashlib.sha256(np.ascontiguousarray(a,dtype=np.uint8).tobytes()).hexdigest()
def score(ct):
 tp,fp,fn=ct.T;u=tp[:18]+fp[:18]+fn[:18]
 bg=tp[18]+fn[18];fg=(tp[:18]+fn[:18]).sum()
 if bg==0 or fg==0:raise ValueError('No foreground/background support')
 return np.array([np.divide(tp[:18],u,out=np.zeros(18),where=u>0).mean(),fn[18]/bg,1-fp[18]/fg])
def counts(gt,pred):
 rows=[]
 for y,p in zip(gt,pred):
  cm=np.bincount(y.ravel().astype(np.int64)*19+p.ravel(),minlength=361).reshape(19,19);tp=np.diag(cm)
  rows.append(np.stack([tp,cm.sum(0)-tp,cm.sum(1)-tp],axis=-1))
 return np.stack(rows)
def statistics(ct):
 keys=('miou_18','background_point_fpr','foreground_recall')
 values={name:score(row.sum(0)) for name,row in ct.items()}
 changes={'e24_minus_baseline':values['e24']-values['baseline'],
          'baseline_degradation':values['baseline']-values['clean_baseline'],
          'e24_degradation':values['e24']-values['clean_e24']}
 changes['degradation_difference']=changes['e24_degradation']-changes['baseline_degradation']
 rng=np.random.default_rng(20261208);draws={key:[] for key in changes}
 for _ in range(2000):
  idx=rng.integers(0,len(ct['baseline']),len(ct['baseline']));s={name:score(row[idx].sum(0)) for name,row in ct.items()}
  draws['e24_minus_baseline'].append(s['e24']-s['baseline'])
  draws['baseline_degradation'].append(s['baseline']-s['clean_baseline'])
  draws['e24_degradation'].append(s['e24']-s['clean_e24'])
  draws['degradation_difference'].append((s['e24']-s['clean_e24'])-(s['baseline']-s['clean_baseline']))
 return {'scores':{name:dict(zip(keys,row.tolist())) for name,row in values.items()},
         'changes':{name:dict(zip(keys,row.tolist())) for name,row in changes.items()},
         'paired_95_intervals':{name:dict(zip(keys,np.quantile(rows,[.025,.975],axis=0).T.tolist())) for name,rows in draws.items()}}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 for k in ('assets','repo','output'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--smoke',action='store_true');p.add_argument('--device',choices=('cpu','cuda'),default='cuda');a=p.parse_args()
 if a.device=='cpu' and not a.smoke:p.error('CPU is engineering smoke only')
 a.output.mkdir(parents=True,exist_ok=False)
 record={'experiment':'E26_synthetic_robustness','status':'started','smoke_only':a.smoke,'device':a.device,
         'source_sha256':{n:original.sha(HERE/n) for n in ('run_robustness.py','corruptions.py','ROBUSTNESS_PROTOCOL.txt','robustness_reference.json')}}
 try:
  lock,provenance=original.verify(a);record['lock']=provenance
  if not a.smoke:
   sm=ref.read_json(a.output.parent/'smoke/run.json')
   if sm['status']!='complete' or not sm['smoke_only'] or sm['device']!='cuda' or sm['source_sha256']!=record['source_sha256'] or sm['lock']!=provenance:raise ValueError('Matching successful real-T4 smoke required')
  torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
  device=torch.device(a.device);model,text,_,_=ref.setup_model(a.repo,a.assets/'checkpoints/best_model_openad_pn2_partial.t7',device)
  members=[]
  for seed in original.SEEDS:
   member=ResidualAdapter().to(device).eval().requires_grad_(False)
   member.load_state_dict(torch.load(lock/'lock/train'/f'e22_style_{seed}_10.pt',map_location=device,weights_only=True),strict=True);members.append(member)
  from dataset import AffordNetDataset
  ds=AffordNetDataset(str(a.assets/'data'),'val',partial=True);groups={}
  for i,row in enumerate(ds.all_data):groups.setdefault(str(row['shape_id']),[]).append(i)
  n=2 if a.smoke else 400;reference=ref.read_json(HERE/'robustness_reference.json');ids=sorted(groups)[:n]
  if ids!=reference['shape_ids'][:n] or any(len(groups[sid])!=4 for sid in ids):raise ValueError('Object/view identities differ')
  if len(groups)!=2285:raise ValueError('Unexpected validation population')
  def forward(xyz,sid):
   seed=(1+int(hashlib.sha256(sid.encode()).hexdigest()[:8],16))%(2**31)
   torch.manual_seed(seed)
   if a.device=='cuda':torch.cuda.manual_seed_all(seed)
   f=point_features(model,torch.from_numpy(xyz).permute(0,2,1).to(device))
   b=logits(f,text,model.logit_scale);s=torch.stack([logits(h(f),text,model.logit_scale) for h in members]).mean(0)
   if not torch.isfinite(b).all() or not torch.isfinite(s).all():raise ValueError('Nonfinite model scores')
   return b.argmax(-1).cpu().numpy().astype(np.uint8),decision(s,.5).cpu().numpy().astype(np.uint8)
  collected={c:{name:[] for name in ('gt','indices','baseline','e24','clean_baseline','clean_e24')} for c in CONDITIONS}
  started=time.monotonic()
  with torch.inference_mode():
   for oi,sid in enumerate(ids,1):
    samples=[ds[i] for i in groups[sid]];xyz=np.stack([r[0] for r in samples]).astype(np.float32);gt=np.stack([r[2].ravel() for r in samples]).astype(np.uint8)
    base,ours=forward(xyz,sid)
    for condition in CONDITIONS:
     x,y,indices=corrupt(xyz,gt,sid,condition)
     b,e=(base,ours) if condition=='clean' else forward(x,sid)
     values={'gt':y,'indices':indices,'baseline':b,'e24':e,'clean_baseline':restrict(base,indices),'clean_e24':restrict(ours,indices)}
     for key,value in values.items():collected[condition][key].append(value)
    if oi==1 or oi%25==0 or oi==n:print(f'{oi}/{n} objects, all five conditions; {time.monotonic()-started:.1f}s',flush=True)
  clean={k:np.stack(v) for k,v in collected['clean'].items()};match={k:digest(clean[k])==reference['prefixes'][str(n)][k+'_sha256'] for k in ('gt','baseline','e24')}
  if not all(match.values()) and a.device=='cuda':raise ValueError('Clean official-prediction parity failed. Preserve evidence and diagnose before reporting.')
  record.update(objects=n,views=4*n,gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None,torch=str(torch.__version__),numpy=np.__version__,clean_reference_match=match,evaluation_seconds=time.monotonic()-started)
  if not a.smoke:
   output={};table=[]
   for condition,data in collected.items():
    data={k:np.stack(v) for k,v in data.items()};folder=a.output/condition;folder.mkdir()
    np.savez_compressed(folder/'predictions.npz',shape_ids=np.array(ids),**data)
    ct={k:counts(data['gt'],data[k]) for k in ('baseline','e24','clean_baseline','clean_e24')}
    np.savez_compressed(folder/'paired_counts.npz',shape_ids=np.array(ids),**ct)
    result=statistics(ct);result.update(points_per_view=data['gt'].shape[-1],predictions_sha256=original.sha(folder/'predictions.npz'),counts_sha256=original.sha(folder/'paired_counts.npz'))
    per_action=[]
    for name,rows in ct.items():
     tp,fp,fn=rows.sum(0).T;union=tp+fp+fn;iou=np.divide(tp,union,out=np.zeros(19),where=union>0)
     for c,label in enumerate(original.LABELS+['none']):per_action.append({'method':name,'action':label,'iou':float(iou[c]),'tp':int(tp[c]),'fp':int(fp[c]),'fn':int(fn[c]),'positive_objects':int(np.sum(rows[:,c,0]+rows[:,c,2]>0))})
    ref.csv_rows(folder/'per_action.csv',per_action);ref.save_json(folder/'summary.json',result);output[condition]=result
    for method in ('baseline','e24'):table.append({'condition':condition,'method':method,'points_per_view':data['gt'].shape[-1],**{k+'_percent':v*100 for k,v in result['scores'][method].items()}})
   ref.csv_rows(a.output/'robustness_table.csv',table);record['results']=output
  record['status']='complete';ref.save_json(a.output/'run.json',record)
 except Exception as exc:
  record.update(status='failed',error=str(exc),traceback=traceback.format_exc());ref.save_json(a.output/'run.json',record);raise

if __name__=='__main__':main()
