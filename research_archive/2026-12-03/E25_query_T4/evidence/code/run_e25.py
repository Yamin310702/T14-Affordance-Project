"""E25 frozen-backbone, parameter-matched query-head experiment."""
import argparse,hashlib,itertools,json,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in HERE.parents if (p/'colab/e22/run_e22.py').is_file()),None)
if ROOT:sys.path[:0]=[str(ROOT/'colab/e22'),str(ROOT/'colab/e24/recall'),str(ROOT/'colab/e24/recall/official_validation')]
import run_e22 as ref
from adapter import logits,class_weights,ResidualAdapter
from metrics import LABELS,sha,CHECKPOINT_SHA
from run_official import inspect_choice
from query_head import SmallHead,METHODS
SEEDS=(20261203,20261204,20261205)
EPOCHS=(2,5,10)
OFFSETS=(0.,.1,.25,.5,.75,1.,1.5,2.)
SIZES={'adapter_train':1200,'development':400,'confirmation':800}
EXTRA=('run_e25.py','query_head.py','E25_PROTOCOL.txt','e25_assets.json')

def helper(name):
 return HERE/name

def identity(a):
 ident=ref.identity(a)
 return {**ident,'e25_helpers':{n:sha(helper(n)) for n in EXTRA}}

def verify(a,part):
 expected=ref.read_json(HERE/'e25_assets.json')
 for rel,spec in expected.items():
  if '/' not in rel or rel.startswith('e24_lock/') or rel.startswith(part+'/'):
   p=a.assets/rel
   if p.stat().st_size!=spec['bytes'] or sha(p)!=spec['sha256']:raise ValueError('Input identity mismatch: '+rel)
 m=ref.read_json(a.assets/'split_manifest.json')
 if m['labels']!=LABELS or len(m['excluded_prior_study_ids'])!=6178 or len(m['official_validation_ids'])!=2285:raise ValueError('Split history changed')
 excluded=set(m['excluded_prior_study_ids']);val=set(m['official_validation_ids']);seen=set()
 for name,size in SIZES.items():
  ids=m['splits'][name]['shape_ids']
  if ids!=sorted(set(ids)) or len(ids)!=size or m['splits'][name]['views']!=size*4 or set(ids)&(seen|val):raise ValueError('Invalid split '+name)
  if name!='adapter_train' and set(ids)&excluded:raise ValueError('Earlier adapter-study objects entered evaluation')
  seen.update(ids)
 if sha(a.assets/'best_model_openad_pn2_partial.t7')!=CHECKPOINT_SHA:raise ValueError('Wrong backbone checkpoint')
 lock=a.assets/'e24_lock'
 dev,conf=(ref.read_json(lock/s/'run.json') for s in ('development','confirmation'))
 inspect_choice(dev,conf,sha(lock/'development/run.json'))
 train=ref.read_json(lock/'lock/train/run.json')
 for name,digest in conf['identity']['helpers'].items():
  if sha(ref.HERE/name)!=digest:raise ValueError('Original E24 helper changed: '+name)
 for seed in (20261115,20261116,20261117):
  key=f'e22_style_{seed}_10';p=lock/'lock/train'/(key+'.pt')
  if sha(p)!=train['checkpoints'][key]['sha256'] or sha(p)!=conf['identity']['checkpoint_hashes'][key]:raise ValueError('E24 weight identity changed')
 current={p.relative_to(a.repo).as_posix():sha(p) for p in sorted(a.repo.rglob('*.py')) if '__pycache__' not in p.parts}
 if current!=conf['identity']['model_python_files']:raise ValueError('Frozen backbone source differs from E24')
 if a.device=='cuda':
  original=conf['identity']
  if (sys.version_info[:2]!=(3,10) or str(torch.__version__)!=original['torch'] or np.__version__!=original['numpy'] or torch.version.cuda!=original['cuda']):raise ValueError('Use the recorded Python/torch/NumPy/CUDA versions')
  pins={line for line in (lock/'pip-freeze.txt').read_text().splitlines() if line.startswith(('torch==','torchvision==','numpy==','clip @','nvidia-'))}
  actual=set(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
  if len(pins)<4 or not pins<=actual:raise ValueError('Recorded E24 core package pins required')
 return m

def fresh(method,device,seed):
 torch.manual_seed(seed)
 return SmallHead(method).to(device)

def step(head,opt,f,y,text,scale,weights):
 opt.zero_grad(set_to_none=True)
 s=logits(head(f,text),text,scale)
 loss=F.cross_entropy(s.reshape(-1,19),y.reshape(-1),weight=weights)
 if not torch.isfinite(loss):raise ValueError('Nonfinite training loss')
 loss.backward();opt.step()
 return float(loss.detach())

def smoke(rows,model,text,normalize,encoder,device):
 frozen=(ref.state_digest(model),ref.state_digest(encoder));text_copy=text.clone()
 pairs=[(ref.extract(r,model,normalize,device),torch.tensor(ref.labels(r),device=device).long()) for r in rows]
 checks={}
 for method in METHODS:
  head=fresh(method,device,SEEDS[0]);initial=ref.state_digest(head)
  for f,_ in pairs:
   with torch.no_grad():
    original=logits(f,text,model.logit_scale);adjusted=logits(head(f,text),text,model.logit_scale)
    if not torch.equal(original,adjusted):raise ValueError('Zero-initialized head changes baseline')
  opt=ref.optimizer(head)
  for f,y in pairs:step(head,opt,f,y,text,model.logit_scale.detach(),torch.ones(19,device=device))
  if initial==ref.state_digest(head):raise ValueError('Head did not update')
  if not all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()):raise ValueError('Invalid head gradients')
  if not torch.count_nonzero(head.up.weight.grad):raise ValueError('No gradient into learned point/query projection after two updates')
  checks[method]={'baseline_equal_initialization':True,'head_updated':True,'up_projection_nonzero_gradient':True,'parameters':sum(p.numel() for p in head.parameters())}
 if frozen!=(ref.state_digest(model),ref.state_digest(encoder)) or not torch.equal(text,text_copy) or any(p.grad is not None or p.requires_grad for obj in (model,encoder) for p in obj.parameters()):raise ValueError('Backbone or text encoder changed')
 return {'objects':2,'views':8,'engineering_only':True,'checks':checks,'backbone_and_text_unchanged':True}

def train(rows,model,text,normalize,device,out):
 y=np.stack([ref.labels(r) for r in rows]);support=np.bincount(y.ravel(),minlength=19);weights=class_weights(support,device)
 path=out/'train_features.npy';need=len(rows)*int(np.prod(ref.SHAPE))*4
 if shutil.disk_usage(out).free<need+(2<<30):raise OSError('Need 20.2 GB frozen-feature cache plus at least 2 GiB headroom')
 cache=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(rows),*ref.SHAPE))
 started=time.monotonic()
 for i,row in enumerate(rows,1):
  cache[i-1]=ref.extract(row,model,normalize,device).cpu().numpy()
  if i==1 or i%100==0:print(f'Frozen features {i}/{len(rows)}',flush=True)
 cache.flush();feature_seconds=time.monotonic()-started
 history=[];checkpoints={};scale=model.logit_scale.detach()
 for seed in SEEDS:
  heads={m:fresh(m,device,seed) for m in METHODS}
  if ref.state_digest(heads['residual'])!=ref.state_digest(heads['query']):raise ValueError('Matched initialization failed')
  opts={m:ref.optimizer(heads[m]) for m in METHODS};rng=np.random.default_rng(seed)
  for epoch in range(1,11):
   sums={m:0. for m in METHODS};times={m:0. for m in METHODS}
   for idx in rng.permutation(len(rows)):
    features=torch.from_numpy(cache[idx]).to(device);target=torch.tensor(y[idx],device=device).long()
    for method in METHODS:
     # Training time includes this update's CUDA completion, not feature extraction.
     torch.cuda.synchronize();tick=time.monotonic()
     sums[method]+=step(heads[method],opts[method],features,target,text,scale,weights)
     torch.cuda.synchronize();times[method]+=time.monotonic()-tick
   record={'seed':seed,'epoch':epoch,'loss':{m:sums[m]/len(rows) for m in METHODS},'head_update_seconds':times}
   history.append(record);ref.save_json(out/'progress.json',history);print(record,flush=True)
   if epoch in EPOCHS:
    for method in METHODS:
     key=f'{method}_{seed}_{epoch}';file=out/(key+'.pt');torch.save(heads[method].state_dict(),file)
     checkpoints[key]={'name':file.name,'sha256':sha(file)}
 del cache;path.unlink()
 return {'objects':len(rows),'views':4*len(rows),'training_runs':6,'epochs_per_fit':10,'object_updates':len(rows)*60,
         'feature_extraction_seconds':feature_seconds,'epochs':history,'checkpoints':checkpoints,
         'class_counts':support.tolist(),'class_weights':weights.tolist(),'parameters_per_head':66112}

def fixed_score(total):
 tp,fp,fn=total.T;union=tp[:18]+fp[:18]+fn[:18]
 return np.array([np.divide(tp[:18],union,out=np.zeros(18),where=union>0).mean(),fn[18]/(tp[18]+fn[18]),1-fp[18]/(tp[:18]+fn[:18]).sum()])

def pair_intervals(base,other):
 rng=np.random.default_rng(20261203);draws=[]
 for _ in range(2000):
  idx=rng.integers(0,len(base),len(base));draws.append(fixed_score(other[idx].sum(0))-fixed_score(base[idx].sum(0)))
 return dict(zip(('miou_18_difference','background_point_fpr_difference','foreground_recall_difference'),np.quantile(draws,[.025,.975],axis=0).T.tolist()))

def key(method,epoch,offset):return f'{method}_e{epoch}_b{offset:g}'

def qualifies(row,base):return row['miou_18']>base['miou_18'] and row['background_point_fpr']<base['background_point_fpr'] and row['any_foreground_recall']>=base['any_foreground_recall']-.02-1e-12

def select(table):
 chosen={};eligible={}
 for method in METHODS:
  allchoices=list(itertools.product(EPOCHS,OFFSETS))
  rank=lambda c:(-table[key(method,*c)]['miou_18'],table[key(method,*c)]['background_point_fpr'],-table[key(method,*c)]['any_foreground_recall'],c[1],c[0])
  good=[c for c in allchoices if qualifies(table[key(method,*c)],table['baseline'])]
  eligible[method]=bool(good)
  if good:chosen[method]=list(min(good,key=rank))
  elif method=='residual':
   guarded=[c for c in allchoices if table[key(method,*c)]['any_foreground_recall']>=table['baseline']['any_foreground_recall']-.02-1e-12]
   chosen[method]=list(min(guarded or allchoices,key=rank))
  else:chosen[method]=None
 return chosen,eligible

def load_heads(a,training,choices,device):
 heads={}
 for method,configs in choices.items():
  for epoch in sorted({c[0] for c in configs}):
   members=[]
   for seed in SEEDS:
    k=f'{method}_{seed}_{epoch}';entry=training['checkpoints'][k];p=a.run/'train'/entry['name']
    if p.name!=k+'.pt' or sha(p)!=entry['sha256']:raise ValueError('Changed head checkpoint '+k)
    head=fresh(method,device,seed);head.load_state_dict(torch.load(p,map_location=device,weights_only=True),strict=True)
    members.append(head.eval().requires_grad_(False))
   heads[(method,epoch)]=members
 return heads

def shifted(scores,offset):
 best,action=scores[...,:18].max(-1)
 return torch.where(best>=scores[...,18]-offset,action,18)

def evaluate(a,rows,negative,model,text,normalize,device,training,choices,out):
 heads=load_heads(a,training,choices,device);e24=[]
 for seed in (20261115,20261116,20261117):
  member=ResidualAdapter().to(device).eval().requires_grad_(False)
  member.load_state_dict(torch.load(a.assets/'e24_lock/lock/train'/f'e22_style_{seed}_10.pt',map_location=device,weights_only=True),strict=True);e24.append(member)
 pp={'baseline':[],'e24_fixed':[]};ys=[]
 with torch.inference_mode():
  for i,row in enumerate(rows,1):
   features=ref.extract(row,model,normalize,device);ys.append(ref.labels(row).ravel())
   def save(name,p):pp.setdefault(name,[]).append(p.cpu().numpy().astype(np.uint8).ravel())
   base=logits(features,text,model.logit_scale)
   if not torch.isfinite(base).all():raise ValueError('Nonfinite baseline')
   save('baseline',base.argmax(-1))
   locked=torch.stack([logits(h(features),text,model.logit_scale) for h in e24]).mean(0)
   if not torch.isfinite(locked).all():raise ValueError('Nonfinite E24 reference')
   save('e24_fixed',shifted(locked,.5))
   for (method,epoch),members in heads.items():
    scores=torch.stack([logits(h(features,text),text,model.logit_scale) for h in members])
    if not torch.isfinite(scores).all():raise ValueError('Nonfinite learned scores')
    ensemble=scores.mean(0)
    for e,offset in choices[method]:
     if e==epoch:
      name=key(method,epoch,offset);save(name,shifted(ensemble,offset))
      if a.stage=='confirmation':
       for seed,s in zip(SEEDS,scores):save(name+f'_seed{seed}',shifted(s,offset))
   if i==1 or i%100==0:print(f'{a.stage}: {i}/{len(rows)} objects',flush=True)
 ids=np.array([str(r['shape_id']) for r in rows]);gt=np.stack(ys);pp={k:np.stack(v) for k,v in pp.items()}
 table={};counts={}
 for name,pred in pp.items():
  row,detail,ct=ref.summarize(gt,pred,negative,ids)
  row['miou_18']=float(fixed_score(ct.sum(0))[0]);table[name]=row;counts[name]=ct
  if name!='baseline':row['point_transitions']=ref.compare(gt,pp['baseline'],pred)
  ref.csv_rows(out/(name+'_per_action.csv'),detail)
 np.savez_compressed(out/'predictions.npz',shape_ids=ids,gt=gt,negative=negative,**pp)
 np.savez_compressed(out/'paired_counts.npz',shape_ids=ids,**counts)
 ref.csv_rows(out/'leaderboard.csv',[{'candidate':name,**{k:v for k,v in row.items() if not isinstance(v,dict)}} for name,row in table.items()])
 return table,counts

def confirmation_lock(dev,training_sha):
 choice,eligible=select(dev['results'])
 if dev['selected_candidates']!=choice or dev['qualified']!=eligible or dev['training_record_sha256']!=training_sha:raise ValueError('Development selection lock changed')
 if choice['query'] is None:raise ValueError('Query head did not qualify. Stop without reading confirmation.')
 return {m:[tuple(choice[m])] for m in METHODS}

def main():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('--stage',required=True,choices=('smoke','train','development','confirmation'))
 for k in ('assets','repo','run'):p.add_argument('--'+k,type=Path,required=True)
 p.add_argument('--device',choices=('cpu','cuda'),default='cuda');a=p.parse_args()
 if a.device=='cpu' and a.stage!='smoke':p.error('CPU is allowed only for two-object engineering smoke')
 if a.device=='cuda' and (not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='Tesla T4'):raise RuntimeError('Real Tesla T4 required; no CPU fallback')
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 part='adapter_train' if a.stage in ('smoke','train') else a.stage
 # Common provenance and manifest only; unopened confirmation remains unread until lock verification.
 manifest=verify(a,'adapter_train' if a.stage=='confirmation' else part);ident=identity(a);result={}
 if a.stage!='smoke':
  smoke_path,checked=ref.read_stage(a.run,'smoke',ident)
  if not checked['backbone_and_text_unchanged'] or checked['objects']!=2 or checked['identity']['gpu']!='Tesla T4':raise ValueError('Matching real-T4 smoke required')
  result['smoke_record_sha256']=sha(smoke_path)
 if a.stage in ('development','confirmation'):
  train_path,training=ref.read_stage(a.run,'train',ident);result['training_record_sha256']=sha(train_path)
 if a.stage=='confirmation':
  dev_path,dev=ref.read_stage(a.run,'development',ident)
  choices=confirmation_lock(dev,sha(train_path))
  for name in ('predictions','paired_counts'):
   if sha(dev_path.parent/(name+'.npz'))!=dev[name+'_sha256']:raise ValueError('Development evidence changed')
  verify(a,'confirmation');result.update(development_record_sha256=sha(dev_path),selected_candidates=dev['selected_candidates'])
 elif a.stage=='development':choices={m:list(itertools.product(EPOCHS,OFFSETS)) for m in METHODS}
 out=a.run/a.stage;out.mkdir(parents=True,exist_ok=False)
 record={'experiment':'E25','stage':a.stage,'status':'started','identity':ident};ref.save_json(out/'run.json',record)
 try:
  device=torch.device(a.device);model,text,normalize,encoder=ref.setup_model(a.repo,a.assets/'best_model_openad_pn2_partial.t7',device)
  rows,negative=ref.load_rows(a.assets,part,manifest,audit=a.stage in ('development','confirmation'),out=out,limit=2 if a.stage=='smoke' else None)
  if a.stage=='smoke':result.update(smoke(rows,model,text,normalize,encoder,device))
  elif a.stage=='train':result.update(train(rows,model,text,normalize,device,out))
  else:
   table,ct=evaluate(a,rows,negative,model,text,normalize,device,training,choices,out)
   result.update(objects=len(rows),views=len(rows)*4,results=table,predictions_sha256=sha(out/'predictions.npz'),paired_counts_sha256=sha(out/'paired_counts.npz'))
   if a.stage=='development':
    selected,eligible=select(table);result.update(selected_candidates=selected,qualified=eligible,residual_fallback=not eligible['residual'])
    print('Development lock:',selected,'Qualified:',eligible,flush=True)
   else:
    query=key('query',*dev['selected_candidates']['query']);control=key('residual',*dev['selected_candidates']['residual'])
    ci={name:pair_intervals(ct[name],ct[query]) for name in ('baseline',control,'e24_fixed')}
    recall=ci['baseline']['foreground_recall_difference'][0]>=-.02
    directional=lambda c:c['miou_18_difference'][0]>0 and c['background_point_fpr_difference'][1]<0
    result.update(paired_95_intervals_query_minus=ci,canonical_recall_interval_guardrail_met=recall,
                  all_three_targets_vs_canonical=directional(ci['baseline']) and recall,
                  architectural_evidence_vs_matched_control=directional(ci[control]) and recall,
                  improvement_over_fixed_e24=directional(ci['e24_fixed']) and recall)
    print('Confirmation:',{k:v for k,v in result.items() if isinstance(v,bool)},flush=True)
  ref.save_json(out/'run.json',{**record,**result,'status':'complete'})
 except Exception as exc:
  ref.save_json(out/'run.json',{**record,**result,'status':'failed','error':str(exc),'traceback':traceback.format_exc()});raise

if __name__=='__main__':main()
