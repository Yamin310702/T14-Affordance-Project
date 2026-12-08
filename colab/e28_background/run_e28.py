"""E28 matched background-protection and teacher-consistency continuation."""
import argparse,hashlib,itertools,json,shutil,subprocess,sys,time,traceback
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
HERE=Path(__file__).resolve().parent
ROOT=next((p for p in HERE.parents if (p/'colab/e22/run_e22.py').is_file()),None)
if ROOT:sys.path[:0]=[str(ROOT/'colab/e22'),str(ROOT/'colab/e25'),str(ROOT/'colab/e24/recall'),str(ROOT/'colab/e24/recall/official_validation')]
import run_e22 as ref
from adapter import ResidualAdapter,logits,class_weights
from e19_geometry import point_features
from run_official import inspect_choice
from run_e25 import fixed_score,shifted
from metrics import LABELS,CHECKPOINT_SHA,sha
from noise import perturb,CONDITIONS
METHODS=('noise_aug','bg_protect','bg_teacher');SEEDS=(20261115,20261116,20261117);EPOCHS=(2,5,10);OFFSETS=(0.,.1,.25,.5,.75,1.,1.5,2.)
SIZES={'adapter_train':1200,'development':400,'confirmation':800};LR=.0003
HELPERS=('run_e28.py','losses.py','noise.py','E28_PROTOCOL.txt','e27_assets.json','run_e25.py','query_head.py')
from losses import objective, teacher_targets
def path(name):
 if (HERE/name).is_file():return HERE/name
 return ROOT/'colab/e25'/name

def identity(a):return {**ref.identity(a),'e28_helpers':{n:sha(path(n)) for n in HELPERS}}

def verify(a,part):
 expected=ref.read_json(HERE/'e27_assets.json')
 for rel,info in expected.items():
  if '/' not in rel or rel.startswith('e24_lock/') or rel.startswith(part+'/'):
   p=a.assets/rel
   if p.stat().st_size!=info['bytes'] or sha(p)!=info['sha256']:raise ValueError('Input identity mismatch: '+rel)
 m=ref.read_json(a.assets/'split_manifest.json');reserved=ref.read_json(a.assets/'reservation.json')
 if m['labels']!=LABELS or len(m['excluded_prior_study_ids'])!=7378 or len(m['official_validation_ids'])!=2285 or sha(a.assets/'reservation.json')!=m['reservation_sha256']:raise ValueError('Reservation identity changed')
 excluded=set(m['excluded_prior_study_ids']);seen=set(m['official_validation_ids'])|set(m['future_full_shape_ids'])
 for name,size in SIZES.items():
  ids=m['splits'][name]['shape_ids']
  if ids!=sorted(set(ids)) or len(ids)!=size or set(ids)&seen or m['splits'][name]['views']!=4*size:raise ValueError('Invalid '+name+' split')
  if name!='adapter_train' and set(ids)&excluded:raise ValueError('Prior studies leaked into evaluation')
  wanted=reserved['training_ids'] if name=='adapter_train' else reserved['prospective_noise_study'][name]
  if ids!=wanted:raise ValueError('Reserved IDs changed')
  seen.update(ids)
 lock=a.assets/'e24_lock';dev,conf=(ref.read_json(lock/s/'run.json') for s in ('development','confirmation'));inspect_choice(dev,conf,sha(lock/'development/run.json'))
 trained=ref.read_json(lock/'lock/train/run.json')
 if sha(a.assets/'best_model_openad_pn2_partial.t7')!=CHECKPOINT_SHA:raise ValueError('Wrong frozen backbone')
 for name,h in conf['identity']['helpers'].items():
  if sha(ref.HERE/name)!=h:raise ValueError('Changed original E24 helper '+name)
 current={p.relative_to(a.repo).as_posix():sha(p) for p in sorted(a.repo.rglob('*.py')) if '__pycache__' not in p.parts}
 if current!=conf['identity']['model_python_files']:raise ValueError('Frozen source differs from E24')
 for seed in SEEDS:
  key=f'e22_style_{seed}_10';h=sha(lock/'lock/train'/(key+'.pt'))
  if h!=trained['checkpoints'][key]['sha256'] or h!=conf['identity']['checkpoint_hashes'][key]:raise ValueError('E24 initialization changed')
 if a.device=='cuda':
  original=conf['identity']
  if sys.version_info[:2]!=(3,10) or str(torch.__version__)!=original['torch'] or np.__version__!=original['numpy'] or torch.version.cuda!=original['cuda']:raise ValueError('Original Python/torch/NumPy/CUDA versions required')
  required={l for l in (lock/'pip-freeze.txt').read_text().splitlines() if l.startswith(('torch==','torchvision==','numpy==','clip @','nvidia-'))}
  actual=set(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
  if len(required)<4 or not required<=actual:raise ValueError('Original core package pins required')
 return m

def inherited(a,seed,device):
 head=ResidualAdapter().to(device)
 head.load_state_dict(torch.load(a.assets/'e24_lock/lock/train'/f'e22_style_{seed}_10.pt',map_location=device,weights_only=True),strict=True)
 return head

def extract_xyz(model,xyz,sid,device):
 seed=(1+int(hashlib.sha256(str(sid).encode()).hexdigest()[:8],16))%(2**31);torch.manual_seed(seed)
 if device.type=='cuda':torch.cuda.manual_seed_all(seed)
 with torch.no_grad():f=point_features(model,torch.from_numpy(xyz).permute(0,2,1).to(device))
 if f.shape!=(len(xyz),2048,512) or not torch.isfinite(f).all():raise ValueError('Invalid frozen features')
 return f

def feature_pair(row,model,normalize,device):
 xyz=np.stack([normalize(v['coordinate'].astype(np.float32))[0] for v in row['partial'].values()]);sid=str(row['shape_id'])
 clean=extract_xyz(model,xyz,sid,device);noisy=extract_xyz(model,perturb(xyz[:2],sid,'training',.01),sid,device)
 return torch.cat([clean,noisy],dim=0)

def inputs(features,method):
 if features.shape[0]!=6:raise ValueError('Expected four clean + two noisy feature views')
 return torch.cat([features[4:6],features[2:4]],dim=0)

def step(head,opt,f,y,text,scale,weights,method,teacher=None):
 opt.zero_grad(set_to_none=True);scores=logits(head(f),text,scale)
 loss,parts=objective(scores,y,weights,method,teacher)
 if not torch.isfinite(loss):raise ValueError('Nonfinite loss')
 loss.backward();opt.step();return {k:float(v.detach()) for k,v in parts.items()}


def smoke(a,rows,model,text,normalize,encoder,device):
 frozen=(ref.state_digest(model),ref.state_digest(encoder));saved_text=text.clone()
 pairs=[(feature_pair(r,model,normalize,device),torch.tensor(ref.labels(r),device=device).long()) for r in rows];checks={}
 for seed in SEEDS:
  reference=inherited(a,seed,device).eval().requires_grad_(False)
  for method in METHODS:
   head=inherited(a,seed,device);initial=ref.state_digest(head)
   if initial!=ref.state_digest(reference):raise ValueError('Inherited initial state mismatch')
   for cache,_ in pairs:
    f=inputs(cache,method)
    with torch.no_grad():
     if not torch.equal(logits(head(f),text,model.logit_scale),logits(reference(f),text,model.logit_scale)):raise ValueError('Inherited logits mismatch')
   opt=torch.optim.AdamW(head.parameters(),lr=LR,weight_decay=.0001)
   for cache,y in pairs:
    with torch.no_grad():teacher=teacher_targets(logits(reference(cache[:4]),text,model.logit_scale),y)
    step(head,opt,inputs(cache,method),y,text,model.logit_scale.detach(),torch.ones(19,device=device),method,teacher)
   if initial==ref.state_digest(head) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in head.parameters()):raise ValueError('Head-only update failed')
   checks[f'{method}_{seed}']={'inherited_E24_initialization_exact':True,'updated':True,'parameters':sum(p.numel() for p in head.parameters())}
 if frozen!=(ref.state_digest(model),ref.state_digest(encoder)) or not torch.equal(saved_text,text) or any(p.grad is not None or p.requires_grad for obj in (model,encoder) for p in obj.parameters()):raise ValueError('Backbone/text changed')
 return {'objects':2,'engineering_only':True,'checks':checks,'frozen_encoders_verified':True}

def probe(head,cache,labels,text,scale,weights,device):
 values={m:[] for m in ('clean','mixed')}
 with torch.inference_mode():
  for i in range(min(8,len(labels))):
   f=torch.from_numpy(np.array(cache[i],copy=True)).to(device);y=torch.tensor(labels[i],device=device).long()
   for m,features in [('clean',f[:4]),('mixed',inputs(f,'noise_aug'))]:values[m].append(float(F.cross_entropy(logits(head(features),text,scale).reshape(-1,19),y.reshape(-1),weight=weights)))
 return {'clean_CE':float(np.mean(values['clean'])),'mixed_noisy_CE':float(np.mean(values['mixed']))}

def train(a,rows,model,text,normalize,device,out):
 labels=np.stack([ref.labels(r) for r in rows]);support=np.bincount(labels.ravel(),minlength=19);weights=class_weights(support,device)
 cachefile=out/'frozen_features.npy';size=len(rows)*6*2048*512*4
 if shutil.disk_usage(out).free<size+(3<<30):raise OSError('Need about 30.2 GB feature cache plus >=3 GiB headroom; free disk or stop before training')
 cache=np.lib.format.open_memmap(cachefile,mode='w+',dtype=np.float32,shape=(len(rows),6,2048,512));tick=time.monotonic()
 for i,row in enumerate(rows,1):
  cache[i-1]=feature_pair(row,model,normalize,device).cpu().numpy()
  if i==1 or i%100==0:print(f'Frozen clean+noisy features {i}/{len(rows)}',flush=True)
 cache.flush();feature_time=time.monotonic()-tick;history=[];probes=[];artifacts={};scale=model.logit_scale.detach()
 for seed in SEEDS:
  heads={m:inherited(a,seed,device) for m in METHODS}
  if len({ref.state_digest(h) for h in heads.values()})!=1:raise ValueError('Matched initialization failed')
  teacher_head=inherited(a,seed,device).eval().requires_grad_(False)
  opts={m:torch.optim.AdamW(heads[m].parameters(),lr=LR,weight_decay=.0001) for m in METHODS};rng=np.random.default_rng(seed)
  probes.append({'seed':seed,'additional_epoch':0,'methods':{m:probe(heads[m],cache,labels,text,scale,weights,device) for m in METHODS}})
  ref.save_json(out/'fixed_probe.json',probes)
  for epoch in range(1,11):
   losses={m:{k:0. for k in ('total','ce','background','consistency')} for m in METHODS};times={m:0. for m in METHODS};teacher_seconds=0.
   for idx in rng.permutation(len(rows)):
    f=torch.from_numpy(cache[idx]).to(device);y=torch.tensor(labels[idx],device=device).long()
    if device.type=='cuda':torch.cuda.synchronize()
    tick_teacher=time.monotonic()
    with torch.no_grad():teacher=teacher_targets(logits(teacher_head(f[:4]),text,scale),y)
    if device.type=='cuda':torch.cuda.synchronize()
    teacher_seconds+=time.monotonic()-tick_teacher
    for m in METHODS:
     if device.type=='cuda':torch.cuda.synchronize()
     start=time.monotonic();parts=step(heads[m],opts[m],inputs(f,m),y,text,scale,weights,m,teacher)
     if device.type=='cuda':torch.cuda.synchronize()
     times[m]+=time.monotonic()-start
     for k,value in parts.items():losses[m][k]+=value
   record={'seed':seed,'additional_epoch':epoch,'loss_components':{m:{k:v/len(rows) for k,v in losses[m].items()} for m in METHODS},'head_update_seconds':times,'shared_teacher_seconds':teacher_seconds};history.append(record);ref.save_json(out/'progress.json',history);print(record,flush=True)
   if epoch in EPOCHS:
    for m in METHODS:
     name=f'{m}_{seed}_{epoch}';file=out/(name+'.pt');torch.save(heads[m].state_dict(),file);artifacts[name]={'name':file.name,'sha256':sha(file)}
    probes.append({'seed':seed,'additional_epoch':epoch,'methods':{m:probe(heads[m],cache,labels,text,scale,weights,device) for m in METHODS}});ref.save_json(out/'fixed_probe.json',probes)
 del cache;cachefile.unlink()
 return {'objects':1200,'training_runs':9,'additional_epochs_per_fit':10,'object_updates':108000,'feature_extraction_seconds':feature_time,'checkpoints':artifacts,'epochs':history,'class_counts':support.tolist(),'class_weights':weights.tolist(),'initialization':'original E24 epoch10 weights; 10 additional epochs maximum'}

def key(method,epoch,offset):return f'{method}_e{epoch}_b{offset:g}'
def rank(table,m,c):
 e,b=c;clean=table['clean'][key(m,e,b)];noisy=[table[cond][key(m,e,b)] for cond in CONDITIONS[1:]]
 return (-np.mean([r['miou_18'] for r in noisy]),-clean['miou_18'],np.mean([r['background_point_fpr'] for r in noisy]),b,e)
def clean_guard(table,m,c):
 r=table['clean'][key(m,*c)];old=table['clean']['e24_fixed'];base=table['clean']['baseline']
 return r['miou_18']>=old['miou_18'] and r['background_point_fpr']<=old['background_point_fpr'] and r['any_foreground_recall']>=base['any_foreground_recall']-.02-1e-12

def qualifies(table,m,c):
 if not clean_guard(table,m,c):return False
 noisy=[];refs=[]
 for condition in CONDITIONS[1:]:
  r=table[condition][key(m,*c)];old=table[condition]['e24_fixed'];base=table[condition]['baseline']
  if r['miou_18']<old['miou_18'] or r['background_point_fpr']>old['background_point_fpr'] or r['any_foreground_recall']<base['any_foreground_recall']-.02-1e-12:return False
  noisy.append(r);refs.append(old)
 return np.mean([r['miou_18'] for r in noisy])>np.mean([r['miou_18'] for r in refs]) and np.mean([r['background_point_fpr'] for r in noisy])<np.mean([r['background_point_fpr'] for r in refs])

def select(table):
 chosen={};qualified={};configs=list(itertools.product(EPOCHS,OFFSETS))
 for m in METHODS:
  good=[c for c in configs if qualifies(table,m,c)];qualified[m]=bool(good)
  allowed=good or [c for c in configs if clean_guard(table,m,c)] or configs
  chosen[m]=list(min(allowed,key=lambda c:rank(table,m,c)))
 eligible=[m for m in ('bg_protect','bg_teacher') if qualified[m]]
 winner=min(eligible,key=lambda m:(rank(table,m,chosen[m]),METHODS.index(m))) if eligible else None
 return chosen,qualified,winner

def locked_choices(dev,training_sha):
 chosen,qualified,winner=select(dev['results'])
 if dev['selected_candidates']!=chosen or dev['qualified']!=qualified or dev['winner']!=winner or dev['training_record_sha256']!=training_sha:raise ValueError('Development lock changed')
 if winner is None:raise ValueError('No background-protected candidate qualified; stop before confirmation')
 return {m:[tuple(chosen[m])] for m in METHODS}


def load_new(a,training,choices,device):
 result={}
 for m,configs in choices.items():
  for epoch in sorted({c[0] for c in configs}):
   members=[]
   for seed in SEEDS:
    name=f'{m}_{seed}_{epoch}';entry=training['checkpoints'][name];p=a.run/'train'/entry['name']
    if p.name!=name+'.pt' or sha(p)!=entry['sha256']:raise ValueError('Training weights changed')
    head=ResidualAdapter().to(device);head.load_state_dict(torch.load(p,map_location=device,weights_only=True),strict=True);members.append(head.eval().requires_grad_(False))
   result[(m,epoch)]=members
 return result

def evaluate(a,rows,negative,model,text,normalize,device,training,choices,out):
 heads=load_new(a,training,choices,device);old=[inherited(a,s,device).eval().requires_grad_(False) for s in SEEDS]
 stores={cond:{'baseline':[],'e24_fixed':[]} for cond in CONDITIONS};gt=[]
 with torch.inference_mode():
  for oi,row in enumerate(rows,1):
   sid=str(row['shape_id']);xyz=np.stack([normalize(v['coordinate'].astype(np.float32))[0] for v in row['partial'].values()]);gt.append(ref.labels(row).ravel())
   for condition in CONDITIONS:
    x=xyz if condition=='clean' else perturb(xyz,sid,a.stage,.01 if condition=='noise_001' else .02)
    f=extract_xyz(model,x,sid,device)
    def save(name,p):stores[condition].setdefault(name,[]).append(p.cpu().numpy().astype(np.uint8).ravel())
    base=logits(f,text,model.logit_scale);original=torch.stack([logits(h(f),text,model.logit_scale) for h in old]).mean(0)
    if not torch.isfinite(base).all() or not torch.isfinite(original).all():raise ValueError('Nonfinite fixed-model logits')
    save('baseline',base.argmax(-1));save('e24_fixed',shifted(original,.5))
    for (m,epoch),members in heads.items():
     scores=torch.stack([logits(h(f),text,model.logit_scale) for h in members])
     if not torch.isfinite(scores).all():raise ValueError('Nonfinite new-head logits')
     ensemble=scores.mean(0)
     for e,b in choices[m]:
      if e!=epoch:continue
      name=key(m,e,b);save(name,shifted(ensemble,b))
      if a.stage=='confirmation':
       for seed,s in zip(SEEDS,scores):save(name+f'_seed{seed}',shifted(s,b))
   if oi==1 or oi%100==0:print(f'{a.stage}: {oi}/{len(rows)} objects, all three conditions',flush=True)
 ids=np.array([str(r['shape_id']) for r in rows]);gt=np.stack(gt);tables={};counts={};evidence={}
 for cond,pp in stores.items():
  folder=out/cond;folder.mkdir();pp={k:np.stack(v) for k,v in pp.items()};tables[cond]={};counts[cond]={}
  for name,pred in pp.items():
   metrics,detail,ct=ref.summarize(gt,pred,negative,ids);metrics['miou_18']=float(fixed_score(ct.sum(0))[0]);tables[cond][name]=metrics;counts[cond][name]=ct
   if name!='baseline':metrics['point_transitions']=ref.compare(gt,pp['baseline'],pred)
   ref.csv_rows(folder/(name+'_per_action.csv'),detail)
  np.savez_compressed(folder/'predictions.npz',shape_ids=ids,gt=gt,negative=negative,**pp);np.savez_compressed(folder/'paired_counts.npz',shape_ids=ids,**counts[cond])
  evidence[cond]={name+'_sha256':sha(folder/(name+'.npz')) for name in ('predictions','paired_counts')}
  ref.csv_rows(folder/'leaderboard.csv',[{'candidate':name,**{k:v for k,v in r.items() if not isinstance(v,dict)}} for name,r in tables[cond].items()])
 return tables,counts,evidence

def paired(base,other):
 rng=np.random.default_rng(20261208);draws=[]
 for _ in range(2000):
  idx=rng.integers(0,len(base),len(base));draws.append(fixed_score(other[idx].sum(0))-fixed_score(base[idx].sum(0)))
 return dict(zip(('miou_18_difference','background_point_fpr_difference','foreground_recall_difference'),np.quantile(draws,[.025,.975],axis=0).T.tolist()))

def verdict(ci):
 noisy=lambda reference:all(ci[cond][reference]['miou_18_difference'][0]>0 and ci[cond][reference]['background_point_fpr_difference'][1]<0 for cond in CONDITIONS[1:])
 recall=all(ci[cond]['baseline']['foreground_recall_difference'][0]>=-.02 for cond in CONDITIONS)
 clean=ci['clean']['e24_fixed']['miou_18_difference'][0]>=-.002 and ci['clean']['e24_fixed']['background_point_fpr_difference'][1]<=.002
 return {'recall_intervals_vs_canonical_within_2pp':recall,'clean_intervals_within_0p2pp_allowances':clean,'joint_noise_improvement_vs_E24':noisy('e24_fixed') and recall and clean,'benefit_vs_noise_only_control':noisy('noise_aug') and noisy('e24_fixed') and recall and clean}


def main():
 parser=argparse.ArgumentParser(description=__doc__);parser.add_argument('--stage',required=True,choices=('smoke','train','development','confirmation'))
 for k in ('assets','repo','run'):parser.add_argument('--'+k,type=Path,required=True)
 parser.add_argument('--device',choices=('cpu','cuda'),default='cuda');a=parser.parse_args()
 if a.device=='cpu' and a.stage!='smoke':parser.error('CPU is for engineering smoke only')
 if a.device=='cuda' and (not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='Tesla T4'):raise RuntimeError('Real T4 required; no CPU fallback')
 torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
 part='adapter_train' if a.stage in ('smoke','train') else a.stage
 manifest=verify(a,'adapter_train' if a.stage=='confirmation' else part);ident=identity(a);result={}
 if a.stage!='smoke':
  sp,sm=ref.read_stage(a.run,'smoke',ident)
  if not sm['frozen_encoders_verified'] or sm['identity']['gpu']!='Tesla T4':raise ValueError('Matching real-T4 smoke required')
  result['smoke_record_sha256']=sha(sp)
 if a.stage in ('development','confirmation'):
  tp,training=ref.read_stage(a.run,'train',ident);result['training_record_sha256']=sha(tp)
 if a.stage=='confirmation':
  dp,dev=ref.read_stage(a.run,'development',ident);choices=locked_choices(dev,sha(tp))
  for cond,records in dev['evidence'].items():
   for name in ('predictions','paired_counts'):
    if sha(dp.parent/cond/(name+'.npz'))!=records[name+'_sha256']:raise ValueError('Development evidence changed')
  verify(a,'confirmation');result.update(development_record_sha256=sha(dp),selected_candidates=dev['selected_candidates'])
 elif a.stage=='development':choices={m:list(itertools.product(EPOCHS,OFFSETS)) for m in METHODS}
 out=a.run/a.stage
 if out.exists():
  _,existing=ref.read_stage(a.run,a.stage,ident)
  if a.stage=='train':
   for entry in existing['checkpoints'].values():
    if sha(out/entry['name'])!=entry['sha256']:raise ValueError('Existing checkpoint changed')
  for cond,entries in existing.get('evidence',{}).items():
   for name in ('predictions','paired_counts'):
    if sha(out/cond/(name+'.npz'))!=entries[name+'_sha256']:raise ValueError('Existing evidence changed')
  print('Verified complete stage reused:',a.stage,flush=True);return
 out.mkdir(parents=True,exist_ok=False);record={'experiment':'E28_background_teacher_followup','stage':a.stage,'status':'started','identity':ident};ref.save_json(out/'run.json',record)
 try:
  device=torch.device(a.device);model,text,normalize,encoder=ref.setup_model(a.repo,a.assets/'best_model_openad_pn2_partial.t7',device)
  rows,negative=ref.load_rows(a.assets,part,manifest,audit=a.stage in ('development','confirmation'),out=out,limit=2 if a.stage=='smoke' else None)
  if a.stage=='smoke':result.update(smoke(a,rows,model,text,normalize,encoder,device))
  elif a.stage=='train':result.update(train(a,rows,model,text,normalize,device,out))
  else:
   tables,ct,evidence=evaluate(a,rows,negative,model,text,normalize,device,training,choices,out);result.update(objects=len(rows),results=tables,evidence=evidence)
   if a.stage=='development':
    chosen,qualified,winner=select(tables);result.update(selected_candidates=chosen,qualified=qualified,winner=winner,comparator_fallback={m:not qualified[m] for m in METHODS},development_reused_after_E27=True);print('Locked:',chosen,'Qualified:',qualified,'Winner:',winner,flush=True)
   else:
    winner=dev['winner'];winner_key=key(winner,*dev['selected_candidates'][winner])
    references={'baseline':'baseline','e24_fixed':'e24_fixed',**{m:key(m,*dev['selected_candidates'][m]) for m in METHODS if m!=winner}}
    ci={cond:{name:paired(ct[cond][refkey],ct[cond][winner_key]) for name,refkey in references.items()} for cond in CONDITIONS}
    claims=verdict(ci)
    if winner=='bg_teacher':
     claims['teacher_increment_vs_background_only']=all(ci[c]['bg_protect']['miou_18_difference'][0]>0 and ci[c]['bg_protect']['background_point_fpr_difference'][1]<0 for c in CONDITIONS[1:]) and claims['joint_noise_improvement_vs_E24']
    result.update(winner=winner,paired_95_intervals=ci,**claims);print(claims,flush=True)
  ref.save_json(out/'run.json',{**record,**result,'status':'complete'})
 except Exception as exc:
  ref.save_json(out/'run.json',{**record,**result,'status':'failed','error':str(exc),'traceback':traceback.format_exc()});raise
if __name__=='__main__':main()
