"""E24: choose a frozen E23 checkpoint and background offset under a recall guardrail."""
import argparse
import hashlib
import itertools
import sys
import subprocess
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
if (HERE.parents[1]/'e22').is_dir(): sys.path.insert(0,str(HERE.parents[1]/'e22'))
import run_e22 as ref
from adapter import logits
from metrics import LABELS, sha

EPOCHS=(2,5,10)
SEEDS=(20261115,20261116,20261117)
OFFSETS=(0.,.1,.25,.5,.75,1.,1.5,2.)
SIZES={'development':400,'confirmation':800}
RECALL_LIMIT=.02
ENGINEERING=('run_recall.py','E24_PROTOCOL.md','validation_assets.json')
UNADJUSTED=(10,0.)


def key(c):
    return f'epoch_{c[0]}_offset_{c[1]:g}'


def qualifies(row,base):
    return (row['miou_18']>base['miou_18'] and row['background_point_fpr']<base['background_point_fpr']
            and row['any_foreground_recall']>=base['any_foreground_recall']-RECALL_LIMIT-1e-12)


def select(table):
    base=table['baseline']
    valid=[c for c in itertools.product(EPOCHS,OFFSETS) if qualifies(table[key(c)],base)]
    return min(valid,key=lambda c:(-table[key(c)]['miou_18'],table[key(c)]['background_point_fpr'],
                                  -table[key(c)]['any_foreground_recall'],c[1],c[0]),default=None)


def verify(a,part):
    manifest_files=ref.read_json(HERE/'validation_assets.json')
    for rel,entry in manifest_files.items():
        if rel.startswith('lock/') or '/' not in rel or rel.startswith(part+'/'):
            path=a.assets/rel
            if path.stat().st_size!=entry['bytes'] or sha(path)!=entry['sha256']:
                raise ValueError('Input identity mismatch: '+rel)
    m=ref.read_json(a.assets/'split_manifest.json')
    old=set(m['excluded_confirmation_objects'])
    if (len(old)!=5378 or m['labels']!=LABELS or not m['official_validation_excluded']
            or m['development_reused_from_e23'] is not True):
        raise ValueError('Wrong split history or labels.')
    seen=set()
    for part,n in SIZES.items():
        row=m['splits'][part]
        ids=row['shape_ids']
        if (len(set(ids))!=n or sorted(set(ids))!=ids or set(ids)&seen or row['views']!=n*4 or (part=='confirmation' and set(ids)&old)
                or (part=='development' and not set(ids)<=old)):
            raise ValueError('Bad split: '+part)
        seen.update(ids)
    lock=a.assets/'lock'
    train,dev,conf=(ref.read_json(lock/stage/'run.json') for stage in ('train','development','confirmation'))
    if (any(r['status']!='complete' for r in (train,dev,conf)) or train['identity']!=dev['identity']
            or train['identity']!=conf['identity'] or dev['winner']!='e22_style'
            or conf['winner']!='e22_style' or conf['selected_epoch']!=10
            or sha(lock/'train/run.json')!=dev['training_record_sha256']
            or sha(lock/'train/run.json')!=conf['training_record_sha256']
            or sha(lock/'development/run.json')!=conf['development_record_sha256']):
        raise ValueError('E23 lock chain mismatch.')
    check=ref.identity(a)
    original=train['identity']
    for name in ('helpers','model_python_files','checkpoint'):
        if check[name]!=original[name]: raise ValueError('E23 source or baseline changed: '+name)
    if a.device=='cuda':
        for name in ('torch','numpy','gpu','cuda'):
            if check[name]!=original[name]: raise ValueError('E23 core environment/inventory differs: '+name)
        required={line for line in (lock/'pip-freeze.txt').read_text().splitlines()
                  if line.startswith(('torch==','torchvision==','numpy==','clip @','nvidia-'))}
        found=set(subprocess.check_output([sys.executable,'-m','pip','freeze'],text=True).splitlines())
        if (sys.version_info[:2]!=(3,10) or len(required)<4 or not required<=found):
            raise ValueError('Use the verified E23 core package versions.')
    hashes={}
    for e,s in itertools.product(EPOCHS,SEEDS):
        k=f'e22_style_{s}_{e}'
        path=lock/'train'/(k+'.pt')
        hashes[k]=sha(path)
        if hashes[k]!=train['checkpoints'][k]['sha256']:
            raise ValueError('E23 weight is not the verified checkpoint: '+k)
    identity={**check,'e24_helpers':{n:sha(HERE/n) for n in ENGINEERING},
              'e23_confirmation_sha256':sha(lock/'confirmation/run.json'),'checkpoint_hashes':hashes,
              'exact_e23_pip_inventory_match':check['pip_freeze_sha256']==original['pip_freeze_sha256']}
    return m,identity


def load(a,epochs,device):
    models={}
    for e in sorted(set(epochs)):
        models[e]=[]
        for s in SEEDS:
            adapter=ref.ResidualAdapter().to(device).eval().requires_grad_(False)
            path=a.assets/'lock/train'/f'e22_style_{s}_{e}.pt'
            adapter.load_state_dict(torch.load(path,map_location=device,weights_only=True),strict=True)
            models[e].append(adapter)
    return models


def decision(scores, offset):
    foreground,action=scores[...,:18].max(-1)
    # ties match argmax because background is the last class slot.
    return torch.where(foreground>=scores[...,18]-offset,action,18)


def evaluate(rows,negative,model,text,normalize,device,adapters,settings,out,smoke=False):
    gt=[]
    predictions={'baseline':[]} | {key(c):[] for c in settings}
    by_epoch={e:[c for c in settings if c[0]==e] for e in adapters}
    with torch.inference_mode():
        for i,row in enumerate(rows,1):
            f=ref.extract(row,model,normalize,device)
            baseline=logits(f,text,model.logit_scale)
            if not torch.isfinite(baseline).all(): raise ValueError('Nonfinite baseline.')
            if not smoke:
                gt.append(ref.labels(row).ravel())
                predictions['baseline'].append(baseline.argmax(-1).cpu().numpy().astype(np.uint8).ravel())
            for e,members in adapters.items():
                score=torch.stack([logits(a(f),text,model.logit_scale) for a in members]).mean(0)
                if not torch.isfinite(score).all(): raise ValueError('Nonfinite ensemble.')
                unshifted=score.argmax(-1)
                if not torch.equal(unshifted,decision(score,0.)): raise ValueError('Zero offset changed argmax.')
                for c in by_epoch[e]:
                    p=decision(score,c[1])
                    if ((unshifted<18)&(p!=unshifted)).any():
                        raise ValueError('Foreground recovery changed an existing action.')
                    if not smoke: predictions[key(c)].append(p.cpu().numpy().astype(np.uint8).ravel())
            if i==1 or i%100==0 or i==len(rows): print(f'Objects: {i}/{len(rows)}',flush=True)
    if smoke: return {},{}
    y=np.stack(gt)
    ids=np.array([str(row['shape_id']) for row in rows])
    pp={name:np.stack(p) for name,p in predictions.items()}
    table,ct={},{}
    for name,p in pp.items():
        table[name],detail,ct[name]=ref.summarize(y,p,negative,ids)
        if name!='baseline': table[name]['point_transitions']=ref.compare(y,pp['baseline'],p)
        ref.csv_rows(out/f'{name}_per_action.csv',detail)
    np.savez_compressed(out/'predictions.npz',shape_ids=ids,gt=y,negative=negative,**pp)
    np.savez_compressed(out/'paired_counts.npz',shape_ids=ids,**ct)
    return table,ct


def paired_intervals(a,b):
    rng=np.random.default_rng(20261117)
    out=[]
    def vector(x):
        tp,fp,fn=x.T
        union=tp[:18]+fp[:18]+fn[:18]
        # A bootstrap sample can omit a rare class. Keep all 18 in both
        # denominators and assign zero IoU where the class union is empty.
        iou=np.divide(tp[:18],union,out=np.zeros(18),where=union>0)
        bg=tp[18]+fn[18]
        fg=(tp[:18]+fn[:18]).sum()
        if bg==0 or fg==0: raise ValueError('Bootstrap sample lacks foreground/background.')
        return np.array([iou.mean(),fn[18]/bg,1-fp[18]/fg])
    for _ in range(2000):
        i=rng.integers(0,len(a),len(a))
        out.append(vector(b[i].sum(0))-vector(a[i].sum(0)))
    keys=('miou_18_difference','background_point_fpr_difference','foreground_recall_difference')
    return dict(zip(keys,np.quantile(out,[.025,.975],axis=0).T.tolist()))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',required=True,choices=('smoke','development','confirmation'))
    p.add_argument('--device',default='cuda',choices=('cpu','cuda'))
    for k in ('assets','repo','run'): p.add_argument('--'+k,type=Path,required=True)
    a=p.parse_args()
    if a.device=='cpu' and a.stage!='smoke': p.error('CPU is for engineering smoke only.')
    if a.device=='cuda' and (not torch.cuda.is_available() or torch.cuda.get_device_name(0)!='Tesla T4'):
        raise RuntimeError('Tesla T4 required.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    part='development' if a.stage=='smoke' else a.stage
    # For confirmation, validate only common inputs and the existing lock first.
    manifest,identity=verify(a,'development' if a.stage=='confirmation' else part)
    data={}
    if a.stage!='smoke':
        smoke_path,smoke=ref.read_stage(a.run,'smoke',identity)
        if smoke.get('engineering_only') is not True or smoke.get('objects')!=2:
            raise ValueError('T4 smoke check did not complete.')
        data['smoke_record_sha256']=sha(smoke_path)
    if a.stage=='confirmation':
        path,locked=ref.read_stage(a.run,'development',identity)
        choice=select(locked['results'])
        if choice is None or list(choice)!=locked['selected_candidate'] or locked['smoke_record_sha256']!=data['smoke_record_sha256']:
            raise ValueError('No qualifying candidate or development lock changed.')
        for name in ('predictions','paired_counts'):
            if sha(path.parent/(name+'.npz'))!=locked[name+'_sha256']:
                raise ValueError('Development evidence changed.')
        manifest,_=verify(a,'confirmation')
        data.update(selected_candidate=list(choice),development_record_sha256=sha(path))
        settings=list(dict.fromkeys((UNADJUSTED,choice)))
    else:
        settings=list(itertools.product(EPOCHS,OFFSETS))
    out=a.run/a.stage
    out.mkdir(parents=True,exist_ok=False)
    record={'experiment':'E24','stage':a.stage,'status':'started','identity':identity}
    ref.save_json(out/'run.json',record)
    try:
        device=torch.device(a.device)
        model,text,normalize,_=ref.setup_model(a.repo,a.assets/'best_model_openad_pn2_partial.t7',device)
        rows,negative=ref.load_rows(a.assets,part,manifest,audit=a.stage!='smoke',out=out,
                                    limit=2 if a.stage=='smoke' else None)
        adapters=load(a,[e for e,_ in settings],device)
        table,ct=evaluate(rows,negative,model,text,normalize,device,adapters,settings,out,smoke=a.stage=='smoke')
        data['objects']=len(rows)
        if a.stage=='smoke':
            data['engineering_only']=True
        else:
            data.update(results=table,predictions_sha256=sha(out/'predictions.npz'),
                        paired_counts_sha256=sha(out/'paired_counts.npz'))
            base=table['baseline']
            if a.stage=='development':
                pick=select(table)
                data['selected_candidate']=list(pick) if pick is not None else None
                ladder=[]
                for e,offset in settings:
                    row=table[key((e,offset))]
                    ladder.append({'epoch':e,'background_offset':offset,'qualifies':qualifies(row,base),
                                   'selected':(e,offset)==pick,
                                   **{m+'_change_pp':100*(row[m]-base[m]) for m in
                                      ('miou_18','background_point_fpr','any_foreground_recall')}})
                ladder.sort(key=lambda r:(not r['qualifies'],-r['miou_18_change_pp'],r['background_point_fpr_change_pp']))
                ref.csv_rows(out/'leaderboard.csv',ladder)
                print('Locked candidate (epoch, offset):',data['selected_candidate'],flush=True)
            else:
                name=key(choice)
                ci=paired_intervals(ct['baseline'],ct[name])
                row=table[name]
                passes=(ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
                guard=(row['any_foreground_recall']>=base['any_foreground_recall']-RECALL_LIMIT-1e-12)
                data.update(paired_95_intervals=ci,joint_interval_criterion_met=passes,
                            recall_guardrail_met=guard,all_three_targets_met=passes and guard,
                            recall_interval_above_minus_2pp=bool(ci['foreground_recall_difference'][0]>=-.02))
                print('Paired intervals:',ci,'All three targets:',passes and guard,flush=True)
        ref.save_json(out/'run.json',dict(record,status='complete',**data))
    except Exception as exc:
        ref.save_json(out/'run.json',dict(record,status='failed',error=str(exc)))
        raise


if __name__=='__main__': main()
