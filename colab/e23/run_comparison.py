"""Matched per-seed T4 comparisons and one locked confirmation."""
import argparse
import hashlib
import json
import shutil
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
if (HERE.parent/'e22').is_dir():
    sys.path.insert(0,str(HERE.parent/'e22'))
import run_e22 as ref
from adapter import class_weights, logits
from metrics import LABELS, intervals, sha
from techniques import METHODS, SEEDS, queries, scores, loss_for

PHASES = {'adapter_train':1200,'development':400,'confirmation':800}
HELPERS = ('run_comparison.py','objective.py','techniques.py','run_e22.py','adapter.py',
           'audit_labels.py','e19_geometry.py','metrics.py','comparison_assets.json','COMPARISON_PROTOCOL.md')


def info(a):
    setting = ref.identity(a)
    extra = {}
    for n in HELPERS:
        path = HERE/n
        if not path.is_file():
            path=HERE.parent/'e22'/n
        extra[n]=sha(path)
    return {**setting,'comparison_helpers':extra}


def verify(a, part):
    expected=ref.read_json(HERE/'comparison_assets.json')
    for n,record in expected.items():
        if '/' not in n or n.startswith(part+'/'):
            p=a.assets/n
            if p.stat().st_size!=record['bytes'] or sha(p)!=record['sha256']:
                raise ValueError('Input identity mismatch: '+n)
    m=ref.read_json(a.assets/'split_manifest.json')
    old=set(m['prior_ids_excluded_from_evaluation'])
    allowed=set(m['prior_e22_training_ids_allowed_only_in_adapter_training'])
    if len(old)!=3100 or len(allowed)!=1000 or not allowed<=old or m['labels']!=LABELS:
        raise ValueError('Unexpected split exclusions or class slots.')
    seen=set()
    for name,n in PHASES.items():
        record=m['splits'][name]
        ids=record['shape_ids']
        if (len(ids)!=n or len(set(ids))!=n or ids!=sorted(ids) or record['views']!=4*n
                or set(ids)&seen or set(ids)&(old-allowed if name=='adapter_train' else old)):
            raise ValueError('Bad split manifest: '+name)
        seen.update(ids)
    if part=='adapter_train':
        teacher=ref.read_json(a.assets/'teacher_record.json')
        if teacher['selected_epoch']!=5 or sha(a.assets/'teacher_epoch_5.pt')!=teacher['selected_weights_sha256']:
            raise ValueError('Teacher lock does not match epoch 5.')
    return m


def fresh(device, seed):
    torch.manual_seed(seed)
    return ref.ResidualAdapter().to(device)


def fit_pair(x,y,text,scale,adapter,optimizer,weights,method,teacher):
    optimizer.zero_grad(set_to_none=True)
    out=scores(adapter,x,text,scale,method)
    loss=loss_for(method,out,y,weights,teacher)
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss: '+method)
    loss.backward()
    optimizer.step()
    return float(loss.detach())


def train(a, out, rows, model, texts, normalize, device):
    y=np.stack([ref.labels(row) for row in rows])
    support=np.bincount(y.ravel(),minlength=19)
    weights=class_weights(support,device)
    path=out/'train_features.npy'
    need=len(rows)*int(np.prod(ref.SHAPE))*4
    if shutil.disk_usage(out).free<need+(2<<30):
        raise OSError('Need about 20.2 GB for frozen features plus 2 GiB headroom.')
    cache=np.lib.format.open_memmap(path,mode='w+',dtype=np.float32,shape=(len(rows),*ref.SHAPE))
    for i,row in enumerate(rows):
        cache[i]=ref.extract(row,model,normalize,device).cpu().numpy()
        if (i+1)%100==0: print('Frozen features:',i+1,'/',len(rows),flush=True)
    cache.flush()
    teacher=fresh(device,SEEDS[0]).eval().requires_grad_(False)
    teacher.load_state_dict(torch.load(a.assets/'teacher_epoch_5.pt',map_location=device,weights_only=True),strict=True)
    scale=model.logit_scale.detach()
    progress=[]
    artifacts={}
    for seed in SEEDS:
        # All six adapters share exact initial weights and per-epoch object order.
        adapters={m:fresh(device,seed) for m in METHODS}
        opts={m:ref.optimizer(adapters[m]) for m in METHODS}
        rng=np.random.default_rng(seed)
        for epoch in range(1,11):
            sums={m:0. for m in METHODS}
            start=time.monotonic()
            for ordinal,idx in enumerate(rng.permutation(len(rows))):
                f=torch.from_numpy(cache[idx]).to(device)
                target=torch.from_numpy(y[idx]).to(device=device,dtype=torch.long)
                with torch.no_grad():
                    distill=logits(teacher(f),texts[0],scale)
                for m in METHODS:
                    text=texts[(ordinal+epoch-1)%3] if m=='language' else texts[0]
                    sums[m]+=fit_pair(f,target,text,scale,adapters[m],opts[m],weights,m,
                                      distill if m=='distillation' else None)
            if epoch in ref.EPOCHS:
                for m in METHODS:
                    key=f'{m}_{seed}_{epoch}'
                    file=out/(key+'.pt')
                    torch.save(adapters[m].state_dict(),file)
                    artifacts[key]={'name':file.name,'sha256':sha(file)}
            row={'seed':seed,'epoch':epoch,'seconds':time.monotonic()-start,
                 'mean_loss':{m:x/len(rows) for m,x in sums.items()}}
            progress.append(row)
            ref.save_json(out/'progress.json',progress)
            print(row,flush=True)
    del cache
    path.unlink()
    return {'training_objects':len(rows),'checkpoints':artifacts,'epochs':progress,'class_counts':support.tolist()}


def qualifies(row, base):
    return row['miou_18']>base['miou_18'] and row['background_point_fpr']<base['background_point_fpr']


def selection(table):
    baseline=table['baseline']
    chosen={}
    for m in METHODS:
        candidates=[e for e in ref.EPOCHS if qualifies(table[f'{m}_e{e}'],baseline)]
        best=min(candidates,key=lambda e:(-table[f'{m}_e{e}']['miou_18'],
                                         table[f'{m}_e{e}']['background_point_fpr'],e),default=None)
        chosen[m]=best
    eligible=[m for m in METHODS if chosen[m] is not None]
    return chosen,min(eligible,key=lambda m:(-table[f'{m}_e{chosen[m]}']['miou_18'],
                                            table[f'{m}_e{chosen[m]}']['background_point_fpr'],m),default=None)


def evaluate(a,out,rows,negative,model,texts,normalize,device,training,choices):
    entries={}
    for method,epochs in choices.items():
        for epoch in epochs:
            members=[]
            for seed in SEEDS:
                key=f'{method}_{seed}_{epoch}'
                entry=training['checkpoints'][key]
                p=a.run/'train'/(key+'.pt')
                if entry['name']!=p.name or sha(p)!=entry['sha256']:
                    raise ValueError('Checkpoint identity changed: '+key)
                adapter=fresh(device,seed)
                adapter.load_state_dict(torch.load(p,map_location=device,weights_only=True),strict=True)
                members.append(adapter.eval())
            entries[f'{method}_e{epoch}']=(method,members)
    pred={}
    targets=[]
    # Development compares canonical inputs only. Test alternate wording after lock.
    prompt_indices=(0,) if a.stage=='development' else (0,3,4)
    with torch.no_grad():
        for i,row in enumerate(rows,1):
            f=ref.extract(row,model,normalize,device)
            targets.append(ref.labels(row).ravel())
            def save(key,s):
                if not torch.isfinite(s).all(): raise ValueError('Nonfinite predictions: '+key)
                pred.setdefault(key,[]).append(s.argmax(-1).cpu().numpy().astype(np.uint8).ravel())
            for j in prompt_indices:
                text=texts[j]
                tag='' if j==0 else f'_prompt{j}'
                save('baseline'+tag,logits(f,text,model.logit_scale))
                for key,(method,members) in entries.items():
                    all_scores=[scores(m,f,text,model.logit_scale,method) for m in members]
                    save(key+tag,torch.stack(all_scores).mean(0))
                    if a.stage=='confirmation' and j==0:
                        for seed,s in zip(SEEDS,all_scores): save(f'{key}_seed{seed}',s)
            if i%100==0: print('Scored objects:',i,'/',len(rows),flush=True)
    ids=np.array([str(r['shape_id']) for r in rows])
    gt=np.stack(targets)
    pp={k:np.stack(v) for k,v in pred.items()}
    table,by_object={},{}
    for k,v in pp.items():
        table[k],detail,by_object[k]=ref.summarize(gt,v,negative,ids)
        if '_prompt' not in k and '_seed' not in k:
            if k!='baseline': table[k]['point_transitions']=ref.compare(gt,pp['baseline'],v)
            ref.csv_rows(out/f'{k}_per_action.csv',detail)
    np.savez_compressed(out/'predictions.npz',shape_ids=ids,gt=gt,negative=negative,**pp)
    np.savez_compressed(out/'paired_counts.npz',shape_ids=ids,**by_object)
    return table,by_object


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--stage',choices=('smoke','train','development','confirmation'),required=True)
    p.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    for item in ('assets','repo','run'): p.add_argument('--'+item,type=Path,required=True)
    a=p.parse_args()
    if a.device=='cpu' and a.stage!='smoke': p.error('CPU only for engineering smoke.')
    if a.device=='cuda' and (not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name()):
        raise RuntimeError('Real T4 required.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False
    part='adapter_train' if a.stage in ('smoke','train') else a.stage
    match=info(a)
    data={}
    if a.stage=='train':
        smoke_path,smoke=ref.read_stage(a.run,'smoke',match)
        if smoke.get('checks')!=list(METHODS):
            raise ValueError('All T4 smoke checks must pass first.')
        data['smoke_record_sha256']=sha(smoke_path)
    if a.stage in ('development','confirmation'):
        path,training=ref.read_stage(a.run,'train',match)
        data['training_record_sha256']=sha(path)
    if a.stage=='confirmation':
        dev_path,locked=ref.read_stage(a.run,'development',match)
        choices,winner=selection(locked['results'])
        if (choices!=locked['selected_epochs'] or winner!=locked['winner'] or winner is None
                or locked['training_record_sha256']!=data['training_record_sha256']):
            raise ValueError('No eligible winner or lock differs. Do not inspect confirmation.')
        data.update(development_record_sha256=sha(dev_path),winner=winner,selected_epoch=choices[winner])
    manifest=verify(a,part)
    out=a.run/a.stage
    out.mkdir(parents=True,exist_ok=False)
    record={'experiment':'E23_matched_comparison','stage':a.stage,'status':'started','identity':match}
    ref.save_json(out/'run.json',record)
    try:
        device=torch.device(a.device)
        model,text,normalize,encoder=ref.setup_model(a.repo,a.assets/'best_model_openad_pn2_partial.t7',device)
        with torch.no_grad():
            texts=[text]+[encoder(q) for q in queries()[1:]]
        rows,negative=ref.load_rows(a.assets,part,manifest,audit=a.stage in ('development','confirmation'),
                                    out=out,limit=2 if a.stage=='smoke' else None)
        if a.stage=='smoke':
            frozen=(ref.state_digest(model),ref.state_digest(encoder))
            teacher=fresh(device,SEEDS[0]).eval().requires_grad_(False)
            teacher.load_state_dict(torch.load(a.assets/'teacher_epoch_5.pt',map_location=device,weights_only=True),strict=True)
            for row in rows:
                f=ref.extract(row,model,normalize,device)
                y=torch.from_numpy(ref.labels(row)).to(device=device,dtype=torch.long)
                with torch.no_grad():
                    t=logits(teacher(f),text,model.logit_scale)
                for m in METHODS:
                    ad=fresh(device,SEEDS[0])
                    variant=texts[1] if m=='language' else text
                    with torch.no_grad():
                        assert torch.equal(scores(ad,f,variant,model.logit_scale,m),logits(f,variant,model.logit_scale))
                    start=ref.state_digest(ad)
                    fit_pair(f,y,variant,model.logit_scale,ad,ref.optimizer(ad),torch.ones(19,device=device),m,
                             t if m=='distillation' else None)
                    if start==ref.state_digest(ad) or not all(p.grad is not None and torch.isfinite(p.grad).all() for p in ad.parameters()):
                        raise ValueError('Smoke adapter did not update cleanly: '+m)
            assert frozen==(ref.state_digest(model),ref.state_digest(encoder)) and all(p.grad is None for mod in (model,encoder) for p in mod.parameters())
            data.update(objects=len(rows),checks=list(METHODS),engineering_only=True)
        elif a.stage=='train':
            data.update(train(a,out,rows,model,texts,normalize,device))
        else:
            if a.stage=='development':
                candidates={m:ref.EPOCHS for m in METHODS}
            else:
                candidates={winner:(choices[winner],)}
                # Always include the matched E22-style comparator, even if its best
                # mIoU checkpoint did not qualify jointly on development.
                comparison_epoch=choices['e22_style']
                if comparison_epoch is None:
                    comparison_epoch=min(ref.EPOCHS,key=lambda e:(-locked['results'][f'e22_style_e{e}']['miou_18'],
                              locked['results'][f'e22_style_e{e}']['background_point_fpr'],e))
                candidates['e22_style']=(comparison_epoch,)
            table,ct=evaluate(a,out,rows,negative,model,texts,normalize,device,training,candidates)
            data.update(objects=len(rows),results=table,predictions_sha256=sha(out/'predictions.npz'),
                        paired_counts_sha256=sha(out/'paired_counts.npz'))
            if a.stage=='development':
                choices,winner=selection(table)
                data.update(selected_epochs=choices,winner=winner)
                leaderboard = []
                for m in METHODS:
                    for epoch in ref.EPOCHS:
                        k=f'{m}_e{epoch}'
                        b,r=table['baseline'],table[k]
                        leaderboard.append({'method':m,'epoch':epoch,'qualifies':qualifies(r,b),
                            'selected_overall':m==winner and epoch==choices[m],
                            **{metric:r[metric] for metric in ('miou_18','background_point_fpr','any_foreground_recall')},
                            **{metric+'_delta_pp':100*(r[metric]-b[metric]) for metric in
                               ('miou_18','background_point_fpr','any_foreground_recall')}})
                leaderboard.sort(key=lambda r:(not r['qualifies'],-r['miou_18'],r['background_point_fpr'],r['method'],r['epoch']))
                ref.csv_rows(out/'leaderboard.csv',leaderboard)
                for r in leaderboard:
                    print(r['method'],r['epoch'], 'mIoU, FPR deltas (pp):',
                          round(r['miou_18_delta_pp'],3),round(r['background_point_fpr_delta_pp'],3),flush=True)
                print('Development winner:',winner,choices,flush=True)
            else:
                key=f'{winner}_e{choices[winner]}'
                ci=intervals(ct['baseline'],ct[key])
                base,row=table['baseline'],table[key]
                seed_wins=sum(qualifies(table[f'{key}_seed{s}'],base) for s in SEEDS)
                joint=bool(ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
                practical=bool(joint and row['miou_18']-base['miou_18']>=.005
                               and row['background_point_fpr']-base['background_point_fpr']<=-.01
                               and row['any_foreground_recall']-base['any_foreground_recall']>=-.02 and seed_wins>=2)
                comp=f'e22_style_e{comparison_epoch}'
                data.update(paired_95_intervals=ci,joint_interval_criterion_met=joint,
                            stability_rule_met=practical,seed_joint_point_estimate_wins=seed_wins,
                            matched_e22_style_epoch=comparison_epoch,
                            winner_vs_e22_style_intervals=intervals(ct[comp],ct[key]) if comp!=key else None)
                print('Locked result:',key,row,'vs canonical',base,ci,'stability:',practical,flush=True)
        ref.save_json(out/'run.json',dict(record,status='complete',**data))
        print(a.stage,'complete',flush=True)
    except Exception as exc:
        ref.save_json(out/'run.json',dict(record,status='failed',error=str(exc)))
        raise


if __name__=='__main__':
    main()
