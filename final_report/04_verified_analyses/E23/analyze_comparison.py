"""Verify E23 T4 archives and recompute locked results using local code only."""
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CODE = ROOT/'colab/e23'
sys.path[:0] = [str(CODE),str(ROOT/'output/e22')]
from analyze_e22_results import same
import run_comparison as run
from metrics import CHECKPOINT_SHA, LABELS, intervals, sha

ARCH = ROOT/'research_archive/2026-11-17/E23_matched_comparison_T4'
INPUT = OUT/'T14-E23-comparison-assets'
NAMES = ['T14-E23-comparison-20261117-014947-evidence-'+suffix+'.zip'
         for suffix in ('025251-278315','025703-174594','030146-794215')]


def main():
    zips = ARCH/'source_zips'
    ev = ARCH/'evidence'
    zips.mkdir(parents=True,exist_ok=True)
    ev.mkdir(exist_ok=True)
    snapshots, exports = [], []
    stages = ('smoke','train','development','confirmation')
    for i,name in enumerate(NAMES):
        source = Path('/Users/yaminmyataung/Downloads')/name
        saved = zips/name
        if not saved.exists():
            shutil.copy2(source,saved)
        assert sha(source)==sha(saved)
        with zipfile.ZipFile(saved) as z:
            assert z.testzip() is None
            names = z.namelist()
            assert len(names)==len(set(names))
            assert {p.split('/')[0] for p in names if p.endswith('/run.json')}==set(stages[:i+2])
            digest = {}
            for n in names:
                path=Path(n)
                assert not path.is_absolute() and '..' not in path.parts and not n.endswith('/')
                digest[n]=hashlib.sha256(z.read(n)).hexdigest()
                if i==2:
                    z.extract(n,ev)
            snapshots.append(digest)
        exports.append({'name':name,'sha256':sha(saved),'stages':list(stages[:i+2])})
    for earlier,later in zip(snapshots,snapshots[1:]):
        assert earlier.items()<=later.items()
    r=run.ref.read_json
    rec={s:r(ev/s/'run.json') for s in stages}
    ident=rec['train']['identity']
    for s,row in rec.items():
        assert row['stage']==s and row['status']=='complete' and row['identity']==ident
    assert ident['checkpoint']==CHECKPOINT_SHA and ident['gpu']=='Tesla T4'
    assert ident['torch']=='2.5.1+cu121' and ident['numpy']=='1.26.4'
    assert ident['pip_freeze_sha256']==sha(ev/'pip-freeze.txt')
    assert 'Real T4 CUDA and imports OK' in (ev/'logs/validate_real_t4.log').read_text()
    staging=r(ev/'staging_manifest.json')
    assert staging['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
    for name,digest in (ident['helpers']|ident['comparison_helpers']).items():
        source=CODE/name if (CODE/name).exists() else CODE.parent/'e22'/name
        assert sha(source)==sha(ev/'code'/name)==digest==staging['helper_files'][name],name
    for rel,digest in ident['model_python_files'].items():
        original=(ROOT/'research_archive/2026-10-05/code/openad'/rel).read_bytes()
        assert hashlib.sha256(original).hexdigest()==staging['archived_files'][rel]
        if rel in ('models/openad_pn2.py','models/openad_dgcnn.py'):
            target=b'self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
            assert original.count(target)==1
            original=original.replace(target,target+b'\n        self.clip_model.float()  # Explicit float32 policy for E22 CUDA')
        assert hashlib.sha256(original).hexdigest()==digest==staging['staged_files'][rel]
    expected=r(CODE/'comparison_assets.json')
    assets=r(ev/'asset_verification.json')
    assert assets.keys()==expected.keys()
    for name,spec in expected.items():
        assert all(assets[name][k]==v for k,v in spec.items())
        assert sha(INPUT/name)==spec['sha256'] and (INPUT/name).stat().st_size==spec['bytes']
    from types import SimpleNamespace
    manifest=run.verify(SimpleNamespace(assets=INPUT),'adapter_train')
    assert sha(INPUT/'split_manifest.json')==sha(OUT/'E23_split_manifest.json')==ident['manifest']
    smoke,train,dev,conf=(rec[s] for s in stages)
    assert smoke['objects']==2 and smoke['checks']==list(run.METHODS) and smoke['engineering_only']
    assert train['smoke_record_sha256']==sha(ev/'smoke/run.json')
    assert dev['training_record_sha256']==conf['training_record_sha256']==sha(ev/'train/run.json')
    assert conf['development_record_sha256']==sha(ev/'development/run.json')
    assert [(p['seed'],p['epoch']) for p in train['epochs']]==[(s,e) for s in run.SEEDS for e in range(1,11)]
    same(train['epochs'],r(ev/'train/progress.json'))
    rows,_=run.ref.load_rows(INPUT,'adapter_train',manifest)
    assert len(rows)==train['training_objects']==1200
    support=np.bincount(np.concatenate([run.ref.labels(row).ravel() for row in rows]),minlength=19)
    assert support.tolist()==train['class_counts']
    del rows
    checkpoints={f'{m}_{s}_{e}' for m in run.METHODS for s in run.SEEDS for e in run.ref.EPOCHS}
    assert set(train['checkpoints'])==checkpoints
    for key,v in train['checkpoints'].items():
        assert v['name']==key+'.pt' and sha(ev/'train'/v['name'])==v['sha256']
    choices,winner=run.selection(dev['results'])
    assert choices==dev['selected_epochs'] and winner==dev['winner']==conf['winner']
    key=f'{winner}_e{choices[winner]}'
    assert choices[winner]==conf['selected_epoch']
    comparison=f"e22_style_e{conf['matched_e22_style_epoch']}"
    dev_conditions={'baseline',*(f'{m}_e{e}' for m in run.METHODS for e in run.ref.EPOCHS)}
    locked={'baseline',key,comparison}
    confirm_conditions=locked | {f'{k}_prompt{j}' for k in locked for j in (3,4)} | {
        f'{k}_seed{s}' for k in (key,comparison) for s in run.SEEDS}
    analysis={}
    for stage,n,conditions in [('development',400,dev_conditions),('confirmation',800,confirm_conditions)]:
        sub=ev/stage
        assert rec[stage]['objects']==n
        for f in ('predictions','paired_counts'):
            assert sha(sub/(f+'.npz'))==rec[stage][f+'_sha256']
        scratch=ARCH/('audit_'+stage)
        scratch.mkdir(exist_ok=True)
        rows,negative=run.ref.load_rows(INPUT,stage,manifest,audit=True,out=scratch)
        same(r(scratch/'label_audit.json'),r(sub/'label_audit.json'))
        if (scratch/'annotation_conflicts.csv').exists():
            assert sha(scratch/'annotation_conflicts.csv')==sha(sub/'annotation_conflicts.csv')
        gt=np.stack([run.ref.labels(row).ravel() for row in rows])
        ids=manifest['splits'][stage]['shape_ids']
        table,actions,counts,wrong={},{},{},{}
        with np.load(sub/'predictions.npz',allow_pickle=False) as p, np.load(sub/'paired_counts.npz',allow_pickle=False) as ct:
            assert set(p.files)==conditions|{'gt','shape_ids','negative'}
            assert set(ct.files)==conditions|{'shape_ids'}
            assert p['shape_ids'].tolist()==ct['shape_ids'].tolist()==ids
            np.testing.assert_array_equal(p['gt'],gt)
            np.testing.assert_array_equal(p['negative'],negative)
            baseline=p['baseline']
            for k in rec[stage]['results']:
                pred=p[k]
                assert pred.shape==gt.shape and pred.dtype==np.uint8 and np.all(pred<=18)
                table[k],actions[k],counts[k]=run.ref.summarize(gt,pred,negative,ids)
                np.testing.assert_array_equal(counts[k],ct[k])
                if '_seed' not in k and '_prompt' not in k:
                    with (sub/f'{k}_per_action.csv').open() as f:
                        assert list(csv.DictReader(f))==[
                            {a:'' if b is None else str(b) for a,b in line.items()} for line in actions[k]]
                    wrong[k]=int(((gt<18)&(pred<18)&(gt!=pred)).sum())
                    if k!='baseline':
                        table[k]['point_transitions']=run.ref.compare(gt,baseline,pred)
        same(table,rec[stage]['results'])
        analysis[stage]={'results':table,'per_action':actions,'wrong_action_totals':wrong,
                         'label_audit':r(sub/'label_audit.json')}
        if stage=='development':
            assert run.selection(table)==(choices,winner)
            with (sub/'leaderboard.csv').open() as f:
                ladder=list(csv.DictReader(f))
            assert len(ladder)==18 and {(x['method'],int(x['epoch'])) for x in ladder}=={
                (m,e) for m in run.METHODS for e in run.ref.EPOCHS}
            for row in ladder:
                m,e=row['method'],int(row['epoch'])
                v,b=table[f'{m}_e{e}'],table['baseline']
                assert row['qualifies']==str(run.qualifies(v,b))
                assert row['selected_overall']==str(m==winner and e==choices[m])
                for metric in ('miou_18','background_point_fpr','any_foreground_recall'):
                    same(float(row[metric]),v[metric])
                    same(float(row[metric+'_delta_pp']),100*(v[metric]-b[metric]))
        else:
            ci=intervals(counts['baseline'],counts[key])
            same(ci,conf['paired_95_intervals'])
            joint=bool(ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
            row,b=table[key],table['baseline']
            seed_wins=sum(run.qualifies(table[f'{key}_seed{s}'],b) for s in run.SEEDS)
            stable=bool(joint and row['miou_18']-b['miou_18']>=.005
                        and row['background_point_fpr']-b['background_point_fpr']<=-.01
                        and row['any_foreground_recall']-b['any_foreground_recall']>=-.02 and seed_wins>=2)
            assert joint==conf['joint_interval_criterion_met'] and stable==conf['stability_rule_met']
            assert seed_wins==conf['seed_joint_point_estimate_wins']
            same(intervals(counts[comparison],counts[key]) if comparison!=key else None,
                 conf['winner_vs_e22_style_intervals'])
    analysis.update(winner=winner,selected_epochs=choices,paired_95_intervals=ci,
                    joint_interval_criterion_met=joint,stability_rule_met=stable,
                    seed_joint_point_estimate_wins=seed_wins,
                    epoch_time_seconds=sum(p['seconds'] for p in train['epochs']))
    verification={'status':'verified_saved_T4_evidence','exports':exports,'same_run_snapshots':True,
                  'lock_chain_verified':True,'checkpoint_count':len(checkpoints),
                  'input_and_model_source_hashes_verified':True,'label_audits_and_counts_recomputed':True,
                  'scores_selection_intervals_and_stability_recomputed':True,'new_model_inference':False}
    for out,an,ve in ((OUT,'E23_T4_Analysis.json','E23_T4_Verification.json'),
                      (ARCH,'ANALYSIS.json','VERIFICATION.json')):
        run.ref.save_json(out/an,analysis)
        run.ref.save_json(out/ve,verification)
    shutil.copy2(ev/'development/leaderboard.csv',OUT/'E23_Development_Leaderboard.csv')
    print('Verified:',winner,choices[winner],ci,'joint:',joint,'stability:',stable,'seed wins:',seed_wins)


if __name__=='__main__':
    main()
