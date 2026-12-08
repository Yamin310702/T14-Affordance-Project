"""Verify E24's exported T4 evidence with reviewed local code and input identities."""
import csv
import hashlib
import itertools
import json
import shutil
import sys
import zipfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

OUT=Path(__file__).resolve().parent
ROOT=OUT.parents[1]
CODE=ROOT/'colab/e24/recall'
sys.path[:0]=[str(CODE),str(ROOT/'output/e22')]
import run_recall as run
from analyze_e22_results import same
from metrics import sha

ARCH=ROOT/'research_archive/2026-11-21/E24_recall_T4'
ASSETS=OUT/'T14-E24-recall-assets'
NAMES=['T14-E24-recall-20261120-200759-evidence-'+s+'.zip'
       for s in ('202057-659571','203012-684378')]


def main():
    copies=ARCH/'source_zips'
    copies.mkdir(parents=True,exist_ok=True)
    ev=ARCH/'evidence'
    ev.mkdir(exist_ok=True)
    exports,maps=[],[]
    for i,name in enumerate(NAMES):
        source=Path('/Users/yaminmyataung/Downloads')/name
        target=copies/name
        if not target.exists():shutil.copy2(source,target)
        assert sha(source)==sha(target)
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
            names=z.namelist()
            assert len(names)==len(set(names))
            assert {n.split('/')[0] for n in names if n.endswith('/run.json') and not n.startswith('lock/')}==(
                {'smoke','development'} if i==0 else {'smoke','development','confirmation'})
            digests={}
            for n in names:
                p=Path(n)
                assert not p.is_absolute() and '..' not in p.parts and not n.endswith('/')
                digests[n]=hashlib.sha256(z.read(n)).hexdigest()
                if i==1:z.extract(n,ev)
        maps.append(digests)
        exports.append({'archive':name,'sha256':sha(target),'files':len(names)})
    changed=[name for name,digest in maps[0].items() if maps[1].get(name)!=digest]
    assert changed==['logs/align_e23_cuda_packages.log']
    with zipfile.ZipFile(copies/NAMES[0]) as earlier, zipfile.ZipFile(copies/NAMES[1]) as later:
        assert later.read(changed[0]).startswith(earlier.read(changed[0]))
    assert all(maps[1].get(name)==digest for name,digest in maps[0].items() if name not in changed)
    r=run.ref.read_json
    records={s:r(ev/s/'run.json') for s in ('smoke','development','confirmation')}
    ident=records['smoke']['identity']
    for s,row in records.items():
        assert row['status']=='complete' and row['stage']==s and row['identity']==ident
    assert ident['gpu']=='Tesla T4' and ident['torch']=='2.5.1+cu121' and ident['numpy']=='1.26.4'
    assert sha(ev/'pip-freeze.txt')==ident['pip_freeze_sha256']
    assert 'Real T4 CUDA and imports OK' in (ev/'logs/validate_real_t4.log').read_text()
    for name,d in (ident['helpers']|ident['e24_helpers']).items():
        p=CODE/name if (CODE/name).is_file() else ROOT/'colab/e22'/name
        assert sha(ev/'code'/name)==sha(p)==d,name
    staging=r(ev/'staging_manifest.json')
    assert staging['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
    for name,d in staging['helper_files'].items():
        p=CODE/name if (CODE/name).is_file() else ROOT/'colab/e22'/name
        assert sha(p)==sha(ev/'code'/name)==d
    for rel,d in ident['model_python_files'].items():
        raw=(ROOT/'research_archive/2026-10-05/code/openad'/rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==staging['archived_files'][rel]
        if rel in ('models/openad_pn2.py','models/openad_dgcnn.py'):
            target=b'self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
            assert raw.count(target)==1
            raw=raw.replace(target,target+b'\n        self.clip_model.float()  # Explicit float32 policy for E22 CUDA')
        assert hashlib.sha256(raw).hexdigest()==d==staging['staged_files'][rel]
    a=SimpleNamespace(assets=ASSETS,repo=ROOT/'output/e22/validation_preflight/OpenAD',device='cpu')
    manifest,checked=run.verify(a,'confirmation')
    assert ident['manifest']==sha(ASSETS/'split_manifest.json')==sha(OUT/'E24_Recall_Split_Manifest.json')
    expected=r(CODE/'validation_assets.json')
    union={}
    for s in ('development','confirmation'):
        verified=r(ev/f'{s}_assets_verified.json')
        selected={k:v for k,v in expected.items() if k.startswith('confirmation/')==(s=='confirmation')}
        same(selected,verified)
        union.update(verified)
    same(expected,union)
    assert sha(ev/'split_manifest.json')==ident['manifest']
    original_manifest=r(ROOT/'output/e23/E23_split_manifest.json')
    excluded=set(original_manifest['prior_ids_excluded_from_evaluation'])
    for group in original_manifest['splits'].values(): excluded.update(group['shape_ids'])
    assert excluded==set(manifest['excluded_confirmation_objects']) and len(excluded)==5378
    assert manifest['splits']['development']['shape_ids']==original_manifest['splits']['development']['shape_ids']
    assert not set(manifest['splits']['confirmation']['shape_ids'])&excluded
    source=ROOT/'research_archive/2026-11-17/E23_matched_comparison_T4/evidence'
    for n in expected:
        if n.startswith('lock/'):
            assert sha(ev/n)==expected[n]['sha256']==sha(source/n.removeprefix('lock/'))
    assert checked['checkpoint_hashes']==ident['checkpoint_hashes'] and len(checked['checkpoint_hashes'])==9
    assert checked['e23_confirmation_sha256']==ident['e23_confirmation_sha256']
    assert records['smoke']['objects']==2 and records['smoke']['engineering_only']
    smoke_hash=sha(ev/'smoke/run.json')
    for s in ('development','confirmation'):
        assert records[s]['smoke_record_sha256']==smoke_hash
    assert records['confirmation']['development_record_sha256']==sha(ev/'development/run.json')
    dev,conf=records['development'],records['confirmation']
    winner=run.select(dev['results'])
    assert winner is not None and list(winner)==dev['selected_candidate']==conf['selected_candidate']
    analyses={}
    for s,n in (('development',400),('confirmation',800)):
        folder=ev/s
        record=records[s]
        assert record['objects']==n
        for name in ('predictions','paired_counts'):
            assert sha(folder/(name+'.npz'))==record[name+'_sha256']
        scratch=ARCH/('audit_'+s)
        scratch.mkdir(exist_ok=True)
        rows,negative=run.ref.load_rows(ASSETS,s,manifest,audit=True,out=scratch)
        same(r(scratch/'label_audit.json'),r(folder/'label_audit.json'))
        if (scratch/'annotation_conflicts.csv').exists():
            assert sha(scratch/'annotation_conflicts.csv')==sha(folder/'annotation_conflicts.csv')
        ids=manifest['splits'][s]['shape_ids']
        gt=np.stack([run.ref.labels(row).ravel() for row in rows])
        candidates=list(itertools.product(run.EPOCHS,run.OFFSETS)) if s=='development' else list(dict.fromkeys((run.UNADJUSTED,winner)))
        names={'baseline',*(run.key(c) for c in candidates)}
        table,counts,actions,wrong={},{},{},{}
        with np.load(folder/'predictions.npz',allow_pickle=False) as p, np.load(folder/'paired_counts.npz',allow_pickle=False) as ct:
            assert set(p.files)==names|{'shape_ids','gt','negative'} and set(ct.files)==names|{'shape_ids'}
            assert p['shape_ids'].tolist()==ct['shape_ids'].tolist()==ids
            np.testing.assert_array_equal(p['gt'],gt)
            np.testing.assert_array_equal(p['negative'],negative)
            for key in record['results']:
                pred=p[key]
                assert pred.shape==gt.shape and pred.dtype==np.uint8 and np.all(pred<=18)
                table[key],actions[key],counts[key]=run.ref.summarize(gt,pred,negative,ids)
                np.testing.assert_array_equal(counts[key],ct[key])
                with (folder/f'{key}_per_action.csv').open() as f:
                    assert list(csv.DictReader(f))==[
                        {k:'' if v is None else str(v) for k,v in row.items()} for row in actions[key]]
                if key!='baseline':table[key]['point_transitions']=run.ref.compare(gt,p['baseline'],pred)
                wrong[key]=int(((gt<18)&(pred<18)&(pred!=gt)).sum())
            if s=='development':
                # Reuse of E23 development is declared: its zero-offset results
                # and all three original ensemble label maps must reproduce exactly.
                oldp=source/'development/predictions.npz'
                with np.load(oldp,allow_pickle=False) as prev:
                    assert prev['shape_ids'].tolist()==ids
                    for e in run.EPOCHS:np.testing.assert_array_equal(p[run.key((e,0.))],prev[f'e22_style_e{e}'])
                    np.testing.assert_array_equal(p['baseline'],prev['baseline'])
            else:
                raw=p[run.key(run.UNADJUSTED)]
                recovered=p[run.key(winner)]
                if winner[0]==run.UNADJUSTED[0]:
                    assert np.all((raw==18)|(recovered==raw))
                    recovery={'correct_foreground_restored':int(((raw==18)&(gt<18)&(recovered==gt)).sum()),
                              'background_false_alarms_restored':int(((raw==18)&(gt==18)&(recovered<18)).sum()),
                              'incorrect_foreground_restored':int(((raw==18)&(gt<18)&(recovered<18)&(recovered!=gt)).sum())}
        same(table,record['results'])
        analyses[s]={'results':table,'per_action':actions,'wrong_action_totals':wrong,
                     'label_audit':r(folder/'label_audit.json')}
        if s=='development':
            assert run.select(table)==winner
            with (folder/'leaderboard.csv').open() as f:leaderboard=list(csv.DictReader(f))
            assert len(leaderboard)==24
            for line in leaderboard:
                c=(int(line['epoch']),float(line['background_offset']))
                row=table[run.key(c)]
                assert line['qualifies']==str(run.qualifies(row,table['baseline']))
                assert line['selected']==str(c==winner)
                for k in ('miou_18','background_point_fpr','any_foreground_recall'):
                    same(float(line[k+'_change_pp']),100*(row[k]-table['baseline'][k]))
        else:
            key=run.key(winner)
            ci=run.paired_intervals(counts['baseline'],counts[key])
            same(ci,record['paired_95_intervals'])
            b,c=table['baseline'],table[key]
            joint=bool(ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
            guard=bool(c['any_foreground_recall']>=b['any_foreground_recall']-.02-1e-12)
            assert joint==conf['joint_interval_criterion_met']
            assert guard==conf['recall_guardrail_met']
            assert (joint and guard)==conf['all_three_targets_met']
            assert (ci['foreground_recall_difference'][0]>=-.02)==conf['recall_interval_above_minus_2pp']
    analyses.update(selected_candidate=list(winner),paired_95_intervals=ci,
                    recovery_vs_unadjusted=recovery,all_three_targets_met=joint and guard,
                    recall_interval_above_minus_2pp=ci['foreground_recall_difference'][0]>=-.02)
    verification={'status':'verified_saved_T4_evidence','exports':exports,'same_run_results_unchanged_between_exports':True,
                  'appended_setup_log':'align_e23_cuda_packages.log; reinstalled requirements were already satisfied',
                  'input_source_and_nine_weight_hashes_verified':True,'lock_chain_verified':True,
                  'development_canonical_and_zero_offset_predictions_match_E23':True,
                  'all_candidate_counts_metrics_negative_masks_and_bootstraps_recomputed':True,
                  'new_model_inference':False,'official_validation_evaluated':False}
    for target,an,ve in ((OUT,'E24_Recall_Analysis.json','E24_Recall_Verification.json'),
                         (ARCH,'ANALYSIS.json','VERIFICATION.json')):
        run.ref.save_json(target/an,analyses)
        run.ref.save_json(target/ve,verification)
    shutil.copy2(ev/'development/leaderboard.csv',OUT/'E24_Recall_Development_Leaderboard.csv')
    print('Verified candidate:',winner,'all three:',joint and guard,'intervals:',ci,flush=True)
    print('Recovery vs unadjusted:',recovery,flush=True)


if __name__=='__main__':main()
