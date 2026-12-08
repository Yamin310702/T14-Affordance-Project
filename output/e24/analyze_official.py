"""Recompute the locked E24 official-validation outcomes from verified exports."""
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
CODE = ROOT/'colab/e24/recall/official_validation'
sys.path[:0] = [str(CODE),str(ROOT/'output/e22')]
import run_official as run
from analyze_e22_results import same
from metrics import sha

ARCH = ROOT/'research_archive/2026-11-21/E24_official_T4'
ASSETS = OUT/'T14-E24-official-validation-assets'
NAMES = ['T14-E24-official-20261120-204907-evidence-'+s+'.zip'
         for s in ('210557-586684','211420-409376')]


def main():
    copies=ARCH/'source_zips'
    copies.mkdir(parents=True,exist_ok=True)
    ev=ARCH/'evidence'
    ev.mkdir(exist_ok=True)
    maps,exports=[],[]
    for i,name in enumerate(NAMES):
        source=Path('/Users/yaminmyataung/Downloads')/name
        target=copies/name
        if not target.exists():shutil.copy2(source,target)
        assert sha(source)==sha(target)
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
            names=z.namelist()
            assert len(names)==len(set(names))
            assert {p.split('/')[0] for p in names if p.endswith('/run.json') and not p.startswith('e24_lock/')}==(
                {'smoke_partial','smoke_full','partial'} if i==0 else {'smoke_partial','smoke_full','partial','full'})
            digests={}
            for n in names:
                p=Path(n)
                assert not p.is_absolute() and '..' not in p.parts and not n.endswith('/')
                digests[n]=hashlib.sha256(z.read(n)).hexdigest()
                if i==1:z.extract(n,ev)
        maps.append(digests)
        exports.append({'archive':name,'sha256':sha(target),'files':len(names)})
    changed=[p for p,v in maps[0].items() if maps[1].get(p)!=v]
    assert not changed,changed
    r=run.ref.read_json
    original=ROOT/'research_archive/2026-11-21/E24_recall_T4/evidence'
    expected=r(CODE/'official_assets.json')
    uploaded=r(ev/'asset_verification.json')
    assert uploaded.keys()==expected.keys()
    for rel,v in expected.items():
        assert all(uploaded[rel][k]==x for k,x in v.items())
        assert (ASSETS/rel).stat().st_size==v['bytes'] and sha(ASSETS/rel)==v['sha256']
        if rel.startswith('e24_lock/'):
            assert sha(ev/rel)==v['sha256']==sha(original/rel.removeprefix('e24_lock/'))
    lock=ev/'e24_lock'
    dev,conf=(r(lock/s/'run.json') for s in ('development','confirmation'))
    assert run.inspect_choice(dev,conf,sha(lock/'development/run.json'))==(10,.5)
    identity=conf['identity']
    assert sha(ev/'pip-freeze.txt')==identity['pip_freeze_sha256']
    assert sha(lock/'confirmation/run.json')==sha(original/'confirmation/run.json')
    assert sha(lock/'development/run.json')==sha(original/'development/run.json')
    assert 'Real T4 CUDA and imports OK' in (ev/'logs/validate_real_t4.log').read_text()
    staging=r(ev/'staging_manifest.json')
    assert staging['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
    for name,digest in staging['helper_files'].items():
        src=run.helper_path(name)
        assert sha(src)==sha(ev/'code'/name)==digest,name
    for rel,digest in identity['model_python_files'].items():
        raw=(ROOT/'research_archive/2026-10-05/code/openad'/rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==staging['archived_files'][rel]
        if rel in ('models/openad_pn2.py','models/openad_dgcnn.py'):
            mark=b'self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
            assert raw.count(mark)==1
            raw=raw.replace(mark,mark+b'\n        self.clip_model.float()  # Explicit float32 policy for E22 CUDA')
        assert hashlib.sha256(raw).hexdigest()==digest==staging['staged_files'][rel]
    weights={}
    train=r(lock/'lock/train/run.json')
    for seed in run.SEEDS:
        key=f'e22_style_{seed}_10'
        weight=sha(lock/'lock/train'/(key+'.pt'))
        assert weight==train['checkpoints'][key]['sha256']==identity['checkpoint_hashes'][key]
        weights[key]=weight
    for split in ('partial','full'):
        for stage,smoke in ((split,False),('smoke_'+split,True)):
            rec=r(ev/stage/'run.json')
            assert rec['status']=='complete' and rec['split']==split and rec['smoke_only'] is smoke
            n=2 if smoke else 2285
            assert rec['objects']==n and rec['views']==n*(4 if split=='partial' else 1)
            assert rec['device']=='cuda' and rec['gpu']=='Tesla T4'
            assert rec['torch']==identity['torch'] and rec['numpy']==identity['numpy']
            assert rec['runner_sha256']==sha(CODE/'run_official.py')
            assert rec['protocol_sha256']==sha(CODE/'OFFICIAL_PROTOCOL.md')
            for name,digest in rec['helpers'].items():assert sha(run.helper_path(name))==digest
            lk=rec['lock']
            assert lk['epoch']==10 and lk['offset']==.5 and lk['weight_hashes']==weights
            assert lk['e24_development_record_sha256']==sha(lock/'development/run.json')
            assert lk['e24_confirmation_record_sha256']==sha(lock/'confirmation/run.json')
            assert lk['assets']==expected and lk['model_python_files']==identity['model_python_files']
            assert lk['exact_e24_pip_inventory_match'] is True
            assert lk['actual_pip_freeze_sha256']==sha(ev/'pip-freeze.txt')
            if smoke: assert 'results' not in rec
            else: assert rec['smoke_record_sha256']==sha(ev/('smoke_'+split)/'run.json')
    sys.path.insert(0,str(ROOT/'research_archive/2026-10-05/code/openad'))
    from dataset import AffordNetDataset
    ds={s:AffordNetDataset(str(ASSETS/'data'),'val',partial=s=='partial') for s in ('partial','full')}
    presence,conflicts,_,audit=run.audit_annotations(ds['full'].all_data,ds['partial'].all_data,run.LABELS)
    assert audit['conflicting_object_action_pairs']==14
    analyses={}
    for split in ('partial','full'):
        sub=ev/split
        rec=r(sub/'run.json')
        same(audit,r(sub/'label_audit.json'))
        for name in ('predictions','paired_counts'):
            assert sha(sub/(name+'.npz'))==rec[name+'_sha256']
        grouped={}
        for row in ds[split].all_data:
            grouped.setdefault(str(row['shape_id']),[]).append(np.asarray(row['data_info']['label']).ravel())
        ids=sorted(grouped)
        gt=np.stack([np.concatenate(grouped[s]) for s in ids])
        neg=np.array([[run.is_negative(presence,conflicts,s,c) for c in range(18)] for s in ids])
        table,per_action,counts,wrong={},{},{},{}
        conditions={'baseline',run.UNSHIFTED,run.CANDIDATE}
        with np.load(sub/'predictions.npz',allow_pickle=False) as p,np.load(sub/'paired_counts.npz',allow_pickle=False) as saved:
            assert set(p.files)==conditions|{'shape_ids','gt','negative'}
            assert set(saved.files)==conditions|{'shape_ids'}
            assert p['shape_ids'].tolist()==saved['shape_ids'].tolist()==ids
            np.testing.assert_array_equal(p['gt'],gt)
            np.testing.assert_array_equal(p['negative'],neg)
            for name in rec['results']:
                prediction=p[name]
                assert prediction.shape==gt.shape and prediction.dtype==np.uint8 and np.all(prediction<=18)
                table[name],per_action[name],counts[name]=run.ref.summarize(gt,prediction,neg,ids)
                np.testing.assert_array_equal(counts[name],saved[name])
                with (sub/(name+'_per_action.csv')).open() as f:
                    assert list(csv.DictReader(f))==[{k:'' if v is None else str(v) for k,v in row.items()}
                                                   for row in per_action[name]]
                if name!='baseline':
                    table[name]['point_transitions']=run.ref.compare(gt,p['baseline'],prediction)
                wrong[name]=int(((gt<18)&(prediction<18)&(prediction!=gt)).sum())
            assert np.all((p[run.UNSHIFTED]==18)|(p[run.UNSHIFTED]==p[run.CANDIDATE]))
        same(table,rec['results'])
        ci=run.paired_intervals(counts['baseline'],counts[run.CANDIDATE])
        same(ci,rec['paired_95_intervals'])
        base,new=table['baseline'],table[run.CANDIDATE]
        joint=bool(ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
        guard=bool(new['any_foreground_recall']>=base['any_foreground_recall']-.02-1e-12)
        whole_guard=bool(ci['foreground_recall_difference'][0]>=-.02)
        assert joint==rec['joint_interval_criterion_met'] and guard==rec['recall_guardrail_met']
        assert (joint and guard)==rec['all_three_targets_met'] and whole_guard==rec['recall_interval_above_minus_2pp']
        digest=hashlib.sha256(np.ascontiguousarray(counts['baseline'],dtype='<i8').tobytes()).hexdigest()
        ref=r(CODE/'e19_baseline_reference.json')[split]['baseline_counts_sha256']
        assert digest==ref==rec['baseline_counts_sha256'] and rec['baseline_matches_E19_reference'] is True
        analyses[split]={'results':table,'per_action':per_action,'paired_95_intervals':ci,
                         'wrong_action_totals':wrong,'all_three_targets_met':joint and guard,
                         'recall_interval_above_minus_2pp':whole_guard}
        print(split,'all three:',joint and guard,ci,flush=True)
    verification={'status':'verified_saved_T4_evidence','exports':exports,'same_run_unchanged_snapshots':True,
                  'all_locks_inputs_helpers_and_three_weights_verified':True,
                  'exact_E24_package_inventory_match':True,'both_baselines_match_E19':True,
                  'metrics_masks_transitions_and_intervals_recomputed':True,
                  'no_new_model_inference':True,'scope':'exploratory reused official validation'}
    for root,an,ve in ((OUT,'E24_Official_Analysis.json','E24_Official_Verification.json'),
                       (ARCH,'ANALYSIS.json','VERIFICATION.json')):
        run.ref.save_json(root/an,analyses)
        run.ref.save_json(root/ve,verification)


if __name__=='__main__':main()
