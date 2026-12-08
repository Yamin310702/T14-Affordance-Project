"""Audit the E22 validation archives without running model inference or uploaded code."""
import csv
import hashlib
import json
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

from analyze_e22_results import same
from metrics import LABELS, intervals, sha
from audit_labels import audit_annotations, is_negative
from run_e22 import summarize, compare

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[1]
CODE = ROOT/'colab/e22'
VAL = CODE/'validation'
DATA = OUT/'T14-E22-validation-assets'
ARCH = ROOT/'research_archive/2026-11-16/E22_locked_validation_T4'
DOWNLOADS = Path('/Users/yaminmyataung/Downloads')
NAMES = ['T14-E22-validation-20261115-190346-evidence-'+x+'.zip'
         for x in ('192213-463025','193021-786900')]


def read(path):
    return json.loads(path.read_text())


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def main():
    dest = ARCH/'source_zips'
    dest.mkdir(parents=True, exist_ok=True)
    ev = ARCH/'evidence'
    ev.mkdir(exist_ok=True)
    inventory, maps = [], []
    for name in NAMES:
        source, target = DOWNLOADS/name, dest/name
        if not target.exists():
            shutil.copy2(source,target)
        assert sha(source)==sha(target)
        with zipfile.ZipFile(target) as z:
            assert z.testzip() is None
            files=z.namelist()
            assert len(files)==len(set(files))
            digests={}
            for name_in_zip in files:
                rel=Path(name_in_zip)
                assert not rel.is_absolute() and '..' not in rel.parts and not name_in_zip.endswith('/')
                digests[name_in_zip]=hashlib.sha256(z.read(name_in_zip)).hexdigest()
                if name==NAMES[-1]:
                    z.extract(name_in_zip,ev)
        maps.append(digests)
        inventory.append({'archive':name,'sha256':sha(target),'files':len(files)})
    inv=lambda d: {p.split('/')[0] for p in d if p.endswith('/run.json') and not p.startswith('lock/')}
    assert inv(maps[0])=={'smoke_partial','smoke_full','partial'}
    assert inv(maps[1])=={'smoke_partial','smoke_full','partial','full'}
    assert maps[0].items() <= maps[1].items()
    expected=read(VAL/'validation_assets_expected.json')
    prepared=read(ev/'asset_verification.json')
    assert prepared.keys()==expected.keys()
    original=ROOT/'research_archive/2026-11-15/E22_colab_T4/evidence'
    for rel,identity in expected.items():
        assert sha(DATA/rel)==identity['sha256'] and (DATA/rel).stat().st_size==identity['bytes']
        assert all(prepared[rel][k]==v for k,v in identity.items())
        if rel.startswith('lock/'):
            assert sha(original/rel.removeprefix('lock/'))==identity['sha256']
            if rel!='lock/pip-freeze.txt':
                assert sha(ev/rel)==identity['sha256']
    dev,conf=(read(ev/f'lock/{s}/run.json') for s in ('development','confirmation'))
    assert dev['selected_epoch']==conf['selected_epoch']==5 and conf['joint_interval_criterion_met'] is True
    weight=sha(ev/'lock/train/epoch_5.pt')
    assert dev['selected_weights_sha256']==conf['selected_weights_sha256']==weight
    assert dev['training_record_sha256']==conf['training_record_sha256']==sha(ev/'lock/train/run.json')
    assert conf['development_record_sha256']==sha(ev/'lock/development/run.json')
    stack=conf['identity']
    assert sha(ev/'pip-freeze.txt')==stack['pip_freeze_sha256']
    assert 'Real T4 CUDA and imports OK' in (ev/'logs/validate_real_t4.log').read_text()
    staging=read(ev/'staging_manifest.json')
    assert staging['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
    for name,digest in staging['helper_files'].items():
        source=VAL/name if (VAL/name).exists() else CODE/name
        assert sha(ev/'code'/name)==sha(source)==digest
    for rel,digest in stack['model_python_files'].items():
        raw=(ROOT/'research_archive/2026-10-05/code/openad'/rel).read_bytes()
        assert hashlib.sha256(raw).hexdigest()==staging['archived_files'][rel]
        if rel in ('models/openad_pn2.py','models/openad_dgcnn.py'):
            marker=b'self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
            assert raw.count(marker)==1
            raw=raw.replace(marker,marker+b'\n        self.clip_model.float()  # Explicit float32 policy for E22 CUDA')
        assert hashlib.sha256(raw).hexdigest()==digest==staging['staged_files'][rel]
    for split in ('partial','full'):
        for stage,smoke in ((split,False),('smoke_'+split,True)):
            r=read(ev/stage/'run.json')
            assert r['status']=='complete' and r['split']==split and r['smoke_only'] is smoke
            assert (r['objects'],r['views'])==((n:=2 if smoke else 2285),n*(4 if split=='partial' else 1))
            assert r['device']=='cuda' and r['gpu']=='Tesla T4' and r['torch']==stack['torch'] and r['numpy']==stack['numpy']
            assert r['runner_sha256']==sha(VAL/'run_locked_validation.py') and r['protocol_sha256']==sha(VAL/'VALIDATION_PROTOCOL.md')
            lock=r['lock']
            assert lock['locked_epoch']==5 and lock['weights_sha256']==weight and lock['assets']==expected
            assert lock['model_python_files']==stack['model_python_files']
            assert lock['full_pip_inventory_matches_development'] is True
            assert lock['actual_pip_inventory_sha256']==stack['pip_freeze_sha256']
            for phase in ('training','development','confirmation'):
                assert lock[f'{phase}_record_sha256']==sha(ev/'lock'/('train' if phase=='training' else phase)/'run.json')
            if smoke:
                assert 'results' not in r
    # Load only hash-verified local label inputs via the reviewed dataset loader.
    sys.path.insert(0,str(ROOT/'research_archive/2026-10-05/code/openad'))
    from dataset import AffordNetDataset
    ds={split:AffordNetDataset(str(DATA/'data'),'val',partial=split=='partial')
        for split in ('partial','full')}
    presence,conflicts,_,audit=audit_annotations(ds['full'].all_data,ds['partial'].all_data,LABELS)
    assert audit['conflicting_object_action_pairs']==14
    final={}
    reference=read(VAL/'e19_baseline_reference.json')
    for split in ('partial','full'):
        sub=ev/split
        record=read(sub/'run.json')
        same(audit,read(sub/'label_audit.json'))
        assert sha(sub/'predictions.npz')==record['predictions_sha256']
        assert sha(sub/'paired_counts.npz')==record['paired_counts_sha256']
        groups={}
        for r in ds[split].all_data:
            groups.setdefault(str(r['shape_id']),[]).append(np.asarray(r['data_info']['label']).ravel())
        ids=sorted(groups)
        gt=np.stack([np.concatenate(groups[s]) for s in ids])
        neg=np.array([[is_negative(presence,conflicts,s,c) for c in range(18)] for s in ids])
        per_action, scores, counts, wrong = {}, {}, {}, {}
        with np.load(sub/'predictions.npz',allow_pickle=False) as pred, np.load(sub/'paired_counts.npz',allow_pickle=False) as saved:
            assert set(pred.files)=={'shape_ids','gt','negative','baseline','epoch_5'}
            assert set(saved.files)=={'shape_ids','baseline','epoch_5'}
            assert pred['shape_ids'].tolist()==saved['shape_ids'].tolist()==ids
            np.testing.assert_array_equal(gt,pred['gt'])
            np.testing.assert_array_equal(neg,pred['negative'])
            baseline=pred['baseline']
            for name in ('baseline','epoch_5'):
                p=pred[name]
                assert p.shape==gt.shape and p.dtype==np.uint8 and np.all(p<=18)
                scores[name],per_action[name],counts[name]=summarize(gt,p,neg,ids)
                np.testing.assert_array_equal(counts[name],saved[name])
                with (sub/f'{name}_per_action.csv').open() as f:
                    assert list(csv.DictReader(f))==[
                        {k:'' if v is None else str(v) for k,v in row.items()} for row in per_action[name]]
                wrong[name]=int(((gt<18)&(p<18)&(gt!=p)).sum())
                if name=='epoch_5':
                    scores[name]['point_transitions']=compare(gt,baseline,p)
        same(scores,record['results'])
        ci=intervals(counts['baseline'],counts['epoch_5'])
        same(ci,record['paired_95_intervals'])
        joint=ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0
        assert joint==record['joint_interval_criterion_met']
        fingerprint=hashlib.sha256(np.ascontiguousarray(counts['baseline'],dtype='<i8').tobytes()).hexdigest()
        assert fingerprint==record['baseline_counts_sha256']==reference[split]['baseline_counts_sha256']
        assert record['baseline_matches_E19_reference'] is True
        final[split]={'objects':len(ids),'results':scores,'per_action':per_action,'paired_95_intervals':ci,
                      'joint_interval_criterion_met':joint,'wrong_action_totals':wrong,'baseline_matches_e19':True}
        print(split,ci,'joint:',joint,'wrong:',wrong,flush=True)
    verification={'status':'verified','exports':inventory,'earlier_export_is_unchanged_subset':True,
                  'locked_epoch':5,'locked_weights_sha256':weight,'exact_t4_package_inventory_match':True,
                  'source_and_inputs_verified':True,'cached_gt_and_negative_masks_verified':True,
                  'counts_scores_transitions_and_intervals_recomputed':True,'both_baselines_match_E19':True,
                  'no_new_model_inference':True,'scope':'exploratory official validation previously used in E19/E20'}
    for root,a,v in [(OUT,'E22_Validation_Analysis.json','E22_Validation_Verification.json'),
                     (ARCH,'ANALYSIS.json','VERIFICATION.json')]:
        save(root/a,final)
        save(root/v,verification)

if __name__=='__main__':
    main()
