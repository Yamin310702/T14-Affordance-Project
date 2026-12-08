"""Verify the E22 export chain and recompute scores from saved predictions."""
import csv
import hashlib
import json
import pickle
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent
CODE = ROOT/'colab/e22'
SOURCE = Path('/Users/yaminmyataung/Downloads')
ARCH = ROOT/'research_archive/2026-11-15/E22_colab_T4'
MODEL = ROOT/'research_archive/2026-10-05/code/openad'
RUN = 'T14-E22-20261114-221117-evidence-'
NAMES = [RUN+s+'.zip' for s in ['223150-706767','223352-359006','223543-704259']]
sys.path.insert(0, str(CODE))
from run_e22 import (load_rows, labels, summarize, compare, confirmed_epoch, choose,
                     verify_assets, FILES)
from metrics import sha, intervals, CHECKPOINT_SHA


def read(path):
    return json.loads(path.read_text())


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')


def same(a, b):
    if isinstance(a, dict):
        assert a.keys() == b.keys()
        for k in a:
            same(a[k], b[k])
    elif isinstance(a, list):
        assert len(a) == len(b)
        for u,v in zip(a,b):
            same(u,v)
    elif isinstance(a, float):
        assert np.isclose(a,b,atol=1e-12,rtol=0), (a,b)
    else:
        assert a==b,(a,b)


def main():
    zips = ARCH/'source_zips'
    evidence = ARCH/'evidence'
    zips.mkdir(parents=True, exist_ok=True)
    evidence.mkdir(exist_ok=True)
    exports, contents = [], []
    for name, stages in zip(NAMES, [('smoke','train'),('smoke','train','development'),
                                    ('smoke','train','development','confirmation')]):
        src, backup = SOURCE/name, zips/name
        if not backup.exists():
            shutil.copy2(src, backup)
        assert sha(src) == sha(backup)
        with zipfile.ZipFile(backup) as z:
            assert z.testzip() is None
            members = z.namelist()
            assert len(members)==len(set(members))
            for n in members:
                p = Path(n)
                assert not p.is_absolute() and '..' not in p.parts and not n.endswith('/')
            assert {n.split('/')[0] for n in members if n.endswith('/run.json')}==set(stages)
            contents.append({n:hashlib.sha256(z.read(n)).hexdigest() for n in members})
            if name == NAMES[-1]:
                for n in members:
                    z.extract(n,evidence)
        exports.append({'name':name,'sha256':sha(backup),'stages':list(stages),'files':len(members)})
    for before, after in zip(contents, contents[1:]):
        assert before.items() <= after.items()
    records = {k:read(evidence/k/'run.json') for k in exports[-1]['stages']}
    identity = records['train']['identity']
    for stage, record in records.items():
        assert record['status']=='complete' and record['stage']==stage
        same(record['identity'], identity)
    assert identity['gpu']=='Tesla T4' and identity['torch']=='2.5.1+cu121'
    assert identity['numpy']=='1.26.4' and identity['checkpoint']==CHECKPOINT_SHA
    assert 'Real T4 CUDA and imports OK' in (evidence/'logs/validate_real_t4.log').read_text()
    assert identity['pip_freeze_sha256']==sha(evidence/'pip-freeze.txt')
    assert set(identity['helpers'])==set(FILES)
    for n,d in identity['helpers'].items():
        assert sha(CODE/n)==sha(evidence/'code'/n)==d
    staging=read(evidence/'staging_manifest.json')
    assert staging['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
    assert staging['helper_files']==identity['helpers']
    for rel,d in identity['model_python_files'].items():
        source=(MODEL/rel).read_bytes()
        assert hashlib.sha256(source).hexdigest()==staging['archived_files'][rel]
        if rel in ('models/openad_pn2.py','models/openad_dgcnn.py'):
            target=b'self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
            assert source.count(target)==1
            source=source.replace(target,target+b'\n        self.clip_model.float()  # Explicit float32 policy for E22 CUDA')
        assert hashlib.sha256(source).hexdigest()==d==staging['staged_files'][rel]
    assets=OUT/'T14-E22-assets'
    expected=read(CODE/'assets_expected.json')
    actual=read(evidence/'asset_verification.json')
    assert actual.keys()==expected.keys()
    for path,meta in expected.items():
        assert all(actual[path][k]==v for k,v in meta.items())
        assert sha(assets/path)==meta['sha256'] and (assets/path).stat().st_size==meta['bytes']
    manifest=verify_assets(assets,'adapter_train')
    assert identity['manifest']==sha(assets/'split_manifest.json')==sha(OUT/'E22_split_manifest.json')
    old20=ROOT/'output/e20/T14-E20-training-data/subset_manifest.json'
    old21=ROOT/'output/e21/T14-E21-assets/subset_manifest.json'
    assert sha(old20)==manifest['e20_manifest_sha256'] and sha(old21)==manifest['e21_manifest_sha256']
    excluded={sid for p in (old20,old21) for part in read(p)['splits'].values() for sid in part['shape_ids']}
    assert excluded==set(manifest['excluded_prior_development']) and len(excluded)==1500
    smoke, train, dev, conf=(records[k] for k in ('smoke','train','development','confirmation'))
    assert smoke['objects']==2 and smoke['views']==8 and all(smoke[k] for k in (
        'identity_logits_and_labels_exact','adapter_updated','backbone_and_text_unchanged'))
    assert train['smoke_record_sha256']==sha(evidence/'smoke/run.json')
    assert train['objects']==1000 and [p['epoch'] for p in train['epochs']]==list(range(1,11))
    same(train['epochs'], read(evidence/'train/training_progress.json'))
    rows,_=load_rows(assets,'adapter_train',manifest)
    support=np.bincount(np.concatenate([labels(row).ravel() for row in rows]), minlength=19)
    same(support.tolist(),train['class_counts'])
    same(np.clip(np.sqrt(np.median(support)/support),.5,3).astype(np.float32).tolist(),train['class_weights'])
    del rows
    assert set(train['checkpoints'])=={'2','5','10'}
    for epoch,entry in train['checkpoints'].items():
        assert entry['name']==f'epoch_{epoch}.pt'
        assert sha(evidence/'train'/entry['name'])==entry['sha256']
    train_hash=sha(evidence/'train/run.json')
    assert dev['training_record_sha256']==conf['training_record_sha256']==train_hash
    assert conf['development_record_sha256']==sha(evidence/'development/run.json')
    selected=confirmed_epoch(dev,train,train_hash)
    winner=f'epoch_{selected}'
    assert conf['selected_epoch']==selected and conf['selected_weights_sha256']==dev['selected_weights_sha256']
    details={}
    for phase, n, conditions in [('development',250,['baseline','epoch_2','epoch_5','epoch_10']),
                                  ('confirmation',350,['baseline',winner])]:
        folder=evidence/phase
        record=records[phase]
        assert record['objects']==n and record['views']==4*n
        assert sha(folder/'predictions.npz')==record['predictions_sha256']
        with np.load(folder/'predictions.npz',allow_pickle=False) as archive:
            p={k:archive[k] for k in archive.files}
        assert set(p)=={'shape_ids','gt','negative',*conditions} and set(conditions)==set(record['results'])
        assert p['shape_ids'].tolist()==manifest['splits'][phase]['shape_ids']
        # Audit trusted local source labels in an independent scratch directory.
        scratch=ARCH/f'verify_{phase}'
        scratch.mkdir(exist_ok=True)
        rows, neg=load_rows(assets,phase,manifest,audit=True,out=scratch)
        assert len(rows)==n and p['gt'].shape==(n,8192)
        np.testing.assert_array_equal(p['gt'],np.stack([labels(r).ravel() for r in rows]))
        np.testing.assert_array_equal(p['negative'],neg)
        same(read(folder/'label_audit.json'),read(scratch/'label_audit.json'))
        if (scratch/'annotation_conflicts.csv').exists():
            assert sha(folder/'annotation_conflicts.csv')==sha(scratch/'annotation_conflicts.csv')
        table, per_action, object_counts = {}, {}, {}
        with np.load(folder/'paired_counts.npz',allow_pickle=False) as paired:
            assert set(paired.files)==set(conditions)
            for key in conditions:
                assert p[key].shape==p['gt'].shape and p[key].dtype==np.uint8 and np.all(p[key]<=18)
                table[key],per_action[key],object_counts[key]=summarize(p['gt'],p[key],neg,p['shape_ids'])
                np.testing.assert_array_equal(object_counts[key],paired[key])
                with (folder/f'{key}_per_action.csv').open() as f:
                    assert list(csv.DictReader(f))==[
                        {k:'' if v is None else str(v) for k,v in row.items()} for row in per_action[key]]
                if key!='baseline':
                    table[key]['point_transitions']=compare(p['gt'],p['baseline'],p[key])
                wrong=(p['gt']<18)&(p[key]<18)&(p[key]!=p['gt'])
                per_action_wrong=int(wrong.sum())
                details.setdefault('wrong_action_totals',{}).setdefault(phase,{})[key]=per_action_wrong
        same(table,record['results'])
        details[phase]={'results':table,'per_action':per_action,'label_audit':read(folder/'label_audit.json')}
        if phase=='development':
            assert choose(table)==selected
        else:
            ci=intervals(object_counts['baseline'],object_counts[winner])
            same(ci,conf['paired_95_intervals'])
            assert conf['joint_interval_criterion_met']==bool(
                ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
    details.update(selected_epoch=selected,confirmation_intervals=ci,
                   joint_interval_criterion_met=conf['joint_interval_criterion_met'])
    verification={'status':'verified_saved_t4_evidence','exports':exports,
                  'sequential_unchanged_snapshots':True,'model_source_and_helpers_verified':True,
                  'split_and_weight_identities_verified':True,'smoke_train_development_confirmation_locks_verified':True,
                  'labels_negative_masks_and_per_object_counts_recomputed':True,
                  'metrics_selection_transitions_and_bootstrap_recomputed':True,
                  'no_new_model_inference':True,'official_validation_evaluated':False}
    for root,an,v in [(OUT,'E22_T4_Analysis.json','E22_T4_Verification.json'),
                      (ARCH,'ANALYSIS.json','VERIFICATION.json')]:
        save(root/an,details)
        save(root/v,verification)
    print('Verified epoch',selected,'; joint interval criterion:',conf['joint_interval_criterion_met'])
    print(ci)
    print(details['wrong_action_totals'])
    print([(a['action'],100*(b['iou']-a['iou']),a['gt_objects']) for a,b in zip(
        details['confirmation']['per_action']['baseline'],details['confirmation']['per_action'][winner])])


if __name__=='__main__':
    main()
