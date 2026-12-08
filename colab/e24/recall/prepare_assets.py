"""Reuse the reserved E24 splits; package the frozen checkpoints and seal confirmation separately."""
import json
import shutil
import sys
import zipfile
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'output/e24'
sys.path.insert(0,str(ROOT/'colab/e22'))
from metrics import sha, LABELS, CHECKPOINT_SHA

PRIOR=ROOT/'research_archive/2026-11-17/E23_matched_comparison_T4'
FOLDER='T14-E24-recall-assets'


def main():
    prior_split=OUT/'E24_split_manifest.json'
    reserved=json.loads(prior_split.read_text())
    e23_split=ROOT/'output/e23/E23_split_manifest.json'
    e23=json.loads(e23_split.read_text())
    old=set(e23['prior_ids_excluded_from_evaluation'])
    for part in e23['splits'].values():
        old.update(part['shape_ids'])
    dev,conf=(reserved['splits'][k] for k in ('development','confirmation'))
    assert len(old)==5378 and old==set(reserved['excluded_eval_shape_ids'])
    assert reserved['matching_e23_training_manifest_sha256']==sha(e23_split)
    assert reserved['labels']==LABELS and dev['shape_ids']==e23['splits']['development']['shape_ids']
    assert len(set(dev['shape_ids']))==400 and len(set(conf['shape_ids']))==800
    assert not set(conf['shape_ids'])&old and min(conf['positive_objects_by_action'].values())>=1
    manifest={'status':'reserved_before_E24_recall_scores','labels':LABELS,
              'excluded_confirmation_objects':sorted(old),'official_validation_excluded':True,
              'development_reused_from_e23':True,'prior_reserved_manifest_sha256':sha(prior_split),
              'e23_manifest_sha256':sha(e23_split),'splits':{'development':dev,'confirmation':conf}}
    ev=PRIOR/'evidence'
    report=json.loads((ROOT/'output/e23/E23_T4_Verification.json').read_text())
    archive=PRIOR/'source_zips'/report['exports'][-1]['name']
    assert report['status']=='verified_saved_T4_evidence' and sha(archive)==report['exports'][-1]['sha256']
    old_assets=json.loads((HERE.parent/'assets_expected.json').read_text())
    dst=OUT/FOLDER
    dst.mkdir(exist_ok=False)
    record=OUT/'E24_Recall_Split_Manifest.json'
    with record.open('x') as f:
        f.write(json.dumps(manifest,indent=2)+'\n')
    shutil.copy2(record,dst/'split_manifest.json')
    with zipfile.ZipFile(archive) as z:
        rels=('train/run.json','development/run.json','confirmation/run.json','pip-freeze.txt')
        weights=[f'train/e22_style_{s}_{e}.pt' for e in (2,5,10) for s in (20261115,20261116,20261117)]
        for rel in (*rels,*weights):
            data=z.read(rel)
            assert data==(ev/rel).read_bytes(),rel
            p=dst/'lock'/rel
            p.parent.mkdir(parents=True,exist_ok=True)
            p.write_bytes(data)
    for rel in ('best_model_openad_pn2_partial.t7',*(
        f'{stage}/{name}_train_data.pkl' for stage in ('development','confirmation')
        for name in ('partial_view','full_shape'))):
        path=OUT/'T14-E24-assets'/rel
        assert sha(path)==old_assets[rel]['sha256'] and path.stat().st_size==old_assets[rel]['bytes'],rel
        if rel in ('best_model_openad_pn2_partial.t7',) or rel.startswith('development/'):
            other=ROOT/'output/e23/T14-E23-comparison-assets'/rel
            assert sha(other)==old_assets[rel]['sha256'],rel
        p=dst/rel
        p.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,p)
    assert sha(dst/'best_model_openad_pn2_partial.t7')==CHECKPOINT_SHA
    parts=sorted(p for p in dst.rglob('*') if p.is_file())
    expected={p.relative_to(dst).as_posix():{'bytes':p.stat().st_size,'sha256':sha(p)} for p in parts}
    identities={}
    for stage in ('development','confirmation'):
        bundle=OUT/f'T14-E24-recall-{stage}-assets.zip'
        with zipfile.ZipFile(bundle,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
            for p in parts:
                rel=p.relative_to(dst).as_posix()
                if rel.startswith('confirmation/') == (stage=='confirmation'):
                    z.write(p,FOLDER+'/'+rel)
        identities[stage]={'bytes':bundle.stat().st_size,'sha256':sha(bundle)}
    (HERE/'validation_assets.json').write_text(json.dumps(expected,indent=2)+'\n')
    (HERE/'zip_identity.json').write_text(json.dumps(identities,indent=2)+'\n')
    print(identities,flush=True)


if __name__=='__main__': main()
