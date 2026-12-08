"""Build E24 inputs on the Mac using verified original training files."""
import argparse
import collections
import hashlib
import json
import pickle
import shutil
import sys
import zipfile
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'output/e24'
sys.path.insert(0,str(ROOT/'output/e22'))
from prepare_splits import select, sha

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--openad',type=Path,required=True)
a=p.parse_args()
old=json.loads((ROOT/'output/e23/E23_split_manifest.json').read_text())
e22=json.loads((ROOT/'output/e22/E22_split_manifest.json').read_text())
e21=json.loads((ROOT/'output/e21/T14-E21-assets/subset_manifest.json').read_text())
expected_old=json.loads((ROOT/'colab/e22/validation/validation_assets_expected.json').read_text())
excluded=set(old['prior_ids_excluded_from_evaluation'])
for split in old['splits'].values():
    excluded.update(split['shape_ids'])
assert len(excluded)==5378
train_ids=set(old['splits']['adapter_train']['shape_ids'])
data=a.openad/'data'
partial_name,full_name,val_name=('partial_view_train_data.pkl','full_shape_train_data.pkl','full_shape_val_data.pkl')
for name in (partial_name,full_name,val_name):
    assert sha(data/name)==e21['source_files'][name]
with (data/val_name).open('rb') as f:
    val=set(str(r['shape_id']) for r in pickle.load(f))
with (data/partial_name).open('rb') as f:
    rows=pickle.load(f)
by={str(r['shape_id']):r for r in rows}
assert len(by)==len(rows) and not by.keys()&val and excluded<=by.keys()
del rows
pool=set(by)-excluded
presence={}
categories={}
for sid in pool|train_ids:
    r=by[sid]
    assert list(r['affordance'])==old['labels'] and len(r['partial'])==4
    y=np.unique(np.concatenate([np.asarray(v['label']).ravel() for v in r['partial'].values()]))
    assert np.isin(y,np.arange(19)).all()
    presence[sid]={int(c) for c in y if c<18}
    categories[sid]=str(r['semantic class'])
# Reuse E23 training and development for a matched comparison. Its confirmation
# stays sealed; the new E24 confirmation comes entirely from other objects.
dev_ids=set(old['splits']['development']['shape_ids'])
for sid in dev_ids:
    r=by[sid]
    y=np.unique(np.concatenate([np.asarray(v['label']).ravel() for v in r['partial'].values()]))
    presence[sid]={int(c) for c in y if c<18}
    categories[sid]=str(r['semantic class'])
availability=collections.Counter(c for sid in pool for c in presence[sid])
assert set(availability)==set(range(18))
confirmation,*_=select(pool,presence,categories,'E24:confirmation',800,1)
print('Minimum fresh support:',min(availability.values()),flush=True)
splits={'adapter_train':train_ids,'development':dev_ids,'confirmation':confirmation}
assert not train_ids&dev_ids and not confirmation&excluded
root=OUT/'T14-E24-assets'
root.mkdir(exist_ok=False)
def write_pickle(path,table):
    with path.open('wb') as f:
        pickle.dump(table,f,protocol=4)
for split,sids in splits.items():
    (root/split).mkdir()
    write_pickle(root/split/partial_name,[by[sid] for sid in sorted(sids)])
del by
with (data/full_name).open('rb') as f:
    rows=pickle.load(f)
needed=splits['development']|splits['confirmation']
full={str(r['shape_id']):r for r in rows if str(r['shape_id']) in needed}
del rows
assert full.keys()==needed
for split in ('development','confirmation'):
    compact=[{**{k:full[sid][k] for k in ('shape_id','semantic class','affordance')},
              'full_shape':{'label':full[sid]['full_shape']['label']}} for sid in sorted(splits[split])]
    write_pickle(root/split/full_name,compact)
def copy_match(source,target,digest):
    assert sha(source)==digest
    shutil.copy2(source,root/target)
copy_match(a.openad/'checkpoints/best_model_openad_pn2_partial.t7',
           'best_model_openad_pn2_partial.t7',expected_old['checkpoints/best_model_openad_pn2_partial.t7']['sha256'])
copy_match(ROOT/'research_archive/2026-11-15/E22_colab_T4/evidence/train/epoch_5.pt',
           'teacher_e22_epoch5.pt',expected_old['lock/train/epoch_5.pt']['sha256'])
manifest={'scope':'Official training only; original backbone may have seen all selected objects.',
          'excluded_eval_shape_ids':sorted(excluded),'labels':old['labels'],
          'matching_e23_training_manifest_sha256':sha(ROOT/'output/e23/E23_split_manifest.json'),
          'source_sha256':e21['source_files'],'splits':{}}
for split,ids in splits.items():
    counts=collections.Counter(c for sid in ids for c in presence[sid])
    manifest['splits'][split]={'objects':len(ids),'views':4*len(ids),'shape_ids':sorted(ids),
                               'positive_objects_by_action':{name:counts[i] for i,name in enumerate(old['labels'])},
                               'categories':dict(sorted(collections.Counter(categories[sid] for sid in ids).items()))}
(root/'split_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
shutil.copy2(root/'split_manifest.json',OUT/'E24_split_manifest.json')
files=sorted(f for f in root.rglob('*') if f.is_file())
index={str(f.relative_to(root)):{'bytes':f.stat().st_size,'sha256':sha(f)} for f in files}
(HERE/'assets_expected.json').write_text(json.dumps(index,indent=2)+'\n')
# Split by phase so confirmation is deliberately uploaded after selection.
for split,sub in [('development',[f for f in files if 'confirmation' not in f.relative_to(root).parts]),
                  ('confirmation',[f for f in files if 'confirmation' in f.relative_to(root).parts])]:
    path=OUT/f'T14-E24-{split}-assets.zip'
    with zipfile.ZipFile(path,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
        for f in sub:
            z.write(f,str(f.relative_to(root)))
    (HERE/f'{split}_zip.json').write_text(json.dumps({'bytes':path.stat().st_size,'sha256':sha(path)},indent=2)+'\n')
    print(path,path.stat().st_size,flush=True)
