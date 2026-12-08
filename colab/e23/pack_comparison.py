"""Package the reserved E23 objects and the verified E22 teacher."""
import hashlib
import json
import pickle
import shutil
import sys
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'output/e23'
sys.path.insert(0,str(HERE.parent/'e22'))
from metrics import CHECKPOINT_SHA, LABELS, sha

FOLDER = 'T14-E23-comparison-assets'
source = Path(sys.argv[1])
manifest_file = OUT/'E23_split_manifest.json'
manifest = json.loads(manifest_file.read_text())
reference = json.loads((ROOT/'output/e21/T14-E21-assets/subset_manifest.json').read_text())
assert manifest['source_sha256']['partial_view_train_data.pkl']==reference['source_files']['partial_view_train_data.pkl']
stage = ROOT/'research_archive/2026-11-15/E22_colab_T4/evidence'
lock = json.loads((stage/'confirmation/run.json').read_text())
teacher = stage/'train/epoch_5.pt'
backbone = source/'checkpoints/best_model_openad_pn2_partial.t7'
assert lock['status']=='complete' and lock['selected_epoch']==5
assert sha(teacher)==lock['selected_weights_sha256'] and sha(backbone)==CHECKPOINT_SHA
destination = OUT/FOLDER
destination.mkdir(exist_ok=False)
shutil.copy2(manifest_file,destination/'split_manifest.json')
shutil.copy2(backbone,destination/backbone.name)
shutil.copy2(teacher,destination/'teacher_epoch_5.pt')
shutil.copy2(stage/'confirmation/run.json',destination/'teacher_record.json')
for name in manifest['splits']:
    (destination/name).mkdir()

for filename in ('partial_view_train_data.pkl','full_shape_train_data.pkl'):
    path = source/'data'/filename
    assert sha(path)==reference['source_files'][filename]
    with path.open('rb') as f:
        rows=pickle.load(f)
    by_id={str(r['shape_id']):r for r in rows}
    assert len(rows)==len(by_id)
    for name,part in manifest['splits'].items():
        if filename.startswith('full_') and name=='adapter_train':
            continue
        subset=[]
        for sid in part['shape_ids']:
            row=by_id[sid]
            assert list(row['affordance'])==LABELS
            if filename.startswith('full_'):
                row={**{k:row[k] for k in ('shape_id','semantic class','affordance')},
                     'full_shape':{'label':row['full_shape']['label']}}
            subset.append(row)
        with (destination/name/filename).open('wb') as f:
            pickle.dump(subset,f,protocol=4)
    del rows,by_id,subset
files=sorted(f for f in destination.rglob('*') if f.is_file())
expected={p.relative_to(destination).as_posix(): {'bytes':p.stat().st_size,'sha256':sha(p)} for p in files}
archive=destination.with_suffix('.zip')
with zipfile.ZipFile(archive,'x',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
    for p in files:
        z.write(p,FOLDER+'/'+p.relative_to(destination).as_posix())
(HERE/'comparison_assets.json').write_text(json.dumps(expected,indent=2)+'\n')
identity={'bytes':archive.stat().st_size,'sha256':sha(archive)}
(HERE/'comparison_zip.json').write_text(json.dumps(identity,indent=2)+'\n')
print(archive, identity)
