"""Reserve IDs only for prospective noise/full-shape studies, before new scores.

No labels or previous score tables are used to choose these new groups.
The training object ID list is fixed to the earlier E23/E25 1200-object set.
This is an adapter-study holdout reservation, not proof of backbone novelty.
"""
from pathlib import Path
import hashlib,json,pickle
ROOT=Path(__file__).resolve().parents[2];OUT=Path(__file__).resolve().parent
TARGET=OUT/'Prospective_E27_E28_Subsets.json'
if TARGET.exists():
 print('Preserved existing reservation:',TARGET)
 raise SystemExit(0)
e25=json.loads((ROOT/'output/e25/E25_split_manifest.json').read_text())
source=ROOT/'output/colab/T14-work-backup/data/partial_view_train_data.pkl'
h=hashlib.sha256()
with source.open('rb') as f:
 for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
assert h.hexdigest()==e25['source_sha256']['partial_view_train_data.pkl']
with source.open('rb') as f:rows=pickle.load(f)
allids={str(r['shape_id']) for r in rows};assert len(allids)==16082
exclude=set(e25['excluded_prior_study_ids'])
for split in e25['splits'].values():exclude.update(split['shape_ids'])
val=set(e25['official_validation_ids'])
ordered=sorted(allids-exclude-val,key=lambda sid:(hashlib.sha256(('T14-FOLLOWUP-20261208|'+sid).encode()).hexdigest(),sid))
assert len(ordered)>=2400
record={'status':'IDs_reserved_before_followup_model_scores; training protocols pending compute/data clarification',
 'date':'2026-12-08','scope':'official training; fresh to adapter-study evaluation only; backbone may have seen these objects',
 'source_partial_train_sha256':h.hexdigest(),'prior_e25_manifest_sha256':hashlib.sha256((ROOT/'output/e25/E25_split_manifest.json').read_bytes()).hexdigest(),
 'excluded_prior_study_ids':sorted(exclude),'official_validation_ids':sorted(val),'eligible_objects':len(ordered),
 'selection':'SHA256(T14-FOLLOWUP-20261208|shape_id), deterministic non-score ordering',
 'training_ids':e25['splits']['adapter_train']['shape_ids'],
 'prospective_noise_study':{'development':sorted(ordered[:400]),'confirmation':sorted(ordered[400:1200])},
 'prospective_full_shape_study':{'development':sorted(ordered[1200:1600]),'confirmation':sorted(ordered[1600:2400])}}
seen=set(exclude)|val
for name in ['prospective_noise_study','prospective_full_shape_study']:
 for part,ids in record[name].items():
  assert len(ids)==(400 if part=='development' else 800) and not set(ids)&seen;seen.update(ids)
TARGET.write_text(json.dumps(record,indent=2)+'\n')
print('Reserved two disjoint 400/800 evaluation groups; excluded prior IDs:',len(exclude),'eligible:',len(ordered))
print(TARGET)
