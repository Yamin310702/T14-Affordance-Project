"""Reserve E23 adapter splits using only source IDs, categories and labels."""
import argparse
import json
import pickle
import sys
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT/'output/e22'))
from prepare_splits import sha, select

PLAN = (('confirmation', 800, 12), ('development', 400, 8), ('adapter_train', 1200, 20))
SOURCE_MANIFESTS = (
    ROOT/'output/e20/T14-E20-training-data/subset_manifest.json',
    ROOT/'output/e21/T14-E21-assets/subset_manifest.json',
    ROOT/'output/e22/E22_split_manifest.json',
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--output', type=Path, default=HERE/'E23_split_manifest.json')
    a = p.parse_args()
    m20, m21, m22 = (json.loads(p.read_text()) for p in SOURCE_MANIFESTS)
    groups = [{s for part in m['splits'].values() for s in part['shape_ids']} for m in (m20,m21,m22)]
    excluded = set.union(*groups)
    if [len(x) for x in groups] != [400,1100,1600] or len(excluded) != 3100:
        raise ValueError('Unexpected E20–E22 split history.')
    if set(m22['excluded_prior_development']) != groups[0] | groups[1]:
        raise ValueError('Inconsistent prior exclusion list.')
    paths = {name:a.data/name for name in ('partial_view_train_data.pkl','full_shape_val_data.pkl')}
    source = {name:sha(f) for name,f in paths.items()}
    if source != m22['source_sha256']:
        raise ValueError('Input identities differ from verified E22 sources.')
    # Only trusted hash-matched local pickles are read; validation contributes IDs only.
    with paths['full_shape_val_data.pkl'].open('rb') as f:
        val = [str(r['shape_id']) for r in pickle.load(f)]
    with paths['partial_view_train_data.pkl'].open('rb') as f:
        train = pickle.load(f)
    train_ids = [str(r['shape_id']) for r in train]
    eligible = set(train_ids)-excluded
    reusable = set(m22['splits']['adapter_train']['shape_ids'])
    if len(set(train_ids))!=len(train_ids) or len(set(val))!=len(val) or set(train_ids)&set(val) or not excluded<=set(train_ids):
        raise ValueError('Input partitions overlap, have duplicates, or miss excluded IDs.')
    presence, categories, views = {}, {}, {}
    for row in train:
        sid=str(row['shape_id'])
        if sid not in eligible and sid not in reusable:
            continue
        if list(row['affordance']) != m22['labels'] or len(row['partial'])!=4:
            raise ValueError('Unexpected action order or view count.')
        observed = np.unique(np.concatenate([np.asarray(v['label']).ravel() for v in row['partial'].values()]))
        if not np.isin(observed,np.arange(19)).all():
            raise ValueError('Unexpected label slots.')
        presence[sid]={int(i) for i in observed if i<18}
        categories[sid]=str(row['semantic class'])
        views[sid]=len(row['partial'])
    del train
    pool = eligible.copy()
    seen = set(val)
    manifest = {'status':'reserved_before_e23_model_scores','official_training_objects':len(train_ids),
                'official_validation_objects':len(val),'eligible_objects':len(eligible),
                'prior_ids_excluded_from_evaluation':sorted(excluded),
                'prior_e22_training_ids_allowed_only_in_adapter_training':sorted(reusable),
                'source_sha256':source,
                'prior_manifests_sha256':{p.name+'@'+p.parent.name:sha(p) for p in SOURCE_MANIFESTS},
                'scope':'Official training only; pretrained OpenAD may have seen these objects.',
                'selection':'Support coverage, then category-proportion fill with deterministic SHA-ranked IDs; not a random sample.',
                'selection_order':[s for s,_,_ in PLAN],'labels':m22['labels'],'splits':{}}
    for phase,n,minimum in PLAN:
        if phase == 'adapter_train':
            pool |= reusable
        else:
            assert not pool & excluded
        available = Counter(c for sid in pool for c in presence[sid])
        print(phase, 'least available:', min(available.values()), flush=True)
        ids,support,actual,population=select(pool,presence,categories,'E23:'+phase,n,minimum)
        prohibited = excluded - reusable if phase=='adapter_train' else excluded
        if len(ids)!=n or ids&(seen | prohibited) or min(support[c] for c in range(18))<minimum:
            raise ValueError('Size, overlap or label support check failed.')
        seen |= ids
        pool -= ids
        manifest['splits'][phase]={'objects':n,'views':sum(views[s] for s in ids),'shape_ids':sorted(ids),
                                 'positive_objects_by_action':{name:support[c] for c,name in enumerate(m22['labels'])},
                                 'category_counts':dict(sorted(actual.items())),
                                 'reused_e22_training_objects':len(ids & reusable),
                                 'eligible_pool_category_counts':dict(sorted(population.items()))}
    with a.output.open('x') as f:
        f.write(json.dumps(manifest,indent=2)+'\n')
    print('Reserved manifest:',sha(a.output))
    for phase,r in manifest['splits'].items():
        print(phase,r['objects'],r['views'],min(r['positive_objects_by_action'].values()))


if __name__=='__main__':
    main()
