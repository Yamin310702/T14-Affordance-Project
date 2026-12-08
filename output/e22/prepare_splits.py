"""Reserve E22 object IDs using trusted training annotations only. No inference."""
import argparse
import hashlib
import json
import pickle
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SOURCE_NAMES = ('partial_view_train_data.pkl', 'full_shape_val_data.pkl')
PLAN = [('confirmation', 350, 5), ('development', 250, 5), ('adapter_train', 1000, 20)]


def sha(path):
    with path.open('rb') as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(8 << 20), b''):
            digest.update(block)
        return digest.hexdigest()


def select(pool, presence, category, phase, size, minimum):
    rank = lambda sid: hashlib.sha256(f'E22:20261115:{phase}:{sid}'.encode()).hexdigest()
    ranked = sorted(pool, key=rank)
    selected = set()
    support = Counter()
    categories = Counter()
    while any(support[c] < minimum for c in range(18)):
        deficit = {c for c in range(18) if support[c] < minimum}
        best = max((sid for sid in ranked if sid not in selected),
                   key=lambda sid: len(presence[sid] & deficit))
        if not presence[best] & deficit or len(selected) >= size:
            raise ValueError(f'Cannot reach fixed support targets in {phase}')
        selected.add(best)
        support.update(presence[best])
        categories[category[best]] += 1
    population = Counter(category[sid] for sid in ranked)
    groups = defaultdict(list)
    for sid in reversed(ranked):
        if sid not in selected:
            groups[category[sid]].append(sid)
    while len(selected) < size:
        group = min((g for g in groups if groups[g]),
                    key=lambda g: (categories[g] * len(ranked) - size * population[g], g))
        sid = groups[group].pop()
        selected.add(sid)
        support.update(presence[sid])
        categories[group] += 1
    return selected, support, categories, population


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    p20 = ROOT/'output/e20/T14-E20-training-data/subset_manifest.json'
    p21 = ROOT/'output/e21/T14-E21-assets/subset_manifest.json'
    m20, m21 = (json.loads(p.read_text()) for p in (p20, p21))
    ids20, ids21 = ({sid for part in m['splits'].values() for sid in part['shape_ids']}
                   for m in (m20, m21))
    if (len(ids20), len(ids21)) != (400, 1100) or ids20 & ids21 or set(m21['excluded_e20_ids']) != ids20:
        raise ValueError('Unexpected E20/E21 object manifests')
    excluded = ids20 | ids21
    identities = {n: sha(args.data/n) for n in SOURCE_NAMES}
    for m in (m20, m21):
        if any(m['source_files'][n] != digest for n, digest in identities.items()):
            raise ValueError('Training source differs from previous verified manifest')
    # Read only known local pickles after verification; validation contributes IDs only.
    with (args.data/SOURCE_NAMES[1]).open('rb') as f:
        val_ids = [str(r['shape_id']) for r in pickle.load(f)]
    with (args.data/SOURCE_NAMES[0]).open('rb') as f:
        train = pickle.load(f)
    train_ids = {str(r['shape_id']) for r in train}
    if len(train_ids) != len(train) or len(set(val_ids)) != len(val_ids) or train_ids & set(val_ids) or not excluded <= train_ids:
        raise ValueError('Duplicate, missing or overlapping source IDs')
    labels = list(train[0]['affordance'])
    if len(labels) != 18 or len(set(labels)) != 18:
        raise ValueError('Expected 18 canonical action names')
    category, presence, views = {}, {}, {}
    for row in train:
        sid = str(row['shape_id'])
        if sid in excluded:
            continue
        if list(row['affordance']) != labels:
            raise ValueError('Unexpected action order')
        category[sid] = str(row['semantic class'])
        views[sid] = len(row['partial'])
        observed = np.unique(np.concatenate([np.asarray(v['label']).ravel() for v in row['partial'].values()]))
        if not np.isin(observed, np.arange(19)).all():
            raise ValueError('Unexpected annotation encoding')
        presence[sid] = {int(v) for v in observed if v < 18}
    pool = train_ids - excluded
    manifest = {'status': 'reserved_pre_inference', 'seed': 20261115, 'labels': labels,
                'source_sha256': identities, 'excluded_prior_development': sorted(excluded),
                'e20_manifest_sha256': sha(p20), 'e21_manifest_sha256': sha(p21),
                'official_training_objects': len(train), 'official_validation_objects': len(val_ids),
                'initial_eligible_objects': len(pool),
                'scope': 'Official training only; checkpoint may have seen these objects.',
                'selection_order': [phase for phase, _, _ in PLAN], 'splits': {}}
    used = set()
    for phase, size, minimum in PLAN:
        ids, support, categories, population = select(pool, presence, category, phase, size, minimum)
        if (len(ids) != size or ids & (used | excluded | set(val_ids))
                or any(support[c] < minimum for c in range(18))):
            raise ValueError('Partition overlap, size or support check failed')
        used.update(ids)
        pool -= ids
        manifest['splits'][phase] = {'shape_ids': sorted(ids), 'objects': size, 'views': sum(views[s] for s in ids),
                                    'positive_objects_by_action': {name: support[c] for c, name in enumerate(labels)},
                                    'category_counts': dict(sorted(categories.items())),
                                    'eligible_pool_category_counts': dict(sorted(population.items()))}
    with args.output.open('x') as f:
        f.write(json.dumps(manifest, indent=2)+'\n')
    print(json.dumps({k: {n: s[n] for n in ('objects', 'views', 'positive_objects_by_action')}
                      for k,s in manifest['splits'].items()}, indent=2))


if __name__ == '__main__':
    main()
