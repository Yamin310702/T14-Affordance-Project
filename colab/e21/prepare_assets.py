"""Prepare fresh E21 subsets locally; no model inference or score inspection."""
from pathlib import Path
import argparse
import collections
import hashlib
import json
import pickle
import shutil
import sys
import zipfile
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'e20'))
from run_e20 import LABELS, CHECKPOINT_SHA, sha

SIZES = {'fit': 600, 'selection': 200, 'confirmation': 300}


def choose(rows, n, phase):
    by_id = {str(r['shape_id']): r for r in rows}
    if len(by_id) != len(rows) or n > len(rows):
        raise ValueError('Duplicate IDs or insufficient objects.')
    rank = lambda sid: hashlib.sha256(f'20261115:E21:{phase}:{sid}'.encode()).hexdigest()
    presence = {sid: set(np.unique(np.concatenate([
        np.asarray(v['label']).ravel() for v in r['partial'].values()
    ])).astype(int)) & set(range(18)) for sid, r in by_id.items()}
    remaining = set(by_id)
    selected = []
    uncovered = set(range(18))
    while uncovered:
        sid = min(remaining, key=lambda s: (-len(presence[s] & uncovered), rank(s)))
        if not presence[sid] & uncovered:
            raise ValueError('Some actions absent from remaining training pool.')
        selected.append(sid)
        remaining.remove(sid)
        uncovered -= presence[sid]
    if len(selected) > n:
        raise ValueError('Requested subset too small for action coverage.')
    category = lambda sid: str(by_id[sid]['semantic class'])
    population = collections.Counter(category(s) for s in by_id)
    groups = collections.defaultdict(list)
    for sid in remaining:
        groups[category(sid)].append(sid)
    for group in groups.values():
        group.sort(key=rank, reverse=True)
    counts = collections.Counter(category(s) for s in selected)
    while len(selected) < n:
        available = [c for c, group in groups.items() if group]
        cat = min(available, key=lambda c: (-(n*population[c]/len(rows)-counts[c]), c))
        selected.append(groups[cat].pop())
        counts[cat] += 1
    return sorted(selected)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data', type=Path, required=True)
    p.add_argument('--checkpoint', type=Path, required=True)
    p.add_argument('--e20-manifest', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    a = p.parse_args()
    a.output.mkdir(parents=True, exist_ok=False)
    old = json.loads(a.e20_manifest.read_text())
    excluded = {s for split in old['splits'].values() for s in split['shape_ids']}
    if len(excluded) != 400:
        raise ValueError('Expected the exact 400 E20 development IDs.')
    names = ['partial_view_train_data.pkl', 'full_shape_train_data.pkl', 'full_shape_val_data.pkl']
    source = {name: sha(a.data/name) for name in names}
    if source != old['source_files']:
        raise ValueError('Training sources differ from E20 identities.')
    with (a.data/names[0]).open('rb') as f:
        partial = pickle.load(f)
    with (a.data/names[1]).open('rb') as f:
        full = pickle.load(f)
    with (a.data/names[2]).open('rb') as f:
        val = pickle.load(f)
    train_ids = [str(r['shape_id']) for r in partial]
    full_ids = [str(r['shape_id']) for r in full]
    val_ids = {str(r['shape_id']) for r in val}
    if len(set(train_ids)) != len(train_ids) or len(set(full_ids)) != len(full_ids):
        raise ValueError('Duplicate training IDs.')
    if set(train_ids) != set(full_ids) or set(train_ids) & val_ids:
        raise ValueError('Train/full/validation ID mismatch or overlap.')
    if not excluded <= set(train_ids):
        raise ValueError('E20 exclusion IDs missing from training source.')
    if any(list(r['affordance']) != LABELS for r in partial+full):
        raise ValueError('Action order changed.')
    if sha(a.checkpoint) != CHECKPOINT_SHA:
        raise ValueError('Unexpected checkpoint.')
    manifest = {'experiment': 'E21', 'seed': 20261115, 'source_files': source,
                'e20_manifest_sha256': sha(a.e20_manifest), 'excluded_e20_ids': sorted(excluded),
                'train_validation_overlap': 0, 'e20_overlap': 0, 'splits': {},
                'selection': '18-action coverage then natural-category deficit fill, SHA ID rank',
                'scope': 'training-only; checkpoint may have trained on selected objects'}
    used = set(excluded)
    for phase, size in SIZES.items():
        pool = [r for r in partial if str(r['shape_id']) not in used]
        ids = choose(pool, size, phase)
        if set(ids) & (used | val_ids):
            raise ValueError('Partition overlap.')
        used.update(ids)
        chosen = set(ids)
        rows = [r for r in partial if str(r['shape_id']) in chosen]
        folder = a.output/phase/'data'
        folder.mkdir(parents=True)
        for name, subset in [(names[0], rows), (names[1], [r for r in full if str(r['shape_id']) in chosen])]:
            with (folder/name).open('wb') as f:
                pickle.dump(subset, f, protocol=4)
        support = collections.Counter()
        for r in rows:
            support.update(set(np.unique(np.concatenate([np.asarray(v['label']).ravel() for v in r['partial'].values()])).astype(int)) & set(range(18)))
        manifest['splits'][phase] = {
            'shape_ids': ids, 'objects': len(ids), 'views': sum(len(r['partial']) for r in rows),
            'categories': dict(collections.Counter(str(r['semantic class']) for r in rows)),
            'pool_category_counts': dict(collections.Counter(str(r['semantic class']) for r in pool)),
            'positive_objects_by_action': {label: support[c] for c, label in enumerate(LABELS)},
            'files': {str(f.relative_to(a.output)): {'bytes': f.stat().st_size, 'sha256': sha(f)} for f in sorted(folder.iterdir())}}
    (a.output/'subset_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    (a.output/'checkpoints').mkdir()
    shutil.copy2(a.checkpoint, a.output/'checkpoints'/a.checkpoint.name)
    expected = {str(f.relative_to(a.output)): {'bytes': f.stat().st_size, 'sha256': sha(f)}
                for f in sorted(a.output.rglob('*')) if f.is_file()}
    here = Path(__file__).resolve().parent
    (here/'assets_expected.json').write_text(json.dumps(expected, indent=2)+'\n')
    archive = a.output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for relative in expected:
            z.write(a.output/relative, str(Path(a.output.name)/relative))
    identity = {'filename': archive.name, 'bytes': archive.stat().st_size, 'sha256': sha(archive)}
    (here/'asset_zip_identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    print(json.dumps({'archive': str(archive), **identity, 'objects': SIZES, 'e20_overlap': 0}, indent=2))


if __name__ == '__main__':
    main()
