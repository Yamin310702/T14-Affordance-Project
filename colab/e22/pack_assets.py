"""Package only the already-reserved E22 objects and released checkpoint."""
import argparse
import json
import pickle
import shutil
import zipfile
from pathlib import Path

from metrics import CHECKPOINT_SHA, LABELS, sha

HERE = Path(__file__).resolve().parent
OUT = HERE.parents[1]/'output/e22'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, default=OUT/'T14-E22-assets')
    a = p.parse_args()
    manifest_path = OUT/'E22_split_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    verify = json.loads((OUT/'E22_split_verification.json').read_text())
    if sha(manifest_path) != verify['manifest_sha256']:
        raise ValueError('Reserved split manifest changed')
    old = json.loads((OUT.parent/'e21/T14-E21-assets/subset_manifest.json').read_text())
    if sha(OUT.parent/'e21/T14-E21-assets/subset_manifest.json') != manifest['e21_manifest_sha256']:
        raise ValueError('E21 source manifest changed')
    checkpoint = a.source/'checkpoints/best_model_openad_pn2_partial.t7'
    if sha(checkpoint) != CHECKPOINT_SHA:
        raise ValueError('Wrong checkpoint')
    a.output.mkdir(parents=True, exist_ok=False)
    shutil.copy2(manifest_path, a.output/'split_manifest.json')
    shutil.copy2(checkpoint, a.output/checkpoint.name)
    splits = {name: set(row['shape_ids']) for name, row in manifest['splits'].items()}
    for name in splits:
        (a.output/name).mkdir()
    for filename in ('partial_view_train_data.pkl', 'full_shape_train_data.pkl'):
        source = a.source/'data'/filename
        if sha(source) != old['source_files'][filename]:
            raise ValueError('Source identity mismatch: '+filename)
        with source.open('rb') as f:
            data = pickle.load(f)
        by_id = {str(row['shape_id']): row for row in data}
        if len(data) != len(by_id):
            raise ValueError('Duplicate source object')
        for name, ids in splits.items():
            # Full labels are for the negative-object audit only; do not ship their geometry.
            if filename.startswith('full_'):
                rows = [{'shape_id': by_id[s]['shape_id'], 'semantic class': by_id[s]['semantic class'],
                         'affordance': by_id[s]['affordance'],
                         'full_shape': {'label': by_id[s]['full_shape']['label']}} for s in sorted(ids)]
            else:
                rows = [by_id[s] for s in sorted(ids)]
            if any(list(row['affordance']) != LABELS for row in rows):
                raise ValueError('Action order changed')
            with (a.output/name/filename).open('wb') as f:
                pickle.dump(rows, f, protocol=4)
        del data, by_id, rows
    paths = sorted(p for p in a.output.rglob('*') if p.is_file())
    expected = {str(p.relative_to(a.output)): {'bytes': p.stat().st_size, 'sha256': sha(p)} for p in paths}
    archive = a.output.with_suffix('.zip')
    with zipfile.ZipFile(archive, 'x', zipfile.ZIP_DEFLATED, compresslevel=1) as z:
        for f in paths:
            z.write(f, f'{a.output.name}/{f.relative_to(a.output)}')
    identity = {'bytes': archive.stat().st_size, 'sha256': sha(archive)}
    (HERE/'assets_expected.json').write_text(json.dumps(expected, indent=2)+'\n')
    (HERE/'asset_zip_identity.json').write_text(json.dumps(identity, indent=2)+'\n')
    print(archive, identity, flush=True)


if __name__ == '__main__':
    main()
