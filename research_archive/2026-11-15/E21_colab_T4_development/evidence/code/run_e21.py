"""Run the three E21 phases, preserving the fit -> selection -> confirmation lock."""
from pathlib import Path
import argparse
import json
import subprocess
import sys
import traceback
import numpy as np
from metrics import LABELS, sha, intervals, write_csv
from decision import fit_candidates, evaluate, choose_candidate

HERE = Path(__file__).resolve().parent


def tree_hash(repo):
    return {str(p.relative_to(repo)): sha(p) for p in sorted(repo.rglob('*.py')) if '__pycache__' not in p.parts}


def verify_record(path, phase, identity):
    record = json.loads(path.read_text())
    if record['status'] != 'complete' or record['phase'] != phase:
        raise ValueError('Incomplete or wrong-phase lock: '+str(path))
    if record['identity'] != identity:
        raise ValueError('Lock identity differs: code, protocol, data, model or environment changed.')
    return record


def load_cache(folder, manifest, phase):
    cache_record = json.loads((folder/'run.json').read_text())
    if cache_record['status'] != 'complete' or cache_record['smoke_only']:
        raise ValueError('Cache is incomplete or smoke-only.')
    if sha(folder/'cached_margins.npz') != cache_record['cache_sha256']:
        raise ValueError('Cache hash mismatch.')
    with np.load(folder/'cached_margins.npz', allow_pickle=False) as z:
        cache = {k: z[k] for k in z.files}
    if cache['shape_ids'].tolist() != manifest['splits'][phase]['shape_ids']:
        raise ValueError('Cache object IDs differ from phase manifest.')
    return cache, cache_record


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--phase', choices=['fit', 'selection', 'confirmation'], required=True)
    p.add_argument('--assets', type=Path, required=True)
    p.add_argument('--repo', type=Path, required=True)
    p.add_argument('--results', type=Path, required=True)
    a = p.parse_args()
    manifest_path = a.assets/'subset_manifest.json'
    manifest = json.loads(manifest_path.read_text())
    partitions = {k: set(v['shape_ids']) for k, v in manifest['splits'].items()}
    for k, size in [('fit', 600), ('selection', 200), ('confirmation', 300)]:
        if len(partitions[k]) != size:
            raise ValueError('Incorrect partition size: '+k)
        if partitions[k] & set(manifest['excluded_e20_ids']):
            raise ValueError('E20 development overlap.')
        if any(partitions[k] & v for name, v in partitions.items() if name != k):
            raise ValueError('E21 phase overlap.')
    if manifest['train_validation_overlap'] != 0 or manifest['e20_overlap'] != 0:
        raise ValueError('Nonzero declared overlap.')
    expected = json.loads((HERE/'assets_expected.json').read_text())
    for rel, info in expected.items():
        f = a.assets/rel
        if f.stat().st_size != info['bytes'] or sha(f) != info['sha256']:
            raise ValueError('Asset identity mismatch: '+rel)
    # Capture package stack before importing the model. A later phase must match exactly.
    import torch
    if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):
        raise RuntimeError('Real T4 CUDA required; no CPU fallback.')
    identity = {'helpers': {f.name: sha(f) for f in sorted(HERE.iterdir()) if f.is_file()},
                'manifest': sha(manifest_path), 'model_python_files': tree_hash(a.repo),
                'checkpoint': sha(a.assets/'checkpoints/best_model_openad_pn2_partial.t7'),
                'python': sys.version, 'torch': torch.__version__, 'gpu': torch.cuda.get_device_name(0),
                'pip_freeze': subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'], text=True)}
    fit = selected = None
    if a.phase != 'fit':
        fit = verify_record(a.results/'fit/run.json', 'fit', identity)
    if a.phase == 'confirmation':
        selected = verify_record(a.results/'selection/run.json', 'selection', identity)
        if selected['fit_record_sha256'] != sha(a.results/'fit/run.json'):
            raise ValueError('Selection refers to a different fitting record.')
        if selected['winner']['name'] == 'baseline':
            raise RuntimeError('No selection joint gain: baseline locked. Stop without confirmation tuning.')
        # Ensure the selected vector is exactly an originally fitted candidate.
        if selected['winner'] not in fit['candidates']:
            raise ValueError('Locked winner is not an originally fitted candidate.')
    dest = a.results/a.phase
    dest.mkdir(parents=True, exist_ok=False)
    record = {'experiment': 'E21', 'phase': a.phase, 'status': 'started', 'identity': identity}
    def save():
        (dest/'run.json').write_text(json.dumps(record, indent=2)+'\n')
    save()
    try:
        subprocess.run([sys.executable, HERE/'cache.py', '--subset-root', a.assets,
                        '--repo', a.repo, '--checkpoint', a.assets/'checkpoints/best_model_openad_pn2_partial.t7',
                        '--phase', a.phase, '--device', 'cuda', '--output', dest/'cache'], check=True)
        cache, cache_meta = load_cache(dest/'cache', manifest, a.phase)
        record['cache_record_sha256'] = sha(dest/'cache/run.json')
        record['objects'] = len(cache['shape_ids'])
        record['views'] = cache_meta['views']
        if a.phase == 'fit':
            candidates, fitting = fit_candidates(cache)
            record.update(candidates=candidates, fitting=fitting)
        else:
            candidates = fit['candidates'] if a.phase == 'selection' else [fit['candidates'][0], selected['winner'], fit['candidates'][1]]
            rows, count_list = [], []
            base_alarms = base_fractions = None
            for candidate in candidates:
                ct, result, alarms, fractions, _ = evaluate(cache, candidate['thresholds'])
                if base_alarms is None:
                    base_alarms, base_fractions = alarms, fractions
                if np.any(alarms > base_alarms) or np.any(fractions > base_fractions+1e-15):
                    raise ValueError('Alarm monotonicity violation.')
                rows.append(dict(candidate, **result))
                count_list.append(ct)
            record.update(fit_record_sha256=sha(a.results/'fit/run.json'), results=rows,
                          alarm_monotonicity_verified=True)
            write_csv(dest/'candidate_results.csv', [{k: r[k] for k in ['name', 'miou_18', 'miou_19', 'background_point_fpr', 'any_foreground_recall', 'macro_negative_object_any_alarm']} for r in rows])
            if a.phase == 'selection':
                winning_name = choose_candidate(rows)['name']
                record['winner'] = next(c for c in candidates if c['name'] == winning_name)
            else:
                record.update(selection_record_sha256=sha(a.results/'selection/run.json'), winner=selected['winner'])
                ci = intervals(count_list[0], count_list[1])
                record.update(paired_95_intervals=ci,
                              joint_point_estimate_gain=bool(rows[1]['miou_18'] > rows[0]['miou_18'] and rows[1]['background_point_fpr'] < rows[0]['background_point_fpr']),
                              joint_interval_criterion_met=bool(ci['miou_18_difference'][0] > 0 and ci['background_point_fpr_difference'][1] < 0))
                np.savez_compressed(dest/'paired_counts.npz', baseline=count_list[0], adjusted=count_list[1], fit_global=count_list[2], shape_ids=cache['shape_ids'])
            for row in rows:
                write_csv(dest/(row['name']+'_per_action.csv'), row['per_action'])
                print(f"{row['name']}: mIoU18={100*row['miou_18']:.3f}% background FPR={100*row['background_point_fpr']:.3f}%", flush=True)
        record['status'] = 'complete'
        save()
        print(json.dumps({k: record[k] for k in ['phase', 'status', 'winner', 'joint_interval_criterion_met'] if k in record}, indent=2), flush=True)
    except Exception:
        record.update(status='failed', error=traceback.format_exc())
        save()
        raise


if __name__ == '__main__':
    main()
