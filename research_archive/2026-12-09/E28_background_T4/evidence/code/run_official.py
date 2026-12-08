"""Official validation of the fixed E24 epoch-10 ensemble and offset 0.5."""
import argparse
import hashlib
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
LOCAL = next((p for p in HERE.parents if (p/'colab/e22/run_e22.py').is_file()), None)
if LOCAL:
    sys.path[:0] = [str(HERE.parent), str(LOCAL/'colab/e22')]
import run_e22 as ref
from adapter import logits
from audit_labels import audit_annotations, is_negative
from e19_geometry import point_features
from metrics import LABELS, CHECKPOINT_SHA, sha
from run_recall import decision, paired_intervals, select

SEEDS = (20261115, 20261116, 20261117)
EPOCH = 10
OFFSET = 0.5
CANDIDATE = 'e24_epoch10_offset0.5'
UNSHIFTED = 'epoch10_offset0'


def helper_path(name):
    options = [HERE/name]
    if LOCAL:
        options += [LOCAL/'colab/e24/recall'/name, LOCAL/'colab/e22'/name]
    return next((p for p in options if p.is_file()), options[0])


def inspect_choice(dev, conf, dev_sha):
    if (dev['status'] != 'complete' or conf['status'] != 'complete'
            or dev['stage'] != 'development' or conf['stage'] != 'confirmation'
            or dev['identity'] != conf['identity']):
        raise ValueError('Incomplete or changed E24 lock.')
    choice = select(dev['results'])
    if (choice != (EPOCH, OFFSET) or dev['selected_candidate'] != [EPOCH, OFFSET]
            or conf['selected_candidate'] != [EPOCH, OFFSET]
            or conf['development_record_sha256'] != dev_sha
            or conf['all_three_targets_met'] is not True
            or conf['recall_interval_above_minus_2pp'] is not True):
        raise ValueError('The confirmed E24 epoch and offset lock differs.')
    return choice


def verify(a):
    expected = ref.read_json(HERE/'official_assets.json')
    for rel, spec in expected.items():
        p = a.assets/rel
        if p.stat().st_size != spec['bytes'] or sha(p) != spec['sha256']:
            raise ValueError('Official asset identity mismatch: '+rel)
    lock = a.assets/'e24_lock'
    smoke, dev, conf = [ref.read_json(lock/s/'run.json') for s in ('smoke', 'development', 'confirmation')]
    inspect_choice(dev, conf, sha(lock/'development/run.json'))
    ident = conf['identity']
    if (smoke['status'] != 'complete' or smoke['stage'] != 'smoke' or smoke['identity'] != ident
            or smoke['objects'] != 2 or smoke['engineering_only'] is not True
            or dev['smoke_record_sha256'] != sha(lock/'smoke/run.json')
            or conf['smoke_record_sha256'] != sha(lock/'smoke/run.json')):
        raise ValueError('E24 smoke lock differs.')
    for name, digest in (ident['helpers'] | ident['e24_helpers']).items():
        if sha(helper_path(name)) != digest:
            raise ValueError('Confirmed helper source changed: '+name)
    current = {p.relative_to(a.repo).as_posix():sha(p) for p in sorted(a.repo.rglob('*.py'))
               if '__pycache__' not in p.parts}
    if current != ident['model_python_files']:
        raise ValueError('Model source tree differs from E24.')
    if sha(a.assets/'checkpoints/best_model_openad_pn2_partial.t7') != CHECKPOINT_SHA:
        raise ValueError('Wrong released OpenAD checkpoint.')
    e23 = lock/'lock'
    train, previous_dev, previous_conf = [ref.read_json(e23/s/'run.json') for s in ('train', 'development', 'confirmation')]
    if (any(r['status'] != 'complete' for r in (train, previous_dev, previous_conf))
            or train['identity'] != previous_dev['identity'] or train['identity'] != previous_conf['identity']
            or sha(e23/'train/run.json') != previous_dev['training_record_sha256']
            or sha(e23/'train/run.json') != previous_conf['training_record_sha256']
            or sha(e23/'development/run.json') != previous_conf['development_record_sha256']
            or sha(e23/'confirmation/run.json') != ident['e23_confirmation_sha256']):
        raise ValueError('Original E23 checkpoint provenance chain differs.')
    weight_hashes = {}
    for seed in SEEDS:
        key = f'e22_style_{seed}_10'
        weight = e23/'train'/(key+'.pt')
        digest = sha(weight)
        if digest != train['checkpoints'][key]['sha256'] or digest != ident['checkpoint_hashes'][key]:
            raise ValueError('Original adapter weights differ: '+key)
        weight_hashes[key] = digest
    inventory = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'])
    original = (lock/'pip-freeze.txt').read_bytes()
    if hashlib.sha256(original).hexdigest() != ident['pip_freeze_sha256']:
        raise ValueError('Original E24 inventory changed.')
    required = {l for l in original.decode().splitlines()
                if l.startswith(('torch==', 'torchvision==', 'numpy==', 'clip @', 'nvidia-'))}
    if a.device == 'cuda':
        if (not torch.cuda.is_available() or torch.cuda.get_device_name(0) != 'Tesla T4'
                or str(torch.__version__) != ident['torch'] or np.__version__ != ident['numpy']
                or torch.version.cuda != ident['cuda'] or sys.version_info[:2] != (3, 10)
                or len(required) < 4 or not required <= set(inventory.decode().splitlines())):
            raise RuntimeError('Use a real T4 and the verified Python/torch/NumPy/CLIP/CUDA versions.')
    return lock, {'epoch':EPOCH, 'offset':OFFSET, 'weight_hashes':weight_hashes,
                  'e24_development_record_sha256':sha(lock/'development/run.json'),
                  'e24_confirmation_record_sha256':sha(lock/'confirmation/run.json'),
                  'exact_e24_pip_inventory_match':inventory == original,
                  'actual_pip_freeze_sha256':hashlib.sha256(inventory).hexdigest(),
                  'model_python_files':current, 'assets':expected}


def require_smoke(output, split, lock):
    p = output.parent/('smoke_'+split)/'run.json'
    smoke = ref.read_json(p)
    if (smoke['status'] != 'complete' or not smoke['smoke_only'] or smoke['split'] != split
            or smoke['device'] != 'cuda' or smoke['objects'] != 2 or smoke['lock'] != lock
            or smoke['runner_sha256'] != sha(__file__)
            or smoke['protocol_sha256'] != sha(HERE/'OFFICIAL_PROTOCOL.md')):
        raise ValueError('Complete the matching two-object T4 smoke before the full split.')
    return sha(p)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('assets', 'repo', 'output'):
        parser.add_argument('--'+name, required=True, type=Path)
    parser.add_argument('--split', required=True, choices=('partial', 'full'))
    parser.add_argument('--device', default='cuda', choices=('cpu', 'cuda'))
    parser.add_argument('--smoke', action='store_true')
    a = parser.parse_args()
    if a.device == 'cpu' and not a.smoke:
        parser.error('CPU is only allowed for the engineering smoke.')
    a.output.mkdir(parents=True, exist_ok=False)
    record = {'experiment':'E24_official_validation', 'split':a.split, 'status':'started',
              'smoke_only':a.smoke, 'device':a.device, 'scope':'exploratory reused official validation',
              'runner_sha256':sha(__file__), 'protocol_sha256':sha(HERE/'OFFICIAL_PROTOCOL.md'),
              'helpers':{n:sha(helper_path(n)) for n in ('run_recall.py', 'run_e22.py', 'adapter.py',
                                                        'e19_geometry.py', 'metrics.py', 'audit_labels.py')}}
    target = a.output/'run.json'
    ref.save_json(target, record)
    try:
        lock, provenance = verify(a)
        record.update(lock=provenance, python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                      gpu=torch.cuda.get_device_name(0) if a.device == 'cuda' else None)
        if not a.smoke:
            record['smoke_record_sha256'] = require_smoke(a.output, a.split, provenance)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        device = torch.device(a.device)
        model, text, _, _ = ref.setup_model(a.repo, a.assets/'checkpoints/best_model_openad_pn2_partial.t7', device)
        members = []
        for seed in SEEDS:
            adapter = ref.ResidualAdapter().to(device).eval().requires_grad_(False)
            path = lock/'lock/train'/f'e22_style_{seed}_10.pt'
            adapter.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
            members.append(adapter)
        from dataset import AffordNetDataset
        datasets = {name:AffordNetDataset(str(a.assets/'data'), 'val', partial=name == 'partial')
                    for name in ('partial', 'full')}
        presence, conflicts, details, audit = audit_annotations(datasets['full'].all_data,
                                                                datasets['partial'].all_data, LABELS)
        if audit['conflicting_object_action_pairs'] != 14:
            raise ValueError('The validation annotation audit differs.')
        ds = datasets[a.split]
        groups = {}
        for i, row in enumerate(ds.all_data):
            groups.setdefault(str(row['shape_id']), []).append(i)
        ids = sorted(groups)
        views = 4 if a.split == 'partial' else 1
        if len(ids) != 2285 or any(len(g) != views for g in groups.values()):
            raise ValueError('Unexpected validation object/view count.')
        if a.smoke:
            ids = ids[:2]
        predictions = {'baseline':[], UNSHIFTED:[], CANDIDATE:[]}
        ground_truth = []
        start = time.monotonic()
        for index, sid in enumerate(ids, 1):
            samples = [ds[i] for i in groups[sid]]
            xyz = np.stack([x[0] for x in samples]).astype(np.float32)
            gt = np.stack([x[2].reshape(-1) for x in samples])
            if xyz.shape != (views, 2048, 3) or gt.shape != (views, 2048) or not np.isin(gt, np.arange(19)).all():
                raise ValueError('Unexpected coordinates/labels.')
            seed = (1 + int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)) % (2**31)
            torch.manual_seed(seed)
            if a.device == 'cuda':
                torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                features = point_features(model, torch.from_numpy(xyz).permute(0, 2, 1).to(device))
                base = logits(features, text, model.logit_scale)
                ensemble = torch.stack([logits(m(features), text, model.logit_scale) for m in members]).mean(0)
                if not torch.isfinite(base).all() or not torch.isfinite(ensemble).all():
                    raise ValueError('Nonfinite scores.')
                original = ensemble.argmax(-1)
                recovered = decision(ensemble, OFFSET)
                if not torch.equal(original, decision(ensemble, 0.)) or ((original < 18) & (original != recovered)).any():
                    raise ValueError('Background recovery decision is inconsistent.')
                if not a.smoke:
                    ground_truth.append(gt.astype(np.uint8).ravel())
                    for key, pred in (('baseline', base.argmax(-1)), (UNSHIFTED, original), (CANDIDATE, recovered)):
                        predictions[key].append(pred.cpu().numpy().astype(np.uint8).ravel())
            if index == 1 or index % 50 == 0 or index == len(ids):
                print(f'{a.split}: {index}/{len(ids)} objects; {time.monotonic()-start:.1f}s', flush=True)
        record.update(objects=len(ids), views=len(ids)*views, evaluation_seconds=time.monotonic()-start)
        if not a.smoke:
            gt = np.stack(ground_truth)
            pp = {k:np.stack(p) for k,p in predictions.items()}
            negative = np.array([[is_negative(presence, conflicts, sid, ci) for ci in range(18)] for sid in ids])
            table, counts = {}, {}
            for name, pred in pp.items():
                table[name], action, counts[name] = ref.summarize(gt, pred, negative, ids)
                if name != 'baseline':
                    table[name]['point_transitions'] = ref.compare(gt, pp['baseline'], pred)
                ref.csv_rows(a.output/(name+'_per_action.csv'), action)
            ci = paired_intervals(counts['baseline'], counts[CANDIDATE])
            base, changed = table['baseline'], table[CANDIDATE]
            joint = bool(ci['miou_18_difference'][0] > 0 and ci['background_point_fpr_difference'][1] < 0)
            guard = bool(changed['any_foreground_recall'] >= base['any_foreground_recall']-.02-1e-12)
            full_guard = bool(ci['foreground_recall_difference'][0] >= -.02)
            fingerprint = hashlib.sha256(np.ascontiguousarray(counts['baseline'], dtype='<i8').tobytes()).hexdigest()
            reference = ref.read_json(HERE/'e19_baseline_reference.json')[a.split]['baseline_counts_sha256']
            ref.csv_rows(a.output/'annotation_conflicts.csv', details)
            ref.save_json(a.output/'label_audit.json', audit)
            np.savez_compressed(a.output/'predictions.npz', shape_ids=np.asarray(ids), gt=gt,
                                negative=negative, **pp)
            np.savez_compressed(a.output/'paired_counts.npz', shape_ids=np.asarray(ids), **counts)
            record.update(results=table, paired_95_intervals=ci, joint_interval_criterion_met=joint,
                          recall_guardrail_met=guard, all_three_targets_met=joint and guard,
                          recall_interval_above_minus_2pp=full_guard,
                          baseline_counts_sha256=fingerprint, baseline_matches_E19_reference=fingerprint == reference,
                          predictions_sha256=sha(a.output/'predictions.npz'),
                          paired_counts_sha256=sha(a.output/'paired_counts.npz'))
            print('Fixed E24 results:', table[CANDIDATE], 'Paired intervals:', ci,
                  'All three targets:', joint and guard, 'Full recall interval within limit:', full_guard, flush=True)
        record['status'] = 'complete'
        ref.save_json(target, record)
        print(a.split, 'smoke (no metrics)' if a.smoke else 'full evaluation', 'complete.', flush=True)
    except Exception as exc:
        ref.save_json(target, dict(record, status='failed', error=str(exc)))
        raise


if __name__ == '__main__':
    main()
