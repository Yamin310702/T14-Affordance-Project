"""Run E22's isolated smoke, training, development and locked confirmation stages."""
import argparse
import csv
import hashlib
import json
import pickle
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from adapter import ResidualAdapter, class_weights, logits
from audit_labels import audit_annotations, is_negative
from e19_geometry import point_features
from metrics import CHECKPOINT_SHA, LABELS, counts, intervals, score, sha

HERE = Path(__file__).resolve().parent
SEED = 20261115
EPOCHS = (2, 5, 10)
SPLITS = {'adapter_train': 1000, 'development': 250, 'confirmation': 350}
SHAPE = (4, 2048, 512)
FILES = ('run_e22.py', 'adapter.py', 'audit_labels.py', 'e19_geometry.py',
         'metrics.py', 'assets_expected.json', 'PROTOCOL.md')


def save_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def read_json(path):
    return json.loads(path.read_text())


def csv_rows(path, rows):
    if rows:
        with path.open('w', newline='') as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def verify_assets(root, split):
    expected = read_json(HERE/'assets_expected.json')
    common = {'split_manifest.json', 'best_model_openad_pn2_partial.t7'}

    for rel, info in expected.items():
        if rel in common or rel.startswith(split+'/'):
            p = root/rel
            if p.stat().st_size != info['bytes'] or sha(p) != info['sha256']:
                raise ValueError('Asset identity mismatch: '+rel)

    manifest = read_json(root/'split_manifest.json')
    seen = set(manifest['excluded_prior_development'])
    if len(seen) != 1500 or manifest['labels'] != LABELS:
        raise ValueError('Wrong exclusions or action order.')
    for phase, n in SPLITS.items():
        details = manifest['splits'][phase]
        ids = details['shape_ids']
        if len(ids) != n or len(set(ids)) != n or sorted(ids) != ids or set(ids) & seen:
            raise ValueError('Invalid split IDs: '+phase)
        if details['views'] != 4*n:
            raise ValueError('Expected four views per object.')
        seen.update(ids)
    return manifest


def load_rows(assets, split, manifest, audit=False, out=None, limit=None):
    # Only read the packaged, hash-verified local inputs.
    with (assets/split/'partial_view_train_data.pkl').open('rb') as f:
        rows = pickle.load(f)
    ids = [str(row['shape_id']) for row in rows]
    if ids != manifest['splits'][split]['shape_ids']:
        raise ValueError('Data object order differs from reserved split.')
    rows = rows[:limit]
    if not audit:
        return rows, None
    with (assets/split/'full_shape_train_data.pkl').open('rb') as f:
        full = pickle.load(f)
    if [str(row['shape_id']) for row in full] != ids:
        raise ValueError('Full label object order differs from reserved split.')

    def audit_row(row, data):
        return {'shape_id': row['shape_id'], 'semantic class': row['semantic class'],
                'affordance': row['affordance'], 'data_info': data}

    full_rows = [audit_row(row, row['full_shape']) for row in full]
    partial_rows = [audit_row(row, view) for row in rows for view in row['partial'].values()]
    presence, conflicts, details, audit_data = audit_annotations(full_rows, partial_rows, LABELS)
    save_json(out/'label_audit.json', audit_data)
    csv_rows(out/'annotation_conflicts.csv', details)
    neg = np.array([[is_negative(presence, conflicts, sid, c) for c in range(18)] for sid in ids])
    return rows, neg


def setup_model(repo, checkpoint, device):
    sys.path.insert(0, str(repo.resolve()))
    from dataset.AffordanceNet import pc_normalize
    from models.openad_pn2 import OpenAD_PN2, cls_encoder
    if sha(checkpoint) != CHECKPOINT_SHA:
        raise ValueError('Wrong partial OpenAD checkpoint.')
    model = OpenAD_PN2({}, 19).to(device).eval().requires_grad_(False)
    model.load_state_dict(torch.load(checkpoint, map_location=device, weights_only=True), strict=True)
    cls_encoder.to(device).float().eval().requires_grad_(False)
    cls_encoder.device = device
    with torch.no_grad():
        text = cls_encoder(LABELS + ['none'])
    if text.shape != (512, 19) or not torch.isfinite(text).all():
        raise ValueError('Unexpected canonical text features.')
    return model, text, pc_normalize, cls_encoder


def labels(row):
    y = np.stack([np.asarray(v['label']).reshape(-1) for v in row['partial'].values()])
    if y.shape != SHAPE[:2] or not np.isin(y, np.arange(19)).all():
        raise ValueError('Expected four ordered views with valid class slots.')
    return y.astype(np.uint8)


def extract(row, model, normalize, device):
    xyz = np.stack([normalize(v['coordinate'].astype(np.float32))[0]
                    for v in row['partial'].values()])
    seed = (1+int(hashlib.sha256(str(row['shape_id']).encode()).hexdigest()[:8], 16)) % (2**31)
    torch.manual_seed(seed)
    if device.type == 'cuda':
        torch.cuda.manual_seed_all(seed)
    with torch.no_grad():
        x = torch.from_numpy(xyz).permute(0, 2, 1).to(device)
        features = point_features(model, x)
    if features.shape != SHAPE or not torch.isfinite(features).all():
        raise ValueError('Unexpected point features.')
    return features


def fresh_adapter(device):
    torch.manual_seed(SEED)
    return ResidualAdapter().to(device)


def optimizer(adapter):
    return torch.optim.AdamW(adapter.parameters(), lr=.001, weight_decay=.0001)


def step(adapter, opt, f, y, text, scale, weight):
    opt.zero_grad(set_to_none=True)
    scores = logits(adapter(f), text, scale)
    loss = torch.nn.functional.cross_entropy(scores.reshape(-1, 19), y.reshape(-1), weight=weight, reduction='none')
    # Explicit weighted mean per object, including all four views.
    loss = loss.sum() / weight[y.reshape(-1)].sum()
    if not torch.isfinite(loss):
        raise ValueError('Nonfinite training loss.')
    loss.backward()
    opt.step()
    return float(loss.detach())


def state_digest(model):
    h = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        h.update(name.encode())
        h.update(tensor.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def smoke(rows, model, text, normalize, encoder, device):
    adapter = fresh_adapter(device)
    frozen = state_digest(model), state_digest(encoder)
    initial = state_digest(adapter)
    pairs = [(extract(row, model, normalize, device), torch.tensor(labels(row), device=device).long())
             for row in rows]
    scale = model.logit_scale.detach()
    for f, _ in pairs:
        with torch.no_grad():
            base, adjusted = logits(f, text, scale), logits(adapter(f), text, scale)
            if not torch.isfinite(base).all() or not torch.equal(base, adjusted) or not torch.equal(base.argmax(-1), adjusted.argmax(-1)):
                raise ValueError('Identity initialization differs from canonical baseline.')
    opt = optimizer(adapter)
    f = torch.cat([p[0] for p in pairs])
    y = torch.cat([p[1] for p in pairs])
    loss = step(adapter, opt, f, y, text, scale, torch.ones(19, device=device))
    grads = [p.grad for p in adapter.parameters()]
    if (not all(g is not None and torch.isfinite(g).all() for g in grads)
            or not any(torch.count_nonzero(g) for g in grads) or initial == state_digest(adapter)
            or any(p.grad is not None for m in (model, encoder) for p in m.parameters())
            or frozen != (state_digest(model), state_digest(encoder))):
        raise ValueError('Adapter-only update check failed.')
    return {'objects': len(rows), 'views': 4*len(rows), 'identity_logits_and_labels_exact': True,
            'loss': loss, 'adapter_updated': True, 'backbone_and_text_unchanged': True}


def train(rows, model, text, normalize, device, out):
    adapter = fresh_adapter(device)
    opt = optimizer(adapter)
    y = np.stack([labels(row) for row in rows])
    support = np.bincount(y.ravel(), minlength=19)
    weight = class_weights(support, device)
    path = out/'train_features.npy'
    needed = len(rows)*int(np.prod(SHAPE))*4
    if shutil.disk_usage(out).free < needed + (1 << 30):
        raise OSError(f'Need about {needed/1e9:.1f} GB plus 1 GiB free for temporary training features.')
    cache = np.lib.format.open_memmap(path, mode='w+', dtype=np.float32, shape=(len(rows), *SHAPE))
    for i, row in enumerate(rows):
        cache[i] = extract(row, model, normalize, device).cpu().numpy()
        if (i+1) % 50 == 0:
            print(f'Training features: {i+1}/{len(rows)} objects', flush=True)
    cache.flush()
    rng = np.random.default_rng(SEED)
    epochs, artifacts = [], {}
    scale = model.logit_scale.detach()
    for epoch in range(1, EPOCHS[-1]+1):
        losses = []
        started = time.monotonic()
        for idx in rng.permutation(len(rows)):
            f = torch.from_numpy(cache[idx]).to(device)
            target = torch.from_numpy(y[idx]).to(device=device, dtype=torch.long)
            losses.append(step(adapter, opt, f, target, text, scale, weight))
        epochs.append({'epoch': epoch, 'mean_loss': float(np.mean(losses)), 'seconds': time.monotonic()-started})
        if epoch in EPOCHS:
            weights = out/f'epoch_{epoch}.pt'
            torch.save(adapter.state_dict(), weights)
            artifacts[str(epoch)] = {'name': weights.name, 'sha256': sha(weights)}
        save_json(out/'training_progress.json', epochs)
        print(f'Epoch {epoch}: mean loss {epochs[-1]["mean_loss"]:.5f}', flush=True)
    del cache
    path.unlink()
    return {'objects': len(rows), 'epochs': epochs, 'class_counts': support.tolist(),
            'class_weights': weight.tolist(), 'checkpoints': artifacts}


def summarize(gt, preds, negative, ids):
    by_object = np.stack([counts(y, p) for y, p in zip(gt, preds)])
    supports = by_object.sum(0)
    aggregate = score(supports)
    iou = np.divide(supports[:, 0], supports.sum(-1), out=np.full(19, np.nan), where=supports.sum(-1)>0)
    pred_counts = np.stack([np.bincount(p, minlength=19) for p in preds])
    rows = []
    for c, name in enumerate(LABELS + ['none']):
        tp, fp, fn = supports[c]
        n = negative[:, c] if c < 18 else np.zeros(len(ids), dtype=bool)
        rows.append({'action': name, 'iou': float(iou[c]) if np.isfinite(iou[c]) else None,
                     'gt_points': int(tp+fn), 'gt_objects': int(((by_object[:, c, 0]+by_object[:, c, 2])>0).sum()),
                     'tp': int(tp), 'fp': int(fp), 'fn': int(fn), 'negative_objects': int(n.sum()),
                     'negative_any_alarm': float((pred_counts[n, c]>0).mean()) if n.any() else None,
                     'negative_fp_point_fraction': float((pred_counts[n,c]/gt.shape[1]).mean()) if n.any() else None})
    for key in ('negative_any_alarm', 'negative_fp_point_fraction'):
        valid = [r[key] for r in rows if r[key] is not None]
        aggregate['macro_'+key] = float(np.mean(valid)) if valid else None
    return aggregate, rows, by_object


def compare(gt, baseline, adjusted):
    wrong = (gt < 18) & (baseline < 18) & (baseline != gt)
    after_wrong = (gt < 18) & (adjusted < 18) & (adjusted != gt)
    return {'baseline_wrong_action_points': int(wrong.sum()),
            'wrong_action_corrected': int((wrong & (adjusted == gt)).sum()),
            'new_wrong_action': int((after_wrong & ~wrong).sum()),
            'correct_action_lost': int(((gt < 18) & (baseline == gt) & (adjusted != gt)).sum()),
            'new_background_false_alarms': int(((gt == 18) & (baseline == 18) & (adjusted < 18)).sum()),
            'background_false_alarms_removed': int(((gt == 18) & (baseline < 18) & (adjusted == 18)).sum())}


def evaluate(rows, negative, adapters, model, text, normalize, device, out):
    targets, predictions = [], {'baseline': []} | {f'epoch_{e}': [] for e in adapters}
    ids = [str(row['shape_id']) for row in rows]
    for i, row in enumerate(rows):
        f = extract(row, model, normalize, device)
        targets.append(labels(row).ravel())
        with torch.no_grad():
            for key, features in [('baseline', f)] + [(f'epoch_{e}', a(f)) for e,a in adapters.items()]:
                scores = logits(features, text, model.logit_scale)
                if not torch.isfinite(scores).all():
                    raise ValueError('Nonfinite evaluation scores.')
                predictions[key].append(scores.argmax(-1).cpu().numpy().astype(np.uint8).ravel())
        if (i+1) % 50 == 0:
            print(f'Evaluated {i+1}/{len(rows)} objects', flush=True)
    gt = np.stack(targets)
    pp = {k: np.stack(p) for k,p in predictions.items()}
    table, object_counts = {}, {}
    for k, pred in pp.items():
        table[k], detail, object_counts[k] = summarize(gt, pred, negative, ids)
        csv_rows(out/f'{k}_per_action.csv', detail)
        if k != 'baseline':
            table[k]['point_transitions'] = compare(gt, pp['baseline'], pred)
        print(k, table[k], flush=True)
    path = out/'predictions.npz'
    np.savez_compressed(path, shape_ids=np.asarray(ids), gt=gt, negative=negative, **pp)
    return table, object_counts, sha(path)


def choose(table):
    base = table['baseline']
    qualifying = [e for e in EPOCHS if table[f'epoch_{e}']['miou_18'] > base['miou_18']
                  and table[f'epoch_{e}']['background_point_fpr'] < base['background_point_fpr']]
    return min(qualifying, key=lambda e: (-table[f'epoch_{e}']['miou_18'],
                                          table[f'epoch_{e}']['background_point_fpr'], e), default=None)


def identity(args):
    return {'helpers': {name: sha(HERE/name) for name in FILES},
            'manifest': sha(args.assets/'split_manifest.json'),
            'checkpoint': sha(args.assets/'best_model_openad_pn2_partial.t7'),
            'model_python_files': {str(p.relative_to(args.repo)): sha(p)
                                   for p in sorted(args.repo.rglob('*.py')) if '__pycache__' not in p.parts},
            'python': sys.version, 'torch': str(torch.__version__), 'numpy': np.__version__,
            'cuda': torch.version.cuda, 'gpu': torch.cuda.get_device_name(0) if args.device == 'cuda' else None,
            'pip_freeze_sha256': hashlib.sha256(subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'])).hexdigest()}


def read_stage(root, stage, match):
    path = root/stage/'run.json'
    record = read_json(path)
    if record['status'] != 'complete' or record['stage'] != stage or record['identity'] != match:
        raise ValueError('Incomplete or mismatched stage lock: '+stage)
    return path, record


def confirmed_epoch(dev, training, training_sha):
    selected = dev['selected_epoch']
    if selected is None:
        raise ValueError('No development checkpoint qualified. Stop; do not open confirmation.')
    if (selected not in EPOCHS or selected != choose(dev['results'])
            or dev['training_record_sha256'] != training_sha
            or dev['selected_weights_sha256'] != training['checkpoints'][str(selected)]['sha256']):
        raise ValueError('Development choice or training lock mismatch.')
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', required=True, choices=('smoke', 'train', 'development', 'confirmation'))
    for key in ('assets', 'repo', 'run'):
        parser.add_argument('--'+key, required=True, type=Path)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    a = parser.parse_args()
    if a.device == 'cpu' and a.stage != 'smoke':
        parser.error('CPU is only for the two-object engineering smoke check.')
    if a.device == 'cuda' and (not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0)):
        raise RuntimeError('Real T4 required; no CPU fallback.')
    torch.set_num_threads(4)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    split = 'adapter_train' if a.stage in ('smoke', 'train') else a.stage
    match = identity(a)
    result = {}
    if a.stage == 'train':
        smoke_path, checked = read_stage(a.run, 'smoke', match)
        if checked['identity_logits_and_labels_exact'] is not True or checked['adapter_updated'] is not True or checked['backbone_and_text_unchanged'] is not True:
            raise ValueError('Successful T4 smoke check required.')
        result['smoke_record_sha256'] = sha(smoke_path)
    if a.stage in ('development', 'confirmation'):
        train_path, training = read_stage(a.run, 'train', match)
        result['training_record_sha256'] = sha(train_path)
    if a.stage == 'confirmation':
        dev_path, dev = read_stage(a.run, 'development', match)
        selected = confirmed_epoch(dev, training, sha(train_path))
        result.update(development_record_sha256=sha(dev_path), selected_epoch=selected,
                      selected_weights_sha256=dev['selected_weights_sha256'])
    # Do not verify/read the confirmation data until a development winner is locked.
    manifest = verify_assets(a.assets, split)
    out = a.run/a.stage
    out.mkdir(parents=True, exist_ok=False)
    record = {'experiment': 'E22', 'status': 'started', 'stage': a.stage, 'identity': match}
    save_json(out/'run.json', record)
    try:
        device = torch.device(a.device)
        model, text, normalize, encoder = setup_model(a.repo, a.assets/'best_model_openad_pn2_partial.t7', device)
        rows, negative = load_rows(a.assets, split, manifest, audit=a.stage in ('development', 'confirmation'),
                                  out=out, limit=2 if a.stage == 'smoke' else None)
        if a.stage == 'smoke':
            result.update(smoke(rows, model, text, normalize, encoder, device))
        elif a.stage == 'train':
            result.update(train(rows, model, text, normalize, device, out))
        else:
            adapters = {}
            for e in (EPOCHS if a.stage == 'development' else (selected,)):
                entry = training['checkpoints'][str(e)]
                path = a.run/'train'/f'epoch_{e}.pt'
                if entry['name'] != path.name or sha(path) != entry['sha256']:
                    raise ValueError('Adapter weights changed: '+str(path))
                adapter = fresh_adapter(device)
                adapter.load_state_dict(torch.load(path, map_location=device, weights_only=True), strict=True)
                adapters[e] = adapter.eval()
            table, by_object, digest = evaluate(rows, negative, adapters, model, text, normalize, device, out)
            result.update(objects=len(rows), views=4*len(rows), results=table, predictions_sha256=digest)
            if a.stage == 'development':
                selected = choose(table)
                result.update(selected_epoch=selected,
                              selected_weights_sha256=training['checkpoints'][str(selected)]['sha256'] if selected else None)
                print(f'Development selected epoch: {selected}', flush=True)
            else:
                ci = intervals(by_object['baseline'], by_object[f'epoch_{selected}'])
                result.update(paired_95_intervals=ci,
                              joint_interval_criterion_met=ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0)
                print('Paired intervals and joint criterion:', ci, result['joint_interval_criterion_met'], flush=True)
            np.savez_compressed(out/'paired_counts.npz', **by_object)
        save_json(out/'run.json', dict(record, status='complete', **result))
        print(f'{a.stage} complete.', flush=True)
    except Exception as exc:
        save_json(out/'run.json', dict(record, status='failed', error=str(exc)))
        raise


if __name__ == '__main__':
    main()
