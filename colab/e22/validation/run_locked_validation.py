"""Compare the verified E22 epoch-5 adapter with its unchanged OpenAD baseline."""
import argparse
import hashlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
if (HERE.parent/'adapter.py').exists():
    sys.path.insert(0, str(HERE.parent))
from adapter import logits, ResidualAdapter
from audit_labels import audit_annotations, is_negative
from e19_geometry import point_features
from metrics import LABELS, intervals, sha
from run_e22 import (confirmed_epoch, setup_model, summarize, compare, csv_rows,
                     read_json, save_json)


def verify_lock(assets, repo, device):
    expected = read_json(HERE/'validation_assets_expected.json')
    for relative, info in expected.items():
        file = assets/relative
        if file.stat().st_size != info['bytes'] or sha(file) != info['sha256']:
            raise ValueError('E22 validation asset identity mismatch: '+relative)
    lock = assets/'lock'
    records = [read_json(lock/s/'run.json') for s in ('smoke','train','development','confirmation')]
    smoke, training, dev, conf = records
    if any(r['status']!='complete' or r['stage']!=s or r['identity']!=training['identity']
           for r,s in zip(records, ('smoke','train','development','confirmation'))):
        raise ValueError('Stage identities or completion state differ.')
    train_sha = sha(lock/'train/run.json')
    epoch = confirmed_epoch(dev, training, train_sha)
    weights = lock/'train/epoch_5.pt'
    if (epoch != 5 or conf['selected_epoch'] != epoch or conf['joint_interval_criterion_met'] is not True
            or training['smoke_record_sha256'] != sha(lock/'smoke/run.json')
            or conf['training_record_sha256'] != train_sha
            or conf['development_record_sha256'] != sha(lock/'development/run.json')
            or conf['selected_weights_sha256'] != dev['selected_weights_sha256']
            or sha(weights) != dev['selected_weights_sha256']):
        raise ValueError('Epoch-5 lock chain mismatch.')
    identity = training['identity']
    for name, digest in identity['helpers'].items():
        file = HERE/name if (HERE/name).is_file() else HERE.parent/name
        if sha(file) != digest:
            raise ValueError('E22 helper changed: '+name)
    current_model = {str(p.relative_to(repo)): sha(p) for p in sorted(repo.rglob('*.py'))
                     if '__pycache__' not in p.parts}
    if current_model != identity['model_python_files']:
        raise ValueError('Model Python files differ from E22 T4 development.')
    inventory = subprocess.check_output([sys.executable, '-m', 'pip', 'freeze'])
    same_inventory = hashlib.sha256(inventory).hexdigest() == identity['pip_freeze_sha256']
    pinned = [x for x in (lock/'pip-freeze.txt').read_text().splitlines()
              if x.startswith(('torch==','torchvision==','numpy==','clip @','nvidia-'))]
    if device == 'cuda':
        if (not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0)
                or str(torch.__version__) != identity['torch'] or torch.version.cuda != identity['cuda']
                or np.__version__ != identity['numpy'] or sys.version_info[:2] != (3,10)):
            raise RuntimeError('The locked CUDA path requires a T4 and the pinned Python/torch/NumPy stack.')
        if len(pinned) < 4 or not set(pinned) <= set(inventory.decode().splitlines()):
            raise RuntimeError('Pinned torch/vision/NumPy/CLIP or NVIDIA dependency versions differ.')
    return weights, {'locked_epoch': epoch, 'weights_sha256': sha(weights),
                     'training_record_sha256': train_sha, 'development_record_sha256': sha(lock/'development/run.json'),
                     'confirmation_record_sha256': sha(lock/'confirmation/run.json'),
                     'full_pip_inventory_matches_development': same_inventory,
                     'actual_pip_inventory_sha256': hashlib.sha256(inventory).hexdigest(),
                     'assets': expected, 'model_python_files': current_model}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    for key in ('assets','repo','output'):
        ap.add_argument('--'+key, required=True, type=Path)
    ap.add_argument('--split', required=True, choices=('partial','full'))
    ap.add_argument('--device', default='cuda', choices=('cpu','cuda'))
    ap.add_argument('--smoke', action='store_true')
    a = ap.parse_args()
    if a.device == 'cpu' and not a.smoke:
        ap.error('CPU is allowed only for the engineering smoke.')
    a.output.mkdir(parents=True, exist_ok=False)
    record = {'experiment': 'E22_locked_validation', 'split': a.split, 'device': a.device,
              'smoke_only': a.smoke, 'scope': 'exploratory reused official validation',
              'status': 'started', 'runner_sha256': sha(__file__),
              'protocol_sha256': sha(HERE/'VALIDATION_PROTOCOL.md')}
    out = a.output/'run.json'
    save_json(out,record)
    try:
        weights, lock = verify_lock(a.assets, a.repo, a.device)
        record.update(lock=lock, torch=str(torch.__version__), numpy=np.__version__, python=sys.version,
                      gpu=torch.cuda.get_device_name(0) if a.device=='cuda' else None)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32=False
        torch.backends.cudnn.allow_tf32=False
        torch.backends.cudnn.benchmark=False
        device=torch.device(a.device)
        model, text, _, _=setup_model(a.repo,a.assets/'checkpoints/best_model_openad_pn2_partial.t7',device)
        from dataset import AffordNetDataset
        adapter=ResidualAdapter().to(device).eval().requires_grad_(False)
        adapter.load_state_dict(torch.load(weights,map_location=device,weights_only=True),strict=True)
        data=a.assets/'data'
        full=AffordNetDataset(str(data),'val',partial=False)
        part=AffordNetDataset(str(data),'val',partial=True)
        presence, conflicts, details, audit=audit_annotations(full.all_data,part.all_data,LABELS)
        if audit['conflicting_object_action_pairs'] != 14:
            raise ValueError('The official validation label audit changed.')
        dataset=part if a.split=='partial' else full
        groups={}
        for i,r in enumerate(dataset.all_data):
            groups.setdefault(str(r['shape_id']),[]).append(i)
        ids=sorted(groups)
        views=4 if a.split=='partial' else 1
        if len(ids)!=2285 or any(len(g)!=views for g in groups.values()):
            raise ValueError('Validation object/view count changed.')
        if a.smoke:
            ids=ids[:2]
        targets, baselines, adjustments=[],[],[]
        started=time.monotonic()
        for index,sid in enumerate(ids,1):
            samples=[dataset[i] for i in groups[sid]]
            xyz=np.stack([x[0] for x in samples]).astype(np.float32)
            gt=np.stack([x[2].reshape(-1) for x in samples])
            if xyz.shape!=(views,2048,3) or gt.shape!=(views,2048) or not np.isin(gt,np.arange(19)).all():
                raise ValueError('Unexpected point shape or ground truth.')
            seed=(1+int(hashlib.sha256(sid.encode()).hexdigest()[:8],16))%(2**31)
            torch.manual_seed(seed)
            if a.device=='cuda':
                torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                f=point_features(model,torch.from_numpy(xyz).permute(0,2,1).to(device))
                b=logits(f,text,model.logit_scale)
                p=logits(adapter(f),text,model.logit_scale)
                if (f.shape!=(views,2048,512) or b.shape!=(views,2048,19) or p.shape!=b.shape
                        or not torch.isfinite(b).all() or not torch.isfinite(p).all()):
                    raise ValueError('Nonfinite or invalid scores.')
                if not a.smoke:
                    baselines.append(b.argmax(-1).cpu().numpy().astype(np.uint8).ravel())
                    adjustments.append(p.argmax(-1).cpu().numpy().astype(np.uint8).ravel())
                    targets.append(gt.astype(np.uint8).ravel())
            if index==1 or index%50==0 or index==len(ids):
                print(f'{a.split}: {index}/{len(ids)} objects; {time.monotonic()-started:.1f}s',flush=True)
        record.update(objects=len(ids),views=len(ids)*views)
        if not a.smoke:
            gt, b, p=map(np.stack,(targets,baselines,adjustments))
            neg=np.array([[is_negative(presence,conflicts,sid,c) for c in range(18)] for sid in ids])
            scores, rows, base_counts=summarize(gt,b,neg,ids)
            modified, mods, adapted_counts=summarize(gt,p,neg,ids)
            modified['point_transitions']=compare(gt,b,p)
            ci=intervals(base_counts,adapted_counts)
            fingerprint=hashlib.sha256(np.ascontiguousarray(base_counts,dtype='<i8').tobytes()).hexdigest()
            reference=read_json(HERE/'e19_baseline_reference.json')[a.split]['baseline_counts_sha256']
            np.savez_compressed(a.output/'predictions.npz',shape_ids=np.asarray(ids),gt=gt,negative=neg,baseline=b,epoch_5=p)
            np.savez_compressed(a.output/'paired_counts.npz',shape_ids=np.asarray(ids),baseline=base_counts,epoch_5=adapted_counts)
            csv_rows(a.output/'baseline_per_action.csv',rows)
            csv_rows(a.output/'epoch_5_per_action.csv',mods)
            csv_rows(a.output/'annotation_conflicts.csv',details)
            save_json(a.output/'label_audit.json',audit)
            record.update(results={'baseline':scores,'epoch_5':modified},paired_95_intervals=ci,
                          joint_interval_criterion_met=ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0,
                          predictions_sha256=sha(a.output/'predictions.npz'),
                          paired_counts_sha256=sha(a.output/'paired_counts.npz'),
                          baseline_counts_sha256=fingerprint,baseline_matches_E19_reference=fingerprint==reference)
            print(json.dumps({k:record[k] for k in ('results','paired_95_intervals','joint_interval_criterion_met','baseline_matches_E19_reference')},indent=2))
        record['status']='complete'
        save_json(out,record)
        print(f'{a.split}: {"smoke (no metrics)" if a.smoke else "evaluation"} complete.',flush=True)
    except Exception as exc:
        save_json(out,dict(record,status='failed',error=str(exc)))
        raise


if __name__=='__main__':
    main()
