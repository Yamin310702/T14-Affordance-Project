"""Locked E20 validation; no scalar search or prompt selection is permitted."""
from pathlib import Path
import argparse,hashlib,json,sys,time,traceback
import numpy as np
from run_e20 import LABELS,CHECKPOINT_SHA,sha,predict,evaluate,intervals,write_csv
from audit_labels import audit_annotations,is_negative
from e19_geometry import point_features


def load_lock(folder):
    calibration_file=folder/'locked_calibration_t4.json'
    confirmation_file=folder/'locked_confirmation_t4.json'
    cal=json.loads(calibration_file.read_text());con=json.loads(confirmation_file.read_text())
    if cal['status']!='complete' or con['status']!='complete' or cal['phase']!='calibration' or con['phase']!='confirmation':
        raise ValueError('Incomplete or incorrectly scoped development records.')
    if cal['device']!='cuda' or con['device']!='cuda' or cal['gpu_name']!='Tesla T4' or con['gpu_name']!='Tesla T4':
        raise ValueError('These locks must be from completed T4 development.')
    if not con['joint_interval_criterion_met'] or not cal['joint_point_estimate_gain']:
        raise ValueError('Development did not pass the locked joint-gain criterion.')
    if con['locked_setting_sha256']!=sha(calibration_file):
        raise ValueError('Confirmation did not use this exact calibration record.')
    for key in ['device','torch_version','protocol_sha256','runner_sha256','geometry_sha256','audit_sha256','checkpoint_sha256','subset_manifest_sha256','selected_b']:
        if cal[key]!=con[key]:raise ValueError('Development record mismatch: '+key)
    for key,name in [('runner_sha256','run_e20.py'),('geometry_sha256','e19_geometry.py'),('audit_sha256','audit_labels.py'),('protocol_sha256','PROTOCOL.md')]:
        if cal[key]!=sha(folder/name):raise ValueError('Development helper changed after locking: '+name)
    return cal,con


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',type=Path,required=True);p.add_argument('--data',type=Path,required=True)
    p.add_argument('--checkpoint',type=Path,required=True);p.add_argument('--split',choices=['partial','full'],required=True)
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda');p.add_argument('--max-shapes',type=int,default=0)
    p.add_argument('--output',type=Path,required=True)
    a=p.parse_args()
    if a.max_shapes<0:p.error('max-shapes must be nonnegative.')
    if a.device=='cpu' and a.max_shapes==0:p.error('CPU is permitted only for explicitly limited implementation checks, not locked T4 validation.')
    helper=Path(__file__).resolve().parent;cal,con=load_lock(helper);b=float(cal['selected_b'])
    a.output.mkdir(parents=True,exist_ok=False)
    meta={'experiment':'E20_locked_validation','status':'preflight','split':a.split,'device':a.device,'selected_b':b,
          'max_shapes':a.max_shapes,'checkpoint_sha256':sha(a.checkpoint),'runner_sha256':sha(__file__),
          'calibration_record_sha256':sha(helper/'locked_calibration_t4.json'),
          'confirmation_record_sha256':sha(helper/'locked_confirmation_t4.json'),
          'development_runner_sha256':cal['runner_sha256'],'development_protocol_sha256':cal['protocol_sha256'],
          'geometry_sha256':cal['geometry_sha256'],'audit_sha256':cal['audit_sha256'],
          'claim_scope':'limited implementation check only' if a.max_shapes else 'exploratory reused official validation; no validation scalar tuning',
          'input_control':'same partial-trained checkpoint for partial views and full shapes',
          'precision':'float32; no autocast or TF32','seed':1,'bootstrap_resamples':2000,
          'validation_protocol_sha256':sha(helper/'VALIDATION_PROTOCOL.md')}
    def save():(a.output/'run.json').write_text(json.dumps(meta,indent=2)+'\n')
    save()
    try:
        if meta['checkpoint_sha256']!=CHECKPOINT_SHA or meta['checkpoint_sha256']!=cal['checkpoint_sha256']:
            raise ValueError('Checkpoint differs from development.')
        expected=json.loads((helper/'validation_assets_expected.json').read_text())
        for name in ['partial_view_val_data.pkl','full_shape_val_data.pkl']:
            path=a.data/name;identity=expected['data/'+name]
            if path.stat().st_size!=identity['bytes'] or sha(path)!=identity['sha256']:
                raise ValueError('Validation input differs: '+name)
        meta['dataset_files']={name:sha(a.data/name) for name in ['partial_view_val_data.pkl','full_shape_val_data.pkl']}
        import torch
        if a.device=='cuda':
            if not torch.cuda.is_available() or 'T4' not in torch.cuda.get_device_name(0):raise RuntimeError('A real T4 is required; no fallback.')
            if torch.__version__!=cal['torch_version']:raise ValueError('PyTorch differs from the T4 development lock; use the pinned environment.')
        torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False;torch.backends.cudnn.benchmark=False
        meta.update(torch_version=torch.__version__,gpu_name=torch.cuda.get_device_name(0) if a.device=='cuda' else None)
        sys.path.insert(0,str(a.repo))
        from dataset import AffordNetDataset
        from models.openad_pn2 import OpenAD_PN2,cls_encoder
        device=torch.device(a.device);torch.manual_seed(1);np.random.seed(1)
        cls_encoder.clip_model.to(device).float();cls_encoder.device=device;cls_encoder.eval()
        model=OpenAD_PN2({},19).to(device).eval();model.load_state_dict(torch.load(a.checkpoint,map_location=device,weights_only=True),strict=True)
        for parameter in model.parameters():parameter.requires_grad_(False)
        full=AffordNetDataset(str(a.data),'val',partial=False);partial=AffordNetDataset(str(a.data),'val',partial=True)
        presence,conflicts,details,audit=audit_annotations(full.all_data,partial.all_data,LABELS)
        dataset=partial if a.split=='partial' else full
        groups={}
        for i,row in enumerate(dataset.all_data):groups.setdefault(str(row['shape_id']),[]).append(i)
        ids=sorted(groups)
        if a.max_shapes:ids=ids[:a.max_shapes]
        if not ids:raise ValueError('No validation objects.')
        (a.output/'shape_ids.txt').write_text('\n'.join(ids)+'\n')
        (a.output/'label_audit.json').write_text(json.dumps(audit,indent=2)+'\n')
        if details:write_csv(a.output/'annotation_conflicts.csv',details)
        meta.update(status='running',objects=len(ids),views=sum(len(groups[s]) for s in ids),label_audit=audit);save()
        with torch.inference_mode():text=cls_encoder(LABELS+['none'])
        offsets=[0];margins=[];foreground=[];groundtruth=[];negatives=[];started=time.monotonic()
        for oi,sid in enumerate(ids,1):
            samples=[dataset[i] for i in groups[sid]]
            xyz=np.stack([r[0] for r in samples]).astype(np.float32);gt=np.stack([r[2].reshape(-1) for r in samples]).astype(np.uint8).ravel()
            seed=(1+int(hashlib.sha256(sid.encode()).hexdigest()[:8],16))%(2**31);torch.manual_seed(seed)
            if a.device=='cuda':torch.cuda.manual_seed_all(seed)
            with torch.inference_mode():
                feat=point_features(model,torch.from_numpy(xyz).permute(0,2,1).to(device))
                den=torch.norm(feat,dim=2,keepdim=True)@torch.norm(text,dim=0,keepdim=True)
                logits=model.logit_scale*(feat@text)/den
                values,fg=logits[...,:18].max(-1);margin=(values-logits[...,18]).cpu().numpy().ravel()
                fg=fg.cpu().numpy().ravel().astype(np.uint8);native=logits.argmax(-1).cpu().numpy().ravel()
            if not np.isfinite(margin).all() or not np.array_equal(predict(margin,fg,0),native):raise ValueError('Nonfinite margins or baseline argmax disagreement.')
            margins.append(margin);foreground.append(fg);groundtruth.append(gt);offsets.append(offsets[-1]+len(gt))
            negatives.append([is_negative(presence,conflicts,sid,ci) for ci in range(18)])
            if oi==1 or oi%25==0 or oi==len(ids):print(f'{a.split}: {oi}/{len(ids)} objects; {time.monotonic()-started:.1f}s',flush=True)
        cache={'margin':np.concatenate(margins),'foreground':np.concatenate(foreground),'gt':np.concatenate(groundtruth),'offsets':np.asarray(offsets),'negative':np.asarray(negatives),'shape_ids':np.asarray(ids)}
        np.savez_compressed(a.output/'cached_margins.npz',**cache)
        ct0,baseline,alarm0,fp0=evaluate(cache,0);ct1,adjusted,alarm1,fp1=evaluate(cache,b)
        if np.any(alarm1>alarm0) or np.any(fp1>fp0+1e-15):raise ValueError('Adjustment added an action alarm.')
        if not np.array_equal(ct0[...,0]+ct0[...,2],ct1[...,0]+ct1[...,2]):raise ValueError('Unpaired ground truth.')
        np.savez_compressed(a.output/'paired_counts.npz',baseline=ct0,adjusted=ct1,shape_ids=np.asarray(ids))
        per_action=[]
        for ci,label in enumerate(LABELS):
            for name,ct,summary in [('baseline',ct0,baseline),('adjusted',ct1,adjusted)]:
                total=ct.sum(0)[ci];den=total.sum()
                row={'condition':name,'action':label,'global_iou':float(total[0]/den) if den else None}
                row.update(summary['per_action_negative'][ci]);per_action.append(row)
        write_csv(a.output/'per_action_summary.csv',per_action)
        # New margins use the same baseline features and point seed; compare the old
        # E19 baseline fingerprint as provenance, without replacing the paired run.
        reference=json.loads((helper/'e19_baseline_reference.json').read_text())
        fingerprint=hashlib.sha256(np.ascontiguousarray(ct0).tobytes()).hexdigest()
        reference_match=None if a.max_shapes else fingerprint==reference[a.split]['baseline_counts_sha256']
        ci=intervals(ct0,ct1)
        meta.update(status='complete',baseline=baseline,adjusted=adjusted,paired_95_intervals=ci,
                    joint_point_estimate_gain=bool(adjusted['miou_18']>baseline['miou_18'] and adjusted['background_point_fpr']<baseline['background_point_fpr']),
                    joint_interval_criterion_met=bool(ci['miou_18_difference'][0]>0 and ci['background_point_fpr_difference'][1]<0),
                    baseline_counts_sha256=fingerprint,baseline_matches_E19_reference=reference_match,
                    evaluation_seconds=time.monotonic()-started,alarm_monotonicity_verified=True)
        save()
        displayed={k:meta[k] for k in ['status','selected_b','paired_95_intervals','joint_interval_criterion_met','baseline_matches_E19_reference']}
        for name in ['baseline','adjusted']:displayed[name]={k:v for k,v in meta[name].items() if k!='per_action_negative'}
        print(json.dumps(displayed,indent=2),flush=True)
    except Exception:
        meta.update(status='failed',error=traceback.format_exc());save();raise
if __name__=='__main__':main()
