"""Matched T4 cost measurement for frozen canonical OpenAD and locked E24.

Each condition/repetition runs in a fresh process. No fitting or selection.
CPU engineering checks cannot produce research benchmark results.
"""
import argparse
import csv
import hashlib
import json
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = next((p for p in HERE.parents if (p/'colab/e22/run_e22.py').is_file()), None)
if ROOT:
    sys.path[:0] = [str(ROOT/'colab/e24/recall/official_validation'),
                   str(ROOT/'colab/e24/recall'), str(ROOT/'colab/e22')]
import numpy as np
import torch
import run_official as official
from adapter import ResidualAdapter, logits
from e19_geometry import point_features
from run_recall import decision

METHODS = ('canonical', 'e24')


def read(path):
    return json.loads(path.read_text())


def write(path, value):
    official.ref.save_json(path, value)


def fingerprint(x):
    return hashlib.sha256(np.ascontiguousarray(x, dtype=np.uint8).tobytes()).hexdigest()


def seed_for(sid):
    return (1 + int(hashlib.sha256(sid.encode()).hexdigest()[:8], 16)) % (2**31)


def infer(model, text, members, xyz, method):
    features = point_features(model, xyz)
    if method == 'canonical':
        return logits(features, text, model.logit_scale).argmax(-1)
    # Identical stack/mean/decision operations to the locked official runner.
    ensemble = torch.stack([logits(m(features), text, model.logit_scale)
                            for m in members]).mean(0)
    return decision(ensemble, official.OFFSET)


def worker(a):
    a.output.mkdir(parents=True, exist_ok=False)
    record = {'status':'started', 'method':a.method, 'repetition':a.repetition,
              'engineering_only':a.cpu_engineering, 'runner_sha256':official.sha(Path(__file__)),
              'protocol_sha256':official.sha(HERE/'BENCHMARK_PROTOCOL.txt'),
              'reference_sha256':official.sha(HERE/'benchmark_reference.json')}
    target = a.output/'run.json'
    write(target, record)
    try:
        a.device = 'cpu' if a.cpu_engineering else 'cuda'
        lock, provenance = official.verify(a)
        torch.set_num_threads(4)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        torch.backends.cudnn.benchmark = False
        device = torch.device(a.device)
        model, text, _, _ = official.ref.setup_model(
            a.repo, a.assets/'checkpoints/best_model_openad_pn2_partial.t7', device)
        members = []
        if a.method == 'e24':
            for seed in official.SEEDS:
                adapter = ResidualAdapter().to(device).eval().requires_grad_(False)
                adapter.load_state_dict(torch.load(lock/'lock/train'/f'e22_style_{seed}_10.pt',
                                                  map_location=device, weights_only=True), strict=True)
                members.append(adapter)
        from dataset import AffordNetDataset
        ds = AffordNetDataset(str(a.assets/'data'), 'val', partial=True)
        groups = {}
        for i, row in enumerate(ds.all_data):
            groups.setdefault(str(row['shape_id']), []).append(i)
        ref = read(HERE/'benchmark_reference.json')
        n = 2 if a.smoke or a.cpu_engineering else 100
        ids = sorted(groups)[:n]
        if ids != ref['shape_ids'][:n] or any(len(groups[sid]) != 4 for sid in ids):
            raise ValueError('Benchmark object/view identities differ.')
        # CPU data loading, normalization and host-to-device transfer are outside timing.
        samples, labels = [], []
        for sid in ids:
            rows = [ds[i] for i in groups[sid]]
            xyz = np.stack([r[0] for r in rows]).astype(np.float32)
            gt = np.stack([r[2].reshape(-1) for r in rows]).astype(np.uint8)
            if xyz.shape != (4,2048,3) or gt.shape != (4,2048):
                raise ValueError('Unexpected object batch shape.')
            samples.append(torch.from_numpy(xyz).permute(0,2,1).contiguous())
            labels.append(gt.ravel())
        if fingerprint(np.stack(labels)) != ref['prefixes'][str(n)]['gt_sha256']:
            raise ValueError('Labels do not match the official prediction evidence.')
        del ds, groups
        warmups = 2 if a.smoke or a.cpu_engineering else 10
        latencies, predictions = [], []
        if not a.cpu_engineering:
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        with torch.inference_mode():
            for i in range(warmups):
                sid = ids[i % n]
                torch.manual_seed(seed_for(sid))
                if not a.cpu_engineering:
                    torch.cuda.manual_seed_all(seed_for(sid))
                xyz = samples[i % n].to(device)
                if not a.cpu_engineering:
                    start.record()
                pred = infer(model, text, members, xyz, a.method)
                if not a.cpu_engineering:
                    end.record()
                    torch.cuda.synchronize()
                del pred, xyz
            if not a.cpu_engineering:
                torch.cuda.empty_cache()
                torch.cuda.synchronize()
                resident = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
            else:
                resident = None
            for i, (sid, host_xyz) in enumerate(zip(ids, samples), 1):
                torch.manual_seed(seed_for(sid))
                if not a.cpu_engineering:
                    torch.cuda.manual_seed_all(seed_for(sid))
                xyz = host_xyz.to(device)
                if not a.cpu_engineering:
                    torch.cuda.synchronize()
                wall_start = time.perf_counter()
                if not a.cpu_engineering:
                    start.record()
                pred = infer(model, text, members, xyz, a.method)
                if not a.cpu_engineering:
                    end.record()
                    torch.cuda.synchronize()
                wall_ms = (time.perf_counter()-wall_start)*1000
                cuda_ms = None if a.cpu_engineering else start.elapsed_time(end)
                # Device-to-host prediction export is outside the timed region.
                predictions.append(pred.cpu().numpy().astype(np.uint8).ravel())
                latencies.append({'shape_id':sid,'wall_ms':wall_ms,'cuda_event_ms':cuda_ms})
                del pred, xyz
                if i == 1 or i % 25 == 0 or i == n:
                    print(f'{a.method} repetition {a.repetition}: {i}/{n} objects', flush=True)
        pred_sha = fingerprint(np.stack(predictions))
        reference_key = 'baseline' if a.method == 'canonical' else 'e24_epoch10_offset0.5'
        reference_match = pred_sha == ref['prefixes'][str(n)][reference_key+'_sha256']
        record.update(status='complete', objects=n, views=4*n, points_per_view=2048,
                      warmup_objects=warmups, device=a.device,
                      gpu=None if a.cpu_engineering else torch.cuda.get_device_name(0),
                      python=sys.version, torch=str(torch.__version__), numpy=np.__version__,
                      cuda=torch.version.cuda, lock=provenance, shape_ids=ids,
                      predictions_sha256=pred_sha, exact_official_prediction_match=reference_match,
                      resident_allocated_bytes=resident,
                      peak_allocated_bytes=None if a.cpu_engineering else torch.cuda.max_memory_allocated(),
                      peak_reserved_bytes=None if a.cpu_engineering else torch.cuda.max_memory_reserved(),
                      adapter_parameters=sum(p.numel() for m in members for p in m.parameters()))
        if a.cpu_engineering:
            # Never expose CPU diagnostic timings as benchmark evidence.
            record['timing'] = None
        else:
            record['timing'] = summarize_latencies(latencies)
        with (a.output/'latencies.csv').open('w', newline='') as f:
            fields = ['shape_id'] if a.cpu_engineering else list(latencies[0])
            writer = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
            writer.writeheader(); writer.writerows(latencies)
        if not a.cpu_engineering and not reference_match:
            raise ValueError('Prediction parity failed. Do not report the timing as the exact locked method; preserve evidence for diagnosis.')
        write(target, record)
    except Exception as exc:
        record.update(status='failed', error=str(exc), traceback=traceback.format_exc())
        write(target, record)
        raise


def summarize_latencies(rows):
    wall = np.array([r['wall_ms'] for r in rows])
    gpu = np.array([r['cuda_event_ms'] for r in rows])
    return {'wall_mean_ms_per_object':float(wall.mean()),
            'wall_median_ms_per_object':float(np.median(wall)),
            'wall_p95_ms_per_object':float(np.quantile(wall,.95)),
            'cuda_event_mean_ms_per_object':float(gpu.mean()),
            'views_per_second':float(len(rows)*4/(wall.sum()/1000))}


def summarize(folder):
    manifest = read(folder/'benchmark_manifest.json')
    if manifest['status'] != 'complete':
        raise ValueError('Benchmark is incomplete.')
    records = [read(folder/r['folder']/'run.json') for r in manifest['schedule']]
    if len(records) != 6:
        raise ValueError('All three repetitions of both methods are required.')
    anchor = records[0]
    for rec in records:
        if (rec['status'] != 'complete' or rec['engineering_only'] or rec['objects'] != 100
                or rec['gpu'] != 'Tesla T4' or not rec['exact_official_prediction_match']):
            raise ValueError('A benchmark record is incomplete, engineering-only or failed prediction parity.')
        for key in ('shape_ids','lock','runner_sha256','protocol_sha256','reference_sha256','python','torch','numpy','cuda','gpu'):
            if rec[key] != anchor[key]:
                raise ValueError('Unmatched benchmark identity: '+key)
    rows = []
    for method in METHODS:
        group = [r for r in records if r['method'] == method]
        if sorted(r['repetition'] for r in group) != [0,1,2]:
            raise ValueError('Repetition identity differs.')
        values = np.array([r['timing']['wall_mean_ms_per_object'] for r in group])
        rows.append({'method':method,'objects_per_repetition':100,'repetitions':3,
                     'wall_mean_ms_per_object':float(values.mean()),
                     'wall_run_mean_min_ms':float(values.min()),'wall_run_mean_max_ms':float(values.max()),
                     'cuda_event_mean_ms_per_object':float(np.mean([r['timing']['cuda_event_mean_ms_per_object'] for r in group])),
                     'views_per_second':float(4000/values.mean()),
                     'peak_allocated_MiB':max(r['peak_allocated_bytes'] for r in group)/2**20,
                     'peak_reserved_MiB':max(r['peak_reserved_bytes'] for r in group)/2**20})
    with (folder/'benchmark_table.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    report = {'status':'complete_real_T4_benchmark','table':rows,
              'latency_ratio_e24_over_canonical':rows[1]['wall_mean_ms_per_object']/rows[0]['wall_mean_ms_per_object'],
              'scope':'GPU inference cost only, four partial views/object, 100 fixed official objects, three timed repetitions; no new accuracy estimate',
              'exclusions':['disk I/O','CPU normalization','host/device transfers','model loading','text encoding','evaluation metrics'],
              'memory_scope':'PyTorch process allocated/reserved GPU memory; includes resident model/text and active input, not total device-wide memory',
              'accuracy_parity':'All six workers exactly match saved official predictions for their 100 objects.'}
    write(folder/'benchmark_summary.json',report)
    print(json.dumps(report,indent=2))
    return report


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path);p.add_argument('--repo',type=Path)
    p.add_argument('--output',required=True,type=Path)
    p.add_argument('--worker',action='store_true');p.add_argument('--method',choices=METHODS)
    p.add_argument('--repetition',type=int,default=0)
    p.add_argument('--smoke',action='store_true');p.add_argument('--cpu-engineering',action='store_true')
    p.add_argument('--summarize',action='store_true')
    a=p.parse_args()
    if a.summarize:
        summarize(a.output);return
    if not a.assets or not a.repo:
        p.error('--assets and --repo are required')
    if a.worker:
        if not a.method:p.error('--method is required with --worker')
        worker(a);return
    if a.cpu_engineering and not a.smoke:
        p.error('CPU engineering requires --smoke; CPU cannot produce a research benchmark')
    a.output.mkdir(parents=True,exist_ok=False)
    schedule=[]
    for repetition in range(1 if a.smoke else 3):
        order=METHODS if repetition%2==0 else METHODS[::-1]
        for method in order:
            schedule.append({'method':method,'repetition':repetition,'folder':f'{method}_repeat{repetition}'})
    manifest={'status':'started','smoke_only':a.smoke,'engineering_only':a.cpu_engineering,'schedule':schedule}
    write(a.output/'benchmark_manifest.json',manifest)
    try:
        for item in schedule:
            command=[sys.executable,str(Path(__file__).resolve()),'--worker','--assets',str(a.assets),
                     '--repo',str(a.repo),'--output',str(a.output/item['folder']),
                     '--method',item['method'],'--repetition',str(item['repetition'])]
            if a.smoke:command.append('--smoke')
            if a.cpu_engineering:command.append('--cpu-engineering')
            subprocess.run(command,check=True)
        manifest['status']='complete';write(a.output/'benchmark_manifest.json',manifest)
        if not a.smoke:summarize(a.output)
    except Exception as exc:
        manifest.update(status='failed',error=str(exc));write(a.output/'benchmark_manifest.json',manifest)
        raise


if __name__=='__main__':
    main()
