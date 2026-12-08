"""Read-only audit/recomputation of supplied T4 benchmark evidence.

Never executes archived code. Local trusted source and cached official labels/
predictions establish expected identities. Archive copied for provenance.
"""
from pathlib import Path
import csv,hashlib,io,json,shutil,zipfile
import numpy as np
ROOT=Path(__file__).resolve().parents[3]
OUT=Path(__file__).resolve().parent
SOURCE=Path('/Users/yaminmyataung/Downloads/T14-E24-cost-20261203-045644-evidence-051004-558659.zip')
ARCH=ROOT/'research_archive/2026-12-03/E24_cost_T4'
CODE=ROOT/'colab/e24/benchmark'
OFFICIAL=ROOT/'research_archive/2026-11-21/E24_official_T4/evidence'
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def read(p):return json.loads(p.read_text())
def dump(p,r):p.write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
def close(a,b):
 assert np.isclose(a,b,rtol=1e-11,atol=1e-9),(a,b)
def digest(a):return hashlib.sha256(np.ascontiguousarray(a,dtype=np.uint8).tobytes()).hexdigest()
ARCH.mkdir(parents=True,exist_ok=True);(ARCH/'source_zips').mkdir(exist_ok=True)
copy=ARCH/'source_zips'/SOURCE.name
if not copy.exists():shutil.copy2(SOURCE,copy)
assert sha(SOURCE)==sha(copy)
ev=ARCH/'evidence';ev.mkdir(exist_ok=True)
with zipfile.ZipFile(copy) as z:
 assert z.testzip() is None
 names=z.namelist();assert len(names)==len(set(names))
 for name in names:
  rel=Path(name);assert not rel.is_absolute() and '..' not in rel.parts
  assert not name.endswith('/')
  target=ev/rel
  if target.exists():assert target.read_bytes()==z.read(name)
  else:
   target.parent.mkdir(parents=True,exist_ok=True);target.write_bytes(z.read(name))
expected_sources={}
for file in (ev/'code').iterdir():
 candidates=[CODE/file.name,ROOT/'colab/e24/recall/official_validation'/file.name,
             ROOT/'colab/e24/recall'/file.name,ROOT/'colab/e22'/file.name]
 local=next(p for p in candidates if p.is_file())
 assert sha(file)==sha(local),file.name
 expected_sources[file.name]=sha(file)
reference=read(ev/'code/benchmark_reference.json')
with np.load(OFFICIAL/'partial/predictions.npz',allow_pickle=False) as cache:
 assert sha(OFFICIAL/'partial/predictions.npz')==reference['source_archive_predictions_sha256']
 assert cache['shape_ids'][:100].tolist()==reference['shape_ids']
 for n in (2,100):
  for key in ('gt','baseline','e24_epoch10_offset0.5'):
   assert digest(cache[key][:n])==reference['prefixes'][str(n)][key+'_sha256']
official=read(OFFICIAL/'partial/run.json')
expected_assets=read(ev/'code/official_assets.json')
assets=read(ev/'asset_verification.json');assert assets.keys()==expected_assets.keys()
for rel,spec in expected_assets.items():
 assert all(assets[rel][k]==v for k,v in spec.items())
 assert official['lock']['assets'][rel]==spec
stage=read(ev/'staging_manifest.json')
assert stage['project_commit']=='1a34447e9f20ade796f180f24b0559ffcd76b2fe'
archive=ROOT/'research_archive/2026-10-05/code/openad'
for name,h in stage['helper_files'].items():assert h==expected_sources[name]
for rel,h in official['lock']['model_python_files'].items():
 raw=(archive/rel).read_bytes();assert hashlib.sha256(raw).hexdigest()==stage['archived_files'][rel]
 if rel in ('models/openad_pn2.py','models/openad_dgcnn.py'):
  marker=b'self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
  assert raw.count(marker)==1
  raw=raw.replace(marker,marker+b'\n        self.clip_model.float()  # Explicit float32 policy for E22 CUDA')
 assert hashlib.sha256(raw).hexdigest()==stage['staged_files'][rel]==h
new_pins=(ev/'pip-freeze.txt').read_text().splitlines()
old_pins=(OFFICIAL/'pip-freeze.txt').read_text().splitlines()
core=[line for line in old_pins if line.startswith(('torch==','torchvision==','numpy==','clip @','nvidia-'))]
assert len(core)>=4 and set(core)<=set(new_pins)
inventory_diff={'old_only':sorted(set(old_pins)-set(new_pins)),'new_only':sorted(set(new_pins)-set(old_pins))}
assert 'Real T4 CUDA and imports OK' in (ev/'logs/validate_real_t4.log').read_text()
manifest=read(ev/'matched/benchmark_manifest.json')
assert manifest['status']=='complete' and not manifest['smoke_only'] and not manifest['engineering_only']
expected_schedule=[(method,rep) for rep in range(3) for method in (('canonical','e24') if rep%2==0 else ('e24','canonical'))]
assert [(r['method'],r['repetition']) for r in manifest['schedule']]==expected_schedule
all_records={};per_run=[]
for phase,n in [('smoke',2),('matched',100)]:
 m=read(ev/phase/'benchmark_manifest.json')
 assert m['status']=='complete' and not m['engineering_only'] and m['smoke_only']==(phase=='smoke')
 for item in m['schedule']:
  name=item['folder'];rec=read(ev/phase/name/'run.json');method=item['method']
  assert rec['status']=='complete' and not rec['engineering_only']
  assert rec['method']==method and rec['repetition']==item['repetition']
  assert rec['objects']==n and rec['views']==4*n and rec['points_per_view']==2048
  assert rec['warmup_objects']==(2 if phase=='smoke' else 10)
  assert rec['device']=='cuda' and rec['gpu']=='Tesla T4'
  assert rec['torch']==official['torch'] and rec['numpy']==official['numpy'] and rec['cuda']=='12.1'
  assert rec['python'].startswith('3.10.')
  assert rec['runner_sha256']==expected_sources['run_benchmark.py']
  assert rec['protocol_sha256']==expected_sources['BENCHMARK_PROTOCOL.txt']
  assert rec['reference_sha256']==expected_sources['benchmark_reference.json']
  lock=rec['lock']
  for k in ('epoch','offset','weight_hashes','e24_development_record_sha256','e24_confirmation_record_sha256','model_python_files','assets'):
   assert lock[k]==official['lock'][k],k
  assert lock['actual_pip_freeze_sha256']==sha(ev/'pip-freeze.txt')
  assert lock['exact_e24_pip_inventory_match']==(not inventory_diff['old_only'] and not inventory_diff['new_only'])
  assert rec['shape_ids']==reference['shape_ids'][:n]
  key='baseline' if method=='canonical' else 'e24_epoch10_offset0.5'
  assert rec['exact_official_prediction_match'] is True
  assert rec['predictions_sha256']==reference['prefixes'][str(n)][key+'_sha256']
  assert rec['adapter_parameters']==(0 if method=='canonical' else 198336)
  with (ev/phase/name/'latencies.csv').open() as f:rows=list(csv.DictReader(f))
  assert [r['shape_id'] for r in rows]==reference['shape_ids'][:n]
  wall=np.array([float(r['wall_ms']) for r in rows]);gpu=np.array([float(r['cuda_event_ms']) for r in rows])
  assert np.isfinite(wall).all() and (wall>0).all() and np.isfinite(gpu).all() and (gpu>0).all()
  measures={'wall_mean_ms_per_object':float(wall.mean()),'wall_median_ms_per_object':float(np.median(wall)),
            'wall_p95_ms_per_object':float(np.quantile(wall,.95)),
            'cuda_event_mean_ms_per_object':float(gpu.mean()),'views_per_second':float(n*4/(wall.sum()/1000))}
  for key,value in measures.items():close(value,rec['timing'][key])
  assert 0<rec['resident_allocated_bytes']<=rec['peak_allocated_bytes']<=rec['peak_reserved_bytes']
  if phase=='matched':
   all_records[(method,item['repetition'])]=rec
   per_run.append({'method':method,'repetition':item['repetition'],**measures,
                   'peak_allocated_MiB':rec['peak_allocated_bytes']/2**20,'peak_reserved_MiB':rec['peak_reserved_bytes']/2**20})
summary=read(ev/'matched/benchmark_summary.json');assert summary['status']=='complete_real_T4_benchmark'
table=[]
for method in ('canonical','e24'):
 records=[all_records[(method,rep)] for rep in range(3)]
 lat=np.array([r['timing']['wall_mean_ms_per_object'] for r in records])
 row={'method':method,'objects_per_repetition':100,'repetitions':3,
      'wall_mean_ms_per_object':float(lat.mean()),'wall_run_mean_min_ms':float(lat.min()),'wall_run_mean_max_ms':float(lat.max()),
      'cuda_event_mean_ms_per_object':float(np.mean([r['timing']['cuda_event_mean_ms_per_object'] for r in records])),
      'views_per_second':float(4000/lat.mean()),'peak_allocated_MiB':max(r['peak_allocated_bytes'] for r in records)/2**20,
      'peak_reserved_MiB':max(r['peak_reserved_bytes'] for r in records)/2**20}
 exported=next(r for r in summary['table'] if r['method']==method)
 for k,v in row.items():
  if k=='method':assert v==exported[k]
  else:close(v,exported[k])
 table.append(row)
with (ev/'matched/benchmark_table.csv').open() as f:csvtable=list(csv.DictReader(f))
for row,exported in zip(table,csvtable):
 for k,v in row.items():
  if k=='method':assert v==exported[k]
  else:close(v,float(exported[k]))
base,ours=table
ratio=ours['wall_mean_ms_per_object']/base['wall_mean_ms_per_object'];close(ratio,summary['latency_ratio_e24_over_canonical'])
delta={'latency_ms_per_object':ours['wall_mean_ms_per_object']-base['wall_mean_ms_per_object'],
       'latency_overhead_percent':100*(ratio-1),'peak_allocated_MiB':ours['peak_allocated_MiB']-base['peak_allocated_MiB'],
       'peak_allocated_overhead_percent':100*(ours['peak_allocated_MiB']/base['peak_allocated_MiB']-1)}
for filename,rows in [('E24_T4_Cost_Verified_Table.csv',table),('E24_T4_Cost_Per_Run.csv',per_run)]:
 with (OUT/filename).open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
verification={'status':'verified_saved_real_T4_benchmark','archive':SOURCE.name,'archive_sha256':sha(SOURCE),'archive_files':len(names),
              'all_embedded_helpers_match_trusted_local_source':True,'source_patch_and_asset_identities_match_official_run':True,
              'complete_real_T4_smokes':2,'complete_real_T4_workers':6,'all_per_object_CSVs_and_aggregates_recomputed':True,
              'recorded_prediction_fingerprints_match_trusted_official_cache':True,
              'unique_objects':100,'views_per_object':4,'timing_repetitions_per_method':3,
              'environment_core_pins_match':True,'full_inventory_match':not inventory_diff['old_only'] and not inventory_diff['new_only'],
              'inventory_difference':inventory_diff,'table':table,'delta':delta,
              'scope':'reduced synchronized GPU inference benchmark; reused 100 official objects; no new accuracy estimate',
              'limitations':['timing repeats are not independent training seeds','latency ranges are descriptive, not confidence intervals',
                             'loading/preprocessing/transfers/text encoding excluded','memory is PyTorch process allocated/reserved, not total GPU memory'],
              'analysis_executed_archived_code_or_new_inference':False}
dump(OUT/'E24_T4_Cost_Verification.json',verification)
report=f'''E24 T4 inference-cost benchmark — verified results

Both real-T4 smokes and all six timed workers completed. Their source/weight
identities match the locked E24 method. Recorded prediction fingerprints match
the trusted official cache for every corresponding object. Independently
recomputed every timing mean, median, p95, throughput and exported table from
the per-object CSVs. No archived code was executed and no inference was rerun.

                              Canonical OpenAD          Locked E24
Mean latency, ms/object       {base['wall_mean_ms_per_object']:.2f}                      {ours['wall_mean_ms_per_object']:.2f}
Three run mean range, ms      {base['wall_run_mean_min_ms']:.2f}–{base['wall_run_mean_max_ms']:.2f}                {ours['wall_run_mean_min_ms']:.2f}–{ours['wall_run_mean_max_ms']:.2f}
CUDA event mean, ms/object    {base['cuda_event_mean_ms_per_object']:.2f}                      {ours['cuda_event_mean_ms_per_object']:.2f}
Views per second             {base['views_per_second']:.2f}                       {ours['views_per_second']:.2f}
Peak allocated, MiB           {base['peak_allocated_MiB']:.2f}                     {ours['peak_allocated_MiB']:.2f}
Peak reserved, MiB            {base['peak_reserved_MiB']:.0f}                        {ours['peak_reserved_MiB']:.0f}

E24 measured latency overhead: +{delta['latency_ms_per_object']:.2f} ms/object (+{delta['latency_overhead_percent']:.2f}%).
Peak allocated difference: +{delta['peak_allocated_MiB']:.3f} MiB (+{delta['peak_allocated_overhead_percent']:.3f}%).
All three E24 run means were higher than their corresponding baseline run
means. Run ranges overlap; do not claim a universal or statistically proven
2% penalty. This is the observed overhead in this controlled reduced test.

Protocol and scope
Tesla T4; driver 580.82.07; Python 3.10; PyTorch 2.5.1+cu121; NumPy 1.26.4.
First 100 fixed sorted official partial-view objects, four views/object,
2048 points/view; ten warm-up objects; three timed repetitions/method.
Fresh process per method/repetition; reversed order in the middle repetition.
Synchronized wall time includes backbone point features and prediction. E24
runs the backbone once and adds three adapter heads, not three backbones.
Disk reads, CPU preprocessing, transfers, model loading, text encoding and
metric computation are excluded. Memory is PyTorch process peak allocated/
reserved memory, including resident model/text, active inputs and temporaries,
not total GPU memory. Neither timing repeats nor their ranges are accuracy
confidence intervals. Unique cost-test objects = 100, not 600.

Reproducibility note
Core torch/torchvision/NumPy/CLIP/NVIDIA pins match the official E24 environment.
The complete inventory is not byte-identical: packaging's recorded build URI
and wcwidth (0.9.4 -> 0.9.5) differ. Both methods share the same benchmark
environment and all saved prediction fingerprints match the official cache.

Research interpretation
This closes the final guideline's matched runtime/peak-memory evidence gap
with a documented reduced experiment. It does not create new accuracy or
unseen-generalization evidence. The existing official partial-view results
remain mIoU 40.2893 -> 40.7528%, background FPR 28.6069 -> 27.4380%, and
foreground recall 86.7200 -> 85.9947%. Full-shape mIoU improvement remains
unestablished. Report both the modest gains and their scope.

Suggested report wording
On a Tesla T4, using 100 fixed partial-view objects with four 2048-point views
per object and three timing repetitions, E24 took 225.91 ms/object versus
221.53 ms/object for canonical OpenAD, a measured increase of 1.98%. Peak
allocated PyTorch GPU memory was 1571.46 versus 1570.70 MiB; peak reserved
memory was 2046 MiB for both. Timings include point-feature extraction and
prediction but exclude loading, preprocessing and host/device transfers.
The shared backbone is evaluated once for the three-head E24 ensemble.

Next work
Keep the method locked. Use the verified accuracy and cost tables, explanatory
ablation and success/failure figures in the final report/slides. Prioritize a
clean source-only submission ZIP and a fresh reproducibility check. No new
threshold search or training is needed to finish these requirements.
'''
(OUT/'E24_T4_Cost_Results.txt').write_text(report)
print(json.dumps({'status':verification['status'],'table':table,'delta':delta,'inventory_difference':inventory_diff},indent=2))
