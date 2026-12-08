"""Readable standalone E27 Colab notebook, based on pinned E24 setup."""
import ast,json,textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e27_noise'
base=json.loads((ROOT/'output/e25/T14_E25_Query_Head_Comparison_T4.ipynb').read_text());cells=[]
def add(kind,s):
 s=s if s.startswith('%%writefile ') else textwrap.dedent(s).strip()+'\n';c={'cell_type':kind,'id':f'e27-{len(cells):03}','metadata':{},'source':s.splitlines(keepends=True)}
 if kind=='code':
  if not s.startswith('%%writefile '):ast.parse(s)
  elif s.split('\n',1)[0].endswith('.py'):ast.parse(s.split('\n',1)[1])
  c.update(outputs=[],execution_count=None)
 cells.append(c)
def md(s):add('markdown',s)
def code(s):add('code',s)
md('''
# T14 · E27 noise-augmented adapter training

**Training is required. OpenAD and CLIP remain frozen.** We test whether
training on noisy inputs can address the coordinate-noise weakness found in
E26. This is a new method attempt, not a claim that E24 is already robust.

Both arms start from the original E24 adapter weights:
- **Clean continuation:** four clean training views per object.
- **Noise augmentation:** replace views 0/1 with fixed noise std .01; keep
  views 2/3 clean. Original point labels stay aligned.

Two arms x three seeds x ten ADDITIONAL epochs = **six fits**, 72,000 updates,
18 new checkpoints. Each initial head had already trained ten epochs for E24.
The same optimizer, data, initialization and selection budget apply to both.
Clean/noisy development is the only place that selects settings. If the noisy
arm does not qualify, stop before confirmation and report that outcome.

Use **T4 GPU** and **T14-E27-noise-assets.zip** (approximately 214 MB), uploaded
to `/content`. No Drive mount or earlier asset ZIP is needed. Allow **at least
34 GB free disk** for the ~30.2 GB feature cache plus headroom. Features are
extracted once, then reused across all six fits. This is a sustained job;
its T4 duration has not been measured. There is no automatic mid-training
resume, so keep the runtime connected and export completed stages.

The 400/800 evaluation groups exclude prior adapter-study objects. They are
still official-training objects and may have been seen by the backbone.
This experiment does not establish independent generalization or full-shape
gains. No E27 training results exist before you run the research stages.
''')
# The first 22 cells of E25 contain the pinned setup, unchanged legacy helpers,
# and the source staging step, without E25-specific training invocation.
for cell in base['cells'][1:22]:
 s=''.join(cell['source']).replace('T14-e25-tools','T14-e27-tools').replace('T14-E25-query-assets','T14-E27-noise-assets').replace("('T14-E25-query-'","('T14-E27-noise-'")
 s=s.replace('E25 training on CPU','E27 training on CPU').replace('E25 official-training-subset adapter study','E27 noise-augmented adapter study')
 add(cell['cell_type'],s)
md('''
## 4. Write E27 source and the fixed protocol

The E25 helper below is imported only for unchanged metric/decision functions;
E27 calls `run_e27.py`, never the E25 experiment entry point. All source is
visible. Read the training/selection/confirmation rules before running.
''')
for name in ['run_e25.py','query_head.py','noise.py','run_e27.py','E27_PROTOCOL.txt','e27_assets.json']:
 src=HERE/name if (HERE/name).is_file() else ROOT/'colab/e25'/name
 code(f'%%writefile /content/T14-e27-tools/{name}\n'+src.read_text())
md('''
## 5. Upload and verify E27 inputs

Upload the NEW `T14-E27-noise-assets.zip` through the Files panel. Wait for
completion; the cell verifies the archive and every extracted file. If upload
stalls, finish the upload and rerun this cell without deleting the runtime.
''')
old=json.loads((ROOT/'colab/e25/e25_zip.json').read_text());new=json.loads((HERE/'e27_zip.json').read_text())
upload=next(''.join(c['source']) for c in base['cells'] if c['cell_type']=='code' and ''.join(c['source']).startswith("expected = json.loads((TOOLS/'e25_assets.json')"))
upload=upload.replace("TOOLS/'e25_assets.json'","TOOLS/'e27_assets.json'").replace('T14-E25-query-assets','T14-E27-noise-assets').replace(str(old['bytes']),str(new['bytes'])).replace(old['sha256'],new['sha256']).replace('Verified E25 assets','Verified E27 assets')
code(upload)
md('## 6. Align the core environment, preserve source and define execution')
code('''
frozen=(ASSET_SOURCE/'e24_lock/pip-freeze.txt').read_text().splitlines()
pins=[line for line in frozen if line.startswith('nvidia-')]
if not pins or not all('==' in line for line in pins):raise ValueError('Missing original CUDA pins')
run_logged([ENV_PYTHON,'-m','pip','install',*pins],'align_e24_cuda_packages')
(RUN_ROOT/'pip-freeze.txt').write_text(subprocess.check_output([str(ENV_PYTHON),'-m','pip','freeze'],text=True))
(RUN_ROOT/'environment.yml').write_text(subprocess.check_output([str(CONDA),'env','export','-n','t14-openad','--no-builds'],text=True))
for name in ['run_e25.py','query_head.py','noise.py','run_e27.py','E27_PROTOCOL.txt','e27_assets.json']:
    shutil.copy2(TOOLS/name,RUN_ROOT/'code'/name)
shutil.copy2(ASSET_SOURCE/'split_manifest.json',RUN_ROOT/'split_manifest.json')
shutil.copy2(ASSET_SOURCE/'reservation.json',RUN_ROOT/'reservation.json')
shutil.copytree(ASSET_SOURCE/'e24_lock',RUN_ROOT/'e24_lock')

def export_evidence(download=True):
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S-%f')
    target=Path('/content')/(RUN_ROOT.name+'-evidence-'+stamp+'.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as bundle:
        for path in sorted(RUN_ROOT.rglob('*')):
            rel=path.relative_to(RUN_ROOT)
            if path.is_file() and rel.parts[0]!='OpenAD' and '__pycache__' not in rel.parts and path.name!='frozen_features.npy':
                bundle.write(path,str(rel))
    print('Evidence saved:',target)
    if download:
        from google.colab import files
        files.download(str(target))
    return target

def run_stage(stage):
    command=[ENV_PYTHON,TOOLS/'run_e27.py','--stage',stage,'--assets',ASSET_SOURCE,'--repo',OPENAD,'--run',RUN_ROOT]
    try:
        run_logged(command,stage)
    finally:
        export_evidence(download=False)
    return json.loads((RUN_ROOT/stage/'run.json').read_text())
print('Free disk (GB):',round(shutil.disk_usage(RUN_ROOT).free/1e9,1))
''')
md('''
## 7. Real-T4 two-object engineering smoke

Verifies all three inherited E24 initializations in both arms, input paths,
head updates and frozen encoders. This smoke exports no research scores.
Stop on any error. A CPU smoke cannot unlock training.
''')
code("smoke=run_stage('smoke')\nprint(json.dumps(smoke['checks'],indent=2))")
md('''
## 8. Continue training all six heads

Extract clean/noisy features once, then train six fits. Save additional epochs
2/5/10. Fixed-probe losses are diagnostic only, not a selection mechanism.
The cache is deleted after successful training. Export after completion;
if training is interrupted, export evidence before attempting a new run.
''')
code("training=run_stage('train')\nprint('Fits:',training['training_runs'],'Checkpoints:',len(training['checkpoints']))")
code('export_evidence()')
md('''
## 9. Development: select settings under clean and noisy constraints

Both methods have the same epochs and eight offsets. Clean performance must
not be worse than fixed E24 in the development point estimates; the noisy arm
must improve mean noisy mIoU/FPR while satisfying each condition's guards.
The clean control may use a labelled comparator-only fallback. The noisy arm
cannot. Do not relax the conditions or choose one favorable noise level.
''')
code("development=run_stage('development')\nprint('Selected:',development['selected_candidates'])\nprint('Qualified:',development['qualified'])\nprint('Control fallback:',development['control_fallback'])")
code('export_evidence()')
md('''
## 10. Guarded confirmation of the frozen selection

Only a qualifying noisy candidate unlocks the reserved 800 objects. Report
clean, std .01 and std .02, with canonical, fixed E24, the matched control and
the noisy arm, plus descriptive per-seed results. Strong positive evidence
requires directional noisy intervals at BOTH levels, the prespecified clean
allowances and recall guardrails. Mixed/negative outcomes remain informative.
''')
code('''
locked=json.loads((RUN_ROOT/'development/run.json').read_text())
if locked['status']!='complete':raise RuntimeError('Development is incomplete')
if locked['selected_candidates']['noise_aug'] is None:
    print('No noise-augmented candidate qualified. STOP before confirmation. Download the negative development result.')
else:
    confirmation=run_stage('confirmation')
    for field in ['recall_intervals_vs_canonical_within_2pp','clean_intervals_within_0p2pp_allowances','joint_noise_improvement_vs_E24','augmentation_attribution_vs_clean_control']:
        print(field,confirmation[field])
''')
md('''
## 11. Download final evidence

Share the LAST evidence ZIP, including negative results or error records.
It contains new head weights, E24 lock/weights, progress/probe losses,
per-condition predictions/counts/class tables, annotation audits and logs.
It excludes raw data, the released backbone, and the large feature cache.
Existing stage folders cannot be overwritten. Do not retune on confirmation.
This is an adapter-study holdout, not independent unseen-data evaluation.
''')
code('export_evidence()')
name='T14_E27_Noise_Adapter_Training_T4.ipynb'
nb={'cells':cells,'metadata':{'colab':{'name':name},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
(OUT/name).write_text(json.dumps(nb,indent=1)+'\n');print(OUT/name,len(cells),'cells')
