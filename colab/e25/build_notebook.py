"""Generate readable standalone E25 Colab notebook; no hidden code payloads."""
import ast,json,textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e25'
base=json.loads((ROOT/'output/e24/T14_E24_Locked_Validation_T4.ipynb').read_text());cells=[]
def add(kind,s):
 s=s if s.startswith('%%writefile ') else textwrap.dedent(s).strip()+'\n'
 c={'cell_type':kind,'id':f'e25-{len(cells):03}','metadata':{},'source':s.splitlines(keepends=True)}
 if kind=='code':
  if s.startswith('%%writefile '):
   if s.split('\n',1)[0].endswith('.py'):ast.parse(s.split('\n',1)[1])
  else:ast.parse(s)
  c.update(outputs=[],execution_count=None)
 cells.append(c)
def md(s):add('markdown',s)
def code(s):add('code',s)
md('''
# T14 · E25 learned text–point query head

**This experiment DOES train small heads. OpenAD and CLIP stay frozen.**
Two methods × three seeds × ten epochs = **six fits**, 60 aggregate head
epochs, 72,000 object updates. There are 18 saved checkpoints at epochs 2/5/10.

The query head learns text–point interaction. Its residual-head control has
exactly the same 66,112 trainable parameters, initialization, loss and training
budget. This is **LM-AD-inspired**, not a reproduction of its BERT/AQM model.
The original E24 three-head ensemble/offset remains unchanged as a reference.
No E25 research run or improvement is claimed before you execute the notebook.

Select **T4 GPU**. Use this notebook in Colab from Mac or Windows. Upload
**T14-E25-query-assets.zip** (about 214 MB) to `/content` using the Files panel.
No Drive connection or old 1.64 GB backup is needed. The frozen-feature cache
needs **about 23 GB free disk** including headroom. Keep the runtime connected
while training; `/content` disappears when the runtime is deleted.

Data: 1,200 matched training objects; 400 development and 800 confirmation
objects excluded from earlier adapter-study subsets. They are from official
training, so the pretrained backbone may have seen them. Do not call them an
independent unseen-data test. Canonical action names remain fixed.
''')
for cell in base['cells'][1:22]:
 s=''.join(cell['source']).replace('T14-e24-official-tools','T14-e25-tools').replace('T14-E24-official-validation-assets','T14-E25-query-assets').replace("('T14-E24-official-'","('T14-E25-query-'")
 if cell['cell_type']=='code' and s.startswith("run_logged(['nvidia-smi'"):
  s="""import shutil
gpu_command = shutil.which('nvidia-smi')
if gpu_command is None:
    raise RuntimeError(
        'No NVIDIA GPU command is available in this runtime. '
        'Open this notebook in Google Colab, select Runtime > Change runtime type > T4 GPU, '
        'save, connect, and rerun from section 1. If Colab cannot allocate a GPU, '
        'stop here; do not install NVIDIA drivers or run E25 training on CPU.'
    )
"""+s.replace("['nvidia-smi'", "[gpu_command")
 if cell['cell_type']=='markdown' and '## 2.' in s:s='## 2. Write the unchanged backbone and lock helpers\n\nThese legacy helpers supply validated data, geometry, metrics and E24 lock checks. The new entry point will be run_e25.py. Run every writefile cell.\n'
 s=s.replace("'claim_scope': 'E24 exploratory reused official validation'","'claim_scope': 'E25 official-training-subset adapter study; no independent generalization claim'")
 add(cell['cell_type'],s)
md('## 4. Write E25 architecture, protocol and runner\n\nAll source is visible. Read the protocol before running any training or evaluation. The same offset candidates are available to both methods only on development.')
for name in ('query_head.py','run_e25.py','E25_PROTOCOL.txt','e25_assets.json'):
 code(f'%%writefile /content/T14-e25-tools/{name}\n'+(HERE/name).read_text())
md('''
## 5. Upload, wait for completion and verify the E25 asset ZIP

Start the upload through the Files panel first. This cell watches progress;
if it stops after five minutes without an increase, finish the upload and
rerun this cell. It never attempts to extract an incomplete upload.
''')
identity=json.loads((HERE/'e25_zip.json').read_text())
old=json.loads((ROOT/'colab/e24/recall/official_validation/official_zip.json').read_text())
upload=''.join(base['cells'][23]['source']).replace("TOOLS/'official_assets.json'","TOOLS/'e25_assets.json'").replace('T14-E24-official-validation-assets','T14-E25-query-assets').replace(str(old['bytes']),str(identity['bytes'])).replace(old['sha256'],identity['sha256']).replace('Verified all E22 inputs. No evaluation predictions have been generated.','Verified E25 assets. No training or evaluation has started.')
code(upload)
md('## 6. Align packages, preserve source and define stage execution')
code('''
frozen=(ASSET_SOURCE/'e24_lock/pip-freeze.txt').read_text().splitlines()
pins=[line for line in frozen if line.startswith('nvidia-')]
if not pins or not all('==' in line for line in pins):raise ValueError('Missing original CUDA pins')
run_logged([ENV_PYTHON,'-m','pip','install',*pins],'align_e24_cuda_packages')
(RUN_ROOT/'pip-freeze.txt').write_text(subprocess.check_output([str(ENV_PYTHON),'-m','pip','freeze'],text=True))
(RUN_ROOT/'environment.yml').write_text(subprocess.check_output([str(CONDA),'env','export','-n','t14-openad','--no-builds'],text=True))
for name in ['query_head.py','run_e25.py','E25_PROTOCOL.txt','e25_assets.json']:
    shutil.copy2(TOOLS/name,RUN_ROOT/'code'/name)
shutil.copy2(ASSET_SOURCE/'split_manifest.json',RUN_ROOT/'split_manifest.json')
shutil.copytree(ASSET_SOURCE/'e24_lock',RUN_ROOT/'e24_lock')

def export_evidence(download=True):
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S-%f')
    target=Path('/content')/(RUN_ROOT.name+'-evidence-'+stamp+'.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as bundle:
        for path in sorted(RUN_ROOT.rglob('*')):
            rel=path.relative_to(RUN_ROOT)
            if path.is_file() and rel.parts[0]!='OpenAD' and '__pycache__' not in rel.parts and path.name!='train_features.npy':
                bundle.write(path,str(rel))
    print('Evidence saved:',target)
    if download:
        from google.colab import files
        files.download(str(target))
    return target

def run_stage(stage):
    command=[ENV_PYTHON,TOOLS/'run_e25.py','--stage',stage,'--assets',ASSET_SOURCE,
             '--repo',OPENAD,'--run',RUN_ROOT]
    try:
        run_logged(command,stage)
    finally:
        export_evidence(download=False)
    return json.loads((RUN_ROOT/stage/'run.json').read_text())
''')
md('''
## 7. Real-T4 two-object engineering smoke

Both heads must reproduce the baseline before training, change their own
weights after two updates, and send nonzero gradients into the learned
projection. The backbone and text encoder must remain unchanged. This uses
training objects and produces no research metrics. Stop on any failure.
''')
code("smoke=run_stage('smoke')\nprint(json.dumps(smoke['checks'],indent=2))")
md('''
## 8. Train both heads

This first extracts one shared frozen-feature cache and then fits both heads
for each of three seeds. Ten epochs per fit; checkpoints at epochs 2, 5 and 10.
The cache is removed after successful training. This may be a sustained GPU
job; duration depends on Colab performance. Download evidence after training.
A completed checkpoint export does not replace the full source/assets needed
to continue after a runtime reset. There is no automatic mid-training resume.
''')
code("training=run_stage('train')\nprint('Fits:',training['training_runs'],'Saved checkpoints:',len(training['checkpoints']))")
code('export_evidence()')
md('''
## 9. Development comparison and locked selections

Only this stage chooses epoch and background offset, with identical candidates
for both methods. Query-head selection requires higher mIoU, lower background
FPR, and recall loss no worse than two percentage points versus canonical.
If no query candidate qualifies, stop with a development negative result.
A residual fallback is allowed only to retain a matched comparator and is
labelled explicitly. Do not adjust the method after seeing development.
''')
code("development=run_stage('development')\nprint('Locked candidates:',development['selected_candidates'])\nprint('Qualified:',development['qualified'])\nprint('Residual fallback:',development['residual_fallback'])")
code('export_evidence()')
md('''
## 10. Confirmation of the fixed comparison

The runner refuses to read confirmation without a valid development lock.
Evaluate canonical, fixed E24, the selected query ensemble and the selected
residual ensemble on the same 800 objects. Per-seed results are descriptive;
do not pick the best seed. Intervals resample whole objects and condition on
the fitted heads. Higher recall alone does not imply correct action labels.
''')
code('''
locked=json.loads((RUN_ROOT/'development/run.json').read_text())
if locked['status']!='complete':raise RuntimeError('Development did not complete')
if locked['selected_candidates']['query'] is None:
    print('No query candidate qualified. Stop here and report the development result.')
else:
    result=run_stage('confirmation')
    print('All three targets vs canonical:',result['all_three_targets_vs_canonical'])
    print('Architectural evidence vs matched control:',result['architectural_evidence_vs_matched_control'])
    print('Improvement over fixed E24:',result['improvement_over_fixed_e24'])
''')
md('''
## 11. Download final evidence

Share the last ZIP for analysis, even if results are mixed or negative. It
contains stage records, training history, new head weights, locked E24 weights,
predictions, per-object counts, class tables, annotation audits and logs. Raw
datasets, the released backbone and the large feature cache are excluded.

The architecture and loss are now fixed. Do not retune on confirmation or the
previously reused official validation. If a stage fails, run this final export
cell before changing or resetting the runtime. Existing stage folders are
protected against overwriting.
''')
code('export_evidence()')
name='T14_E25_Query_Head_Comparison_T4.ipynb'
nb={'cells':cells,'metadata':{'colab':{'name':name},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
(OUT/name).write_text(json.dumps(nb,indent=1)+'\n');print(OUT/name,len(cells),'cells')
