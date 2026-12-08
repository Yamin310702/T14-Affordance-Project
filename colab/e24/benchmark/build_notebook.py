"""Build standalone, readable Colab cost-benchmark notebook from tested E24 setup."""
import ast, copy, hashlib, json, textwrap, uuid
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3]
HERE=Path(__file__).resolve().parent
OUT=ROOT/'output/e24/benchmark';OUT.mkdir(parents=True,exist_ok=True)
BASE=ROOT/'output/e24/T14_E24_Locked_Validation_T4.ipynb'
source=json.loads(BASE.read_text());cells=[]
def add(kind,s):
 s=textwrap.dedent(s).strip()+'\n' if not s.startswith('%%writefile ') else s
 c={'cell_type':kind,'id':uuid.uuid4().hex[:8],'metadata':{},'source':s.splitlines(keepends=True)}
 if kind=='code':
  if s.startswith('%%writefile '):
   if s.split('\n',1)[0].endswith('.py'):ast.parse(s.split('\n',1)[1])
  else:ast.parse(s)
  c.update(execution_count=None,outputs=[])
 cells.append(c)
def md(s):add('markdown',s)
def code(s):add('code',s)
md('''
# T14 · E24 matched T4 time and memory benchmark

**No training and no parameter search.** Measure canonical OpenAD versus the
locked E24 three-adapter ensemble, epoch 10, background offset 0.5.
Use a **T4 GPU runtime**, on either Mac or Windows through Colab.

This notebook is ready to run; **no new T4 benchmark results are claimed yet**.
It measures full point-feature and prediction computation, excluding loading,
CPU preprocessing and transfers. It does not change E24's accuracy results.

**Input:** upload `T14-E24-official-validation-assets.zip` (about 254 MB) to
`/content`. This is the smaller official E24 asset package, **not** the old
1.64 GB backup. If already extracted in this runtime, no upload is needed.
No Google Drive mount is required. Files under `/content` are temporary;
download the evidence ZIP before disconnecting.

Run the cells in order. All helper source is visible in ordinary writefile
cells; there are no encoded scripts. Setup and upload may take longer than
the six measured blocks. GPU availability depends on your Colab allocation.
''')
for c in source['cells'][1:26]:
 s=''.join(c['source'])
 s=s.replace('T14-e24-official-tools','T14-e24-benchmark-tools')
 s=s.replace("('T14-E24-official-'","('T14-E24-cost-'")
 s=s.replace('Full E24 official-validation results have not been produced yet.','Existing official results remain unchanged.')
 s=s.replace('Verified all E22 inputs. No evaluation predictions have been generated.','Verified locked E24 inputs. Benchmark has not started.')
 s=s.replace("'claim_scope': 'E24 exploratory reused official validation'","'claim_scope': 'E24 reduced T4 cost benchmark on reused validation'")
 if c['cell_type']=='markdown' and "## 2." in s:s='## 2. Write the unchanged E24 helpers\n\nRun all cells below; their recorded hashes must stay unchanged. The benchmark uses these helpers for source/weight validation and exact model operations.\n'
 add(c['cell_type'],s)
md('''
## 6. Write the benchmark and fixed measurement protocol

The first 100 sorted official partial-view objects are fixed in advance.
Each object contains four views. There are three timing repetitions per
method, with reversed order in the middle repetition. Each method/repetition
runs in its own process. Ten warm-up objects are excluded from timing.

Predictions must exactly match the saved official baseline/E24 predictions
for these objects. A mismatch stops the benchmark and preserves the error;
do not report a partial or CPU result as the final comparison.
''')
for name in ['run_benchmark.py','benchmark_reference.json','BENCHMARK_PROTOCOL.txt']:
 code(f'%%writefile /content/T14-e24-benchmark-tools/{name}\n'+(HERE/name).read_text())
code('''
# Preserve the final pinned environment and every visible benchmark helper.
(RUN_ROOT/'pip-freeze.txt').write_text(subprocess.check_output([str(ENV_PYTHON),'-m','pip','freeze'],text=True))
(RUN_ROOT/'environment.yml').write_text(subprocess.check_output([str(CONDA),'env','export','-n','t14-openad','--no-builds'],text=True))
for name in ['run_benchmark.py','benchmark_reference.json','BENCHMARK_PROTOCOL.txt']:
    shutil.copy2(TOOLS/name,RUN_ROOT/'code'/name)

def export_evidence(download=True):
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S-%f')
    target=Path('/content')/(RUN_ROOT.name+'-evidence-'+stamp+'.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(RUN_ROOT.rglob('*')):
            rel=path.relative_to(RUN_ROOT)
            if path.is_file() and rel.parts[0]!='OpenAD' and '__pycache__' not in rel.parts:
                bundle.write(path,str(rel))
    print('Saved evidence:',target)
    if download:
        from google.colab import files
        files.download(str(target))
    return target

def benchmark(stage,smoke=False):
    command=[ENV_PYTHON,TOOLS/'run_benchmark.py','--assets',ASSET_SOURCE,
             '--repo',OPENAD,'--output',RUN_ROOT/stage]
    if smoke: command.append('--smoke')
    try:
        run_logged(command,stage)
    finally:
        # Retain and export errors too; the final download cell works after failure.
        export_evidence(download=False)
''')
md('''
## 7. Real T4 smoke check (two objects per method)

This tests both model paths, locked assets and exact prediction parity.
It creates no final cost table. If it fails, stop and download the evidence.
Do not edit model operations or bypass the parity check.
''')
code("benchmark('smoke',smoke=True)")
md('''
## 8. Run the matched benchmark

Both smoke workers must have succeeded. This launches six fresh processes:
three repetitions each of canonical OpenAD and E24, 100 objects per block.
Model and text setup occur again in each process but are excluded from the
timed region. The backbone runs once per object for each method.

Run once. Existing folders are protected against overwriting. If a run
fails, export evidence before starting a new run with the initialization
cell. Do not reset a working runtime just to retry an upload.
''')
code('''
manifest=json.loads((RUN_ROOT/'smoke/benchmark_manifest.json').read_text())
assert manifest['status']=='complete' and manifest['smoke_only'] and not manifest['engineering_only']
for method in ['canonical','e24']:
    smoke=json.loads((RUN_ROOT/f'smoke/{method}_repeat0/run.json').read_text())
    assert smoke['status']=='complete' and smoke['exact_official_prediction_match']
    assert smoke['gpu']=='Tesla T4' and smoke['objects']==2
benchmark('matched')
''')
md('''
## 9. View the verified table and download evidence

Use `benchmark_table.csv` and `benchmark_summary.json` in the final report.
Latency is synchronized GPU inference wall time; memory is PyTorch peak
allocated/reserved process memory. The summary gives the three-repeat range,
not a statistical confidence interval. No new accuracy conclusion follows.

Share the evidence ZIP for verification. It contains measurements, per-object
latencies, object IDs, source/protocol, logs, source/weight hashes and package
versions. It excludes datasets, checkpoint weights and environments.

If a previous cell failed, skip the table cell and run the download cell.
''')
code('''
run_logged([ENV_PYTHON,TOOLS/'run_benchmark.py','--output',RUN_ROOT/'matched','--summarize'],'verified_summary')
summary=json.loads((RUN_ROOT/'matched/benchmark_summary.json').read_text())
print(json.dumps(summary,indent=2))
from IPython.display import display
import pandas as pd
display(pd.read_csv(RUN_ROOT/'matched/benchmark_table.csv'))
''')
code('export_evidence()')
nb={'cells':cells,'metadata':{'colab':{'name':'T14_E24_T4_Cost_Benchmark.ipynb'},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
target=OUT/'T14_E24_T4_Cost_Benchmark.ipynb';target.write_text(json.dumps(nb,indent=1)+'\n')
print(target, len(cells),'cells')
