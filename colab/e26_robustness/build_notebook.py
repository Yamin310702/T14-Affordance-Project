import ast,json,textwrap
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e26_robustness'
base=json.loads((ROOT/'output/e24/benchmark/T14_E24_T4_Cost_Benchmark.ipynb').read_text());cells=[]
def add(kind,s):
 s=s if s.startswith('%%writefile ') else textwrap.dedent(s).strip()+'\n';c={'cell_type':kind,'id':f'e26r-{len(cells):03}','metadata':{},'source':s.splitlines(keepends=True)}
 if kind=='code':
  body=s.split('\n',1)[1] if s.startswith('%%writefile ') else s
  if not s.startswith('%%writefile ') or s.split('\n',1)[0].endswith('.py'):ast.parse(body)
  c.update(outputs=[],execution_count=None)
 cells.append(c)
def md(s):add('markdown',s)
def code(s):add('code',s)
md('''
# T14 · E26 fixed-model robustness check

**No training or tuning.** Test canonical OpenAD and locked E24 on clean inputs,
Gaussian coordinate noise (two levels) and random point removal (two levels).
All five conditions use the same fixed 400 partial-view objects. E24 retains
its original three epoch-10 heads, canonical queries and background offset .5.

This addresses **specific synthetic robustness**, not independent unseen-data
generalization. The official-validation objects were examined previously.
The earlier full-shape mIoU result remains uncertain; this test does not change
that conclusion. No E26 T4 result exists until you run this notebook.

Use **T4 GPU**. Reuse **T14-E24-official-validation-assets.zip** (about 254 MB)
in `/content`, or its already extracted folder. No new input ZIP, Drive mount,
old 1.64 GB backup or E25 training assets are required. Run cells in order.
''')
for cell in base['cells'][1:26]:
 s=''.join(cell['source']).replace('T14-e24-benchmark-tools','T14-e26-robust-tools').replace("('T14-E24-cost-'","('T14-E26-robust-'")
 if cell['cell_type']=='code' and s.startswith("run_logged(['nvidia-smi'"):
  s="import shutil\nif shutil.which('nvidia-smi') is None:\n    raise RuntimeError('No NVIDIA GPU attached. In Colab select Runtime > Change runtime type > T4 GPU, connect, then rerun from section 1. Stop if no GPU can be allocated.')\n"+s
 s=s.replace('E24 reduced T4 cost benchmark on reused validation','E26 synthetic robustness on reused validation')
 add(cell['cell_type'],s)
md('''
## 6. Write the fixed corruption protocol and runner

Noise is added after clean normalization, at standard deviations .01 and .02
of the clean unit-radius cloud. Point-removal conditions retain 1536 and 1024
of the original 2048 points per view. Labels follow the retained point indices.
No labels are copied onto different points. Compare drop-condition degradation
against clean predictions restricted to those exact retained points.

The subset, all conditions and random seeds are fixed before the stress results.
Do not select favorable conditions, thresholds, seeds or checkpoints afterward.
''')
for name in ['corruptions.py','run_robustness.py','ROBUSTNESS_PROTOCOL.txt','robustness_reference.json']:
 code(f'%%writefile /content/T14-e26-robust-tools/{name}\n'+(HERE/name).read_text())
code('''
for name in ['corruptions.py','run_robustness.py','ROBUSTNESS_PROTOCOL.txt','robustness_reference.json']:
    shutil.copy2(TOOLS/name,RUN_ROOT/'code'/name)
(RUN_ROOT/'environment.yml').write_text(subprocess.check_output([str(CONDA),'env','export','-n','t14-openad','--no-builds'],text=True))

def export_evidence(download=True):
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S-%f')
    target=Path('/content')/(RUN_ROOT.name+'-evidence-'+stamp+'.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as bundle:
        for path in sorted(RUN_ROOT.rglob('*')):
            rel=path.relative_to(RUN_ROOT)
            if path.is_file() and rel.parts[0]!='OpenAD' and '__pycache__' not in rel.parts:
                bundle.write(path,str(rel))
    print('Evidence saved:',target)
    if download:
        from google.colab import files
        files.download(str(target))
    return target

def run_stress(smoke=False):
    folder='smoke' if smoke else 'robustness'
    command=[ENV_PYTHON,TOOLS/'run_robustness.py','--assets',ASSET_SOURCE,'--repo',OPENAD,'--output',RUN_ROOT/folder]
    if smoke:command.append('--smoke')
    try:
        run_logged(command,folder)
    finally:
        export_evidence(download=False)
''')
md('''
## 7. Two-object real-T4 smoke: every input path

This verifies the clean prediction fingerprints and all five point-input
conditions. It exports no research scores. Stop on any error.
''')
code('run_stress(smoke=True)')
md('''
## 8. Fixed 400-object test

Both methods share one frozen-backbone feature extraction per object/condition.
Four stress variants plus clean are evaluated; there is no training. Duration
is not yet measured for this test. Keep the runtime connected and preserve
all outcomes. The runner requires the matching real-T4 smoke and protects
existing output folders against overwrite.
''')
code('run_stress()')
md('''
## 9. Inspect the table and download evidence

For each condition report clean/corrupt mIoU, background FPR and foreground
recall, plus paired intervals. Degradation compares corrupt results to clean
predictions on the same points. Difference-of-degradation intervals address
whether E24 degrades less, rather than merely starting with a higher score.

Report all conditions. These are fixed synthetic perturbations on reused
objects, not a guarantee of real-domain robustness. Point removal also changes
point sampling; it does not represent every real occlusion pattern. No overall
winner is selected by this notebook. Share the final ZIP for verification.
''')
code('''
record=json.loads((RUN_ROOT/'robustness/run.json').read_text())
assert record['status']=='complete' and not record['smoke_only']
from IPython.display import display
import pandas as pd
display(pd.read_csv(RUN_ROOT/'robustness/robustness_table.csv'))
print('All five conditions saved. Download the evidence for paired-interval analysis.')
''')
code('export_evidence()')
nb={'cells':cells,'metadata':{'colab':{'name':'T14_E26_Robustness_T4.ipynb'},'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'}},'nbformat':4,'nbformat_minor':5}
path=OUT/'T14_E26_Robustness_T4.ipynb';path.write_text(json.dumps(nb,indent=1)+'\n');print(path,len(cells),'cells')
