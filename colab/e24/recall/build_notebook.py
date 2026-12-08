"""Build the Colab T4 notebook for E24's recall-guardrail check."""
import ast
import json
import textwrap
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
OUT=ROOT/'output/e24'
old=json.loads((ROOT/'output/e23/T14_E23_Technique_Comparison_T4.ipynb').read_text())
base=[''.join(c['source']) for c in old['cells'] if c['cell_type']=='code']
cells=[]

def one(prefix):return next(s for s in base if s.startswith(prefix))

def add(kind,s):
    s=s if s.startswith('%%writefile ') else textwrap.dedent(s).strip()+'\n'
    cell=dict(cell_type=kind,metadata={},source=s.splitlines(keepends=True))
    if kind=='code':
        if not s.startswith('%%writefile '): ast.parse(s)
        cell.update(execution_count=None,outputs=[])
    cells.append(cell)

def md(s):add('markdown',s)
def code(s):add('code',s)

md("""
# T14 · E24: reduce false alarms within the recall limit

No retraining. Use E23's saved E22-style ensembles at epochs 2, 5, 10, and
test a fixed set of background offsets. A candidate must improve mIoU and
reduce background false positives with **no more than 2 percentage points of
foreground recall loss** relative to canonical OpenAD. Select on development
only. If nothing qualifies, stop.

Use a **T4 GPU** and the Colab Files panel, with no Drive mount. First upload
**T14-E24-recall-development-assets.zip** (43 MB). Upload
**T14-E24-recall-confirmation-assets.zip** (70 MB) only after selection.
The 400 development objects are reused from E23. The 800 confirmation objects
exclude all 5,378 distinct E20–E23 study objects and official validation.
The pretrained model may have seen these official-training objects. There is
only one positive `lift` object in confirmation, so interpret class-level
results cautiously. No full E24 results exist yet.
""")
md('## 1. Start a run and set up the T4')
code(one('from pathlib import Path\nimport datetime').replace('T14-E23-comparison','T14-E24-recall').replace('T14-e23-tools','T14-e24-recall-tools'))
code(one("run_logged(['nvidia-smi'"))
code(next(s for s in base if "'install_torch'" in s and "'install_clip'" in s))
md('## 2. Save the readable code and pre-scoring protocol')
for n in ('adapter.py','metrics.py','e19_geometry.py','audit_labels.py','run_e22.py',
          'PROTOCOL.md','assets_expected.json','run_recall.py','E24_PROTOCOL.md','validation_assets.json','zip_identity.json'):
    src=HERE/n if (HERE/n).is_file() else ROOT/'colab/e22'/n
    body=src.read_text()
    if n.endswith('.py'):ast.parse(body)
    code(f'%%writefile /content/T14-e24-recall-tools/{n}\n'+body)
md('## 3. Stage the pinned OpenAD source')
code(one('import difflib, shutil').replace('E23 matched official-training-subset study; no independent generalization claim',
     'E24 recall guardrail with fixed E23 weights; no independent generalization claim'))
md("""
## 4. Upload and verify the development ZIP

Go to Files and upload **T14-E24-recall-development-assets.zip**. Then run
the following cell. It waits for bytes and checks the archive identity.
If transfer stalls, finish the upload and rerun only this cell.
""")
code("""
def accept_assets(phase):
    spec = json.loads((TOOLS/'zip_identity.json').read_text())[phase]
    archive = Path('/content')/f'T14-E24-recall-{phase}-assets.zip'
    expected = {p:v for p,v in json.loads((TOOLS/'validation_assets.json').read_text()).items()
                if p.startswith('confirmation/') == (phase == 'confirmation')}
    if any(not (ASSET_SOURCE/p).is_file() for p in expected):
        status = None
        changed = time.monotonic()
        while True:
            n = archive.stat().st_size if archive.is_file() else 0
            print(f'{phase}: {n:,} / {spec["bytes"]:,} bytes', flush=True)
            if n > spec['bytes']:
                raise ValueError('Wrong ZIP size.')
            if n == spec['bytes'] and zipfile.is_zipfile(archive):
                break
            if n != status:
                status, changed = n, time.monotonic()
            if time.monotonic()-changed >= 300:
                raise TimeoutError('Upload stalled; finish it in Files and rerun this cell.')
            time.sleep(15)
        if sha256(archive) != spec['sha256']:
            raise ValueError('ZIP hash differs. Upload the supplied archive.')
        with zipfile.ZipFile(archive) as z:
            for rel in expected:
                z.extract(ASSET_SOURCE.name+'/'+rel, '/content')
    for rel, details in expected.items():
        p=ASSET_SOURCE/rel
        if p.stat().st_size != details['bytes'] or sha256(p) != details['sha256']:
            raise ValueError('Asset mismatch: '+rel)
    (RUN_ROOT/f'{phase}_assets_verified.json').write_text(json.dumps(expected,indent=2))
    print('Verified', phase, 'assets.')

accept_assets('development')
""")
md('## 5. Align the GPU package versions with E23')
code("""
frozen=(ASSET_SOURCE/'lock/pip-freeze.txt').read_text().splitlines()
nvidia=[line for line in frozen if line.startswith('nvidia-')]
if not nvidia or not all('==' in line for line in nvidia):
    raise ValueError('E23 inventory lacks pinned NVIDIA package versions.')
run_logged([ENV_PYTHON,'-m','pip','install',*nvidia],'align_e23_cuda_packages')
(RUN_ROOT/'pip-freeze.txt').write_text(subprocess.check_output([str(ENV_PYTHON),'-m','pip','freeze'],text=True))
""")
md('## 6. Define phase execution and evidence export')
code(one('def run_stage(stage):').replace("TOOLS/'run_comparison.py'","TOOLS/'run_recall.py'"))
code("""
shutil.copytree(ASSET_SOURCE/'lock',RUN_ROOT/'lock')
shutil.copy2(ASSET_SOURCE/'split_manifest.json',RUN_ROOT/'split_manifest.json')
""")
md('## 7. Smoke check two objects on the T4')
code("smoke=run_stage('smoke')\nprint('Engineering objects checked:',smoke['objects'])")
md("""
## 8. Select on development and save the evidence

A candidate must meet all three requirements. If none qualifies, download
the evidence and stop. Do not change settings or upload confirmation to find
a winner. The leaderboard and lock are in the evidence.
""")
code("development=run_stage('development')\nprint('Locked (epoch, background offset):',development['selected_candidate'])")
code('export_evidence()')
md("""
## 9. Upload confirmation only if a candidate was locked

If there is a winner, upload **T14-E24-recall-confirmation-assets.zip** through
the Files panel. Confirm only canonical OpenAD, the locked candidate and the
unadjusted E23 winner. Save the final evidence. Do not use these results to
change the choice.
""")
code("""
locked=json.loads((RUN_ROOT/'development/run.json').read_text())
if locked['status'] != 'complete':
    raise RuntimeError('Development has not completed.')
if locked['selected_candidate'] is None:
    print('No candidate met the development guardrail. Confirmation skipped.')
else:
    accept_assets('confirmation')
    confirmation=run_stage('confirmation')
    print('All three targets met:',confirmation['all_three_targets_met'])
    print('Entire recall interval above or at −2 pp:',confirmation['recall_interval_above_minus_2pp'])
""")
md('## 10. Export final evidence')
code('export_evidence()')
name='T14_E24_Recall_Guardrail_T4.ipynb'
for i,c in enumerate(cells):c['id']=f'e24r-{i:03}'
old['cells']=cells
old['metadata']['colab']['name']=name
(OUT/name).write_text(json.dumps(old,ensure_ascii=False,indent=1)+'\n')
print(OUT/name,len(cells))
