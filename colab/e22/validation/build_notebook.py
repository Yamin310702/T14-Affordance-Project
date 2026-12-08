"""Create the standalone, readable E22 locked validation notebook."""
import ast
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT/'output/e22'
base = json.loads((OUT/'T14_E22_Residual_Adapter_T4.ipynb').read_text())
basecode = [''.join(c['source']) for c in base['cells'] if c['cell_type']=='code']
cells = []


def add(kind,s):
    s = s if s.startswith('%%writefile ') else textwrap.dedent(s).strip()+'\n'
    cell = {'cell_type':kind,'metadata':{},'source':s.splitlines(keepends=True)}
    if kind=='code':
        if not s.startswith('%%writefile '):
            ast.parse(s)
        cell.update(execution_count=None,outputs=[])
    cells.append(cell)


def md(s):
    add('markdown',s)


def code(s):
    add('code',s)


md("""
# E22 · Locked official validation

Compare **canonical OpenAD** with the **verified epoch-5 adapter**. No training, threshold sweep, or alternative checkpoint is allowed. Partial views are the primary result; full shapes are a separate control using the same partial-trained checkpoint. The official validation set was previously examined in E19/E20, so report this as exploratory reused-validation evidence.

**You need:** a **T4 GPU** runtime and **T14-E22-validation-assets.zip** (about 253 MB). Upload that ZIP through Colab's Files panel into `/content`. It includes the validation data, base checkpoint, and the existing adapter and lock records. The E22 training ZIP is not used. No Drive mount. Run the sections in order.
""")
md("## 1. Start a fresh validation run and set up T4")
code(next(s for s in basecode if 'PREFIX = Path' in s and 'def run_logged' in s)
     .replace('T14-E22-', 'T14-E22-validation-').replace('T14-e22-tools','T14-e22-validation-tools'))
code(next(s for s in basecode if s.startswith("run_logged(['nvidia-smi'")))
code(next(s for s in basecode if "'install_torch'" in s and "'install_clip'" in s))
md("""
## 2. Save the visible protocol and helpers

Run all of these plain-text cells. The original E22 helper hashes must match. The training helper is included for matching evaluation functions and the lock check; no training command is called here.
""")
for n in ('audit_labels.py','e19_geometry.py','metrics.py','adapter.py','run_e22.py',
          'PROTOCOL.md','assets_expected.json','run_locked_validation.py',
          'VALIDATION_PROTOCOL.md','validation_assets_expected.json','e19_baseline_reference.json'):
    source = HERE/n if (HERE/n).exists() else HERE.parent/n
    body = source.read_text()
    if n.endswith('.py'):
        ast.parse(body)
    code(f'%%writefile /content/T14-e22-validation-tools/{n}\n'+body)
md("## 3. Stage the same E22 OpenAD source")
code(next(s for s in basecode if s.startswith('import difflib, shutil'))
     .replace('E22 official-training subset study; no unseen-object or validation claim',
              'E22 exploratory reused official validation'))
md("""
## 4. Upload and verify the validation ZIP

Upload the ZIP through **Files → Upload**. The cell reports progress and checks exact hashes. If it stalls, keep the runtime, complete the upload, and rerun this cell. The existing epoch-5 lock is verified again by the runner before scoring.
""")
old=json.loads((HERE.parent/'asset_zip_identity.json').read_text())
new=json.loads((HERE/'validation_asset_zip_identity.json').read_text())
upload=next(s for s in basecode if s.startswith("expected = json.loads((TOOLS/'assets_expected.json')"))
code(upload.replace("TOOLS/'assets_expected.json'", "TOOLS/'validation_assets_expected.json'")
     .replace('T14-E22-assets','T14-E22-validation-assets').replace(str(old['bytes']),str(new['bytes']))
     .replace(old['sha256'],new['sha256']))
md("""
## 5. Reconcile the CUDA package versions with the verified E22 run

This reuses the pinned core stack and aligns NVIDIA wheel versions to the saved E22 inventory. The runner checks these versions and records whether the whole inventory also matches.
""")
code("""
frozen = (ASSET_SOURCE/'lock/pip-freeze.txt').read_text().splitlines()
nvidia_versions = [line for line in frozen if line.startswith('nvidia-')]
if not all('==' in line for line in nvidia_versions) or not nvidia_versions:
    raise ValueError('Expected pinned NVIDIA dependencies from E22.')
run_logged([ENV_PYTHON, '-m', 'pip', 'install', *nvidia_versions], 'align_e22_cuda_packages')
freeze = subprocess.check_output([str(ENV_PYTHON), '-m', 'pip', 'freeze'], text=True)
(RUN_ROOT/'pip-freeze.txt').write_text(freeze)
""")
md("""
## 6. Define execution and evidence export

Each successful split records predictions, per-object counts, point transitions and intervals. The evidence ZIP excludes the raw data and backbone. Export after the primary split, and again after the full-shape control or a failure.
""")
export=next(s for s in basecode if s.startswith('def run_stage(stage):')).split('def export_evidence():',1)[1]
code("""
def run_split(split, smoke=False):
    folder = 'smoke_'+split if smoke else split
    command = [ENV_PYTHON, TOOLS/'run_locked_validation.py', '--split', split,
               '--assets', ASSET_SOURCE, '--repo', OPENAD, '--output', RUN_ROOT/folder]
    run_logged(command+(['--smoke'] if smoke else []), folder)

for record in ('smoke', 'train', 'development', 'confirmation'):
    target = RUN_ROOT/'lock'/record/'run.json'
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ASSET_SOURCE/'lock'/record/'run.json', target)
shutil.copy2(ASSET_SOURCE/'lock/train/epoch_5.pt', RUN_ROOT/'lock/train/epoch_5.pt')

def export_evidence():
"""+export)
md("""
## 7. Two-object T4 smoke checks

These verify both input paths; neither reports research metrics. If either fails, export evidence before starting a full evaluation.
""")
code("run_split('partial', smoke=True)\nrun_split('full', smoke=True)")
md("""
## 8. Primary partial-view validation

Run 2,285 objects / 9,140 views. Compare the paired intervals against zero. Check the reported E19 baseline fingerprint before making a historical comparison. Export the evidence as soon as this finishes.
""")
code("run_split('partial')")
code('export_evidence()')
md("""
## 9. Separate full-shape control

Run 2,285 full shapes using the same backbone and adapter. This does not overwrite or substitute for the partial-view result.
""")
code("run_split('full')")
md("## 10. Download the final evidence ZIP")
code('export_evidence()')

name='T14_E22_Locked_Validation_T4.ipynb'
for i,c in enumerate(cells):
    c['id']=f'e22v-{i:03}'
base.update(cells=cells)
base['metadata']['colab']['name']=name
(OUT/name).write_text(json.dumps(base,indent=1,ensure_ascii=False)+'\n')
print(OUT/name,len(cells))
