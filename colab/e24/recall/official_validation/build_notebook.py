"""Build a readable standalone E24 official-validation notebook."""
import ast
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
OUT = ROOT/'output/e24'
base = json.loads((ROOT/'output/e22/T14_E22_Locked_Validation_T4.ipynb').read_text())
sources = [''.join(c['source']) for c in base['cells'] if c['cell_type'] == 'code']
cells = []


def pick(prefix):
    return next(s for s in sources if s.startswith(prefix))


def add(kind, s):
    s = s if s.startswith('%%writefile ') else textwrap.dedent(s).strip()+'\n'
    c = dict(cell_type=kind, metadata={}, source=s.splitlines(keepends=True))
    if kind == 'code':
        if not s.startswith('%%writefile '):
            ast.parse(s)
        c.update(execution_count=None, outputs=[])
    cells.append(c)


def md(s):
    add('markdown', s)


def code(s):
    add('code', s)


md("""
# E24 · Locked official validation

Test whether the confirmed E24 gains carry over to official validation.
The fixed candidate is the **three-seed E23 E22-style epoch-10 ensemble**
with **background offset 0.5**. There is no training, checkpoint selection,
offset search or prompt change. Canonical OpenAD is the paired baseline.
An unshifted ensemble is included as a secondary control.

Use **T4 GPU** and upload **T14-E24-official-validation-assets.zip**
(about 254 MB) through Colab's Files panel into `/content`. No Drive
mount or earlier training ZIP is needed. Partial views are the primary
evaluation. Full shapes are a separate control using the same partial-trained
checkpoint. The same validation objects were used in earlier studies, so
report this as exploratory reused-validation evidence, not a new independent
test. Full E24 official-validation results have not been produced yet.
""")
md('## 1. Create a new run and verify the T4 environment')
init = pick('from pathlib import Path\nimport datetime')
code(init.replace('T14-e22-validation-tools', 'T14-e24-official-tools')
     .replace('T14-E22-validation-assets', 'T14-E24-official-validation-assets')
     .replace("('T14-E22-validation-'", "('T14-E24-official-'"))
code(pick("run_logged(['nvidia-smi'"))
code(next(s for s in sources if "'install_torch'" in s and "'install_clip'" in s))
md("""
## 2. Write the visible source and protocol

Run all writefile cells. The unchanged E22 and E24 helpers are included for
their recorded hashes and shared metric functions; this notebook calls only
`run_official.py`. The fixed protocol is specified before any validation
scores.
""")
helpers = ('adapter.py', 'metrics.py', 'audit_labels.py', 'e19_geometry.py',
           'run_e22.py', 'PROTOCOL.md', 'assets_expected.json', 'run_recall.py',
           'E24_PROTOCOL.md', 'validation_assets.json', 'run_official.py',
           'OFFICIAL_PROTOCOL.md', 'official_assets.json', 'e19_baseline_reference.json')
for n in helpers:
    options = (HERE/n, HERE.parent/n, ROOT/'colab/e22'/n)
    src = next(p for p in options if p.is_file())
    if n.endswith('.py'):
        ast.parse(src.read_text())
    code(f'%%writefile /content/T14-e24-official-tools/{n}\n'+src.read_text())
md('## 3. Stage the original OpenAD source with the confirmed float32 policy')
code(pick('import difflib, shutil').replace('E22 exploratory reused official validation',
                                           'E24 exploratory reused official validation'))
md("""
## 4. Upload and verify the official-validation assets

Upload the supplied ZIP in the Files panel first. This cell watches the file
size, checks the archive and validates each extracted input and lock file.
If it stops after five minutes without progress, complete the upload and
rerun this cell without resetting the runtime.
""")
old_id = json.loads((ROOT/'colab/e22/validation/validation_asset_zip_identity.json').read_text())
new_id = json.loads((HERE/'official_zip.json').read_text())
upload = pick("expected = json.loads((TOOLS/'validation_assets_expected.json')")
code(upload.replace("TOOLS/'validation_assets_expected.json'", "TOOLS/'official_assets.json'")
     .replace('T14-E22-validation-assets', 'T14-E24-official-validation-assets')
     .replace(str(old_id['bytes']), str(new_id['bytes']))
     .replace(old_id['sha256'], new_id['sha256']))
md("""
## 5. Align the NVIDIA packages with the verified E24 run

The runner requires the confirmed Python 3.10, PyTorch, NumPy, CLIP and
CUDA package versions and records whether the entire inventory matches.
""")
code("""
frozen=(ASSET_SOURCE/'e24_lock/pip-freeze.txt').read_text().splitlines()
pins=[line for line in frozen if line.startswith('nvidia-')]
if not pins or not all('==' in line for line in pins):
    raise ValueError('The confirmed inventory must contain pinned NVIDIA packages.')
run_logged([ENV_PYTHON,'-m','pip','install',*pins],'align_e24_cuda_packages')
(RUN_ROOT/'pip-freeze.txt').write_text(subprocess.check_output([str(ENV_PYTHON),'-m','pip','freeze'],text=True))
""")
md("""
## 6. Define split execution and evidence export

Do not overwrite phase outputs. After a failure, export the evidence and
preserve the full error. Each full split requires a matching successful T4
smoke in this run. Evidence includes the locked adapter weights and records,
saved predictions, counts, audits and logs; it excludes the raw validation
data and the original OpenAD model weights.
""")
code("""
def run_split(split, smoke=False):
    folder='smoke_'+split if smoke else split
    command=[ENV_PYTHON, TOOLS/'run_official.py', '--split', split, '--assets', ASSET_SOURCE,
             '--repo', OPENAD, '--output', RUN_ROOT/folder]
    run_logged(command+(['--smoke'] if smoke else []),folder)

shutil.copytree(ASSET_SOURCE/'e24_lock', RUN_ROOT/'e24_lock')

def export_evidence():
    from google.colab import files
    stamp=datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S-%f')
    target=Path('/content')/(RUN_ROOT.name+'-evidence-'+stamp+'.zip')
    with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED,allowZip64=True) as bundle:
        for path in sorted(RUN_ROOT.rglob('*')):
            rel=path.relative_to(RUN_ROOT)
            if path.is_file() and rel.parts[0]!='OpenAD' and '__pycache__' not in rel.parts:
                bundle.write(path,str(rel))
    print('Saved evidence:',target)
    files.download(str(target))
""")
md("""
## 7. Smoke check both input paths on the T4

The two-object runs verify the exact confirmed weights and input paths and
report no research metrics. Stop if either fails.
""")
code("run_split('partial',smoke=True)\nrun_split('full',smoke=True)")
md("""
## 8. Primary partial-view evaluation

Run the fixed candidate on all 2,285 objects / 9,140 views. A joint result
requires mIoU to improve and background FPR to decrease with intervals clearing
zero. Recall must remain within 2 pp of canonical OpenAD. The full recall
interval is reported separately. Check whether the baseline count fingerprint
matches E19 before making historical comparisons.
""")
code("run_split('partial')")
code('export_evidence()')
md("""
## 9. Separate full-shape control

The same locked ensemble and offset are used on 2,285 full shapes. Its result
does not substitute for the primary partial-view result. Do not change the
setting based on either outcome.
""")
code("run_split('full')")
md("""
## 10. Download the final evidence

Share the final ZIP for verification. Lower recall by less than 2 pp satisfies
the preset guardrail; it does not mean zero recall loss. Even if the targets
pass, these reused validation objects do not establish independent generalization.
""")
code('export_evidence()')
name = 'T14_E24_Locked_Validation_T4.ipynb'
for i, c in enumerate(cells):
    c['id'] = f'e24v-{i:03}'
base['cells'] = cells
base['metadata']['colab']['name'] = name
(OUT/name).write_text(json.dumps(base, ensure_ascii=False, indent=1)+'\n')
print(OUT/name, len(cells), 'cells')
