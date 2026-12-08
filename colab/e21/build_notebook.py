"""Build the readable E21 T4 notebook using the verified E20 setup cells."""
from pathlib import Path
import ast
import json
import textwrap

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT/'output/e21'
base = json.loads((ROOT/'output/e20/T14_E20_Development_T4.ipynb').read_text())
basecode = [''.join(c['source']) for c in base['cells'] if c['cell_type'] == 'code']
cells = []


def md(s):
    cells.append(dict(cell_type='markdown', metadata={}, source=textwrap.dedent(s).strip().splitlines(keepends=True)))


def code(s):
    s = textwrap.dedent(s).strip()+'\n'
    ast.parse(s)
    cells.append(dict(cell_type='code', metadata={}, source=s.splitlines(keepends=True), execution_count=None, outputs=[]))


def helper(name):
    s = (HERE/name).read_text()
    if name.endswith('.py'):
        ast.parse(s)
    cells.append(dict(cell_type='code', metadata={}, source=(f'%%writefile /content/T14-e21-tools/{name}\n'+s).splitlines(keepends=True), execution_count=None, outputs=[]))


md('''
# T14 · E21: action-specific conservative rejection

**Question:** can we improve 18-action mIoU while reducing false alarms, using action-specific thresholds on frozen canonical OpenAD?

E20 reduced false alarms but did not reliably improve validation mIoU. E21 is a separate follow-up, not a replacement result. The model, queries, checkpoint and point sampling stay fixed. For each point, keep the baseline-winning action only if its margin above `none` reaches that action's nonnegative threshold. Otherwise predict `none`. This cannot add or switch action predictions, but can remove valid points. An mIoU improvement is not guaranteed.

| Phase | Objects | Purpose |
| --- | ---: | --- |
| Fitting | 600 | Fit four regularized action-threshold vectors and one global comparator. |
| Selection | 200 | Choose among these candidates; require higher mIoU and lower background FPR. |
| Confirmation | 300 | Evaluate the locked winner and paired uncertainty; no retuning. |

All 1,100 objects come from official training and exclude the 400 E20 development objects. The pretrained checkpoint may have trained on them. This is **fresh calibration data, not an unseen-object model test**. Category proportions approximately follow the available training pool, with guaranteed action coverage. Rare actions can still have very few positive objects; thresholds stay zero unless fitting support meets the fixed minimum.

**Use:** open this notebook in Google Colab, select **T4 GPU**, and run top to bottom. Upload **T14-E21-assets.zip** (about 125 MB) to `/content` using the Files panel. No Drive, Mac paths, Windows paths, original 1.64 GB backup, or Conda activation commands are required. Each teammate has a separate runtime and must upload the same asset ZIP. All helper code appears as readable text below.

This notebook stops after training-only confirmation. No E21 T4 results exist until you run it. Do not tune using old validation or confirmation results.
''')
md('''
## 1. Start a new E21 run
Run this initialization once. It creates a new results folder and reuses the isolated Python environment if present. Rerunning this cell starts a different run. `/content` is temporary: download evidence before disconnecting.
''')
init = next(s for s in basecode if 'PREFIX = Path' in s and 'def run_logged' in s)
init = init.replace('T14-e20-tools', 'T14-e21-tools').replace('T14-e19-source', 'T14-e21-source').replace('T14-E20', 'T14-E21')
code(init)
md('''
## 2. Verify T4 and install dependencies
These setup cells reuse the established Python 3.10, PyTorch 2.5.1/CUDA 12.1, NumPy 1.26.4 and pinned CLIP stack. The CUDA check performs a real GPU calculation. A warning alone is not a failed run. Stop if GPU quota prevents access; there is no CPU fallback or mock NVIDIA library.
''')
code(next(s for s in basecode if s.startswith("run_logged(['nvidia-smi'")))
code(next(s for s in basecode if "'install_torch'" in s and "'install_clip'" in s))
md('''
## 3. Save the visible helpers and fixed protocol
Run each `%%writefile` cell. These save exactly the code displayed. The canonical inference, geometry, metrics and annotation audit follow E20. The new decision layer fits per-action gates, selects on a separate subset, and checks the lock before confirmation.

Threshold grid: 0, .025, .05, .1, .2, .3, .5, .75, 1, 1.5, 2. Regularization strengths: 0, .002, .01, .05. Each action needs at least 20 GT-positive fitting objects and 20 objects with a baseline prediction; otherwise its threshold is zero. The penalty favors smaller thresholds. See the protocol below for the complete fixed selection rule.
''')
for name in ['e19_geometry.py', 'audit_labels.py', 'metrics.py', 'cache.py', 'decision.py', 'run_e21.py', 'test_e21.py', 'PROTOCOL.md', 'assets_expected.json']:
    helper(name)
md('''
## 4. Stage the pinned OpenAD model source
This downloads the same archived source commit used in E20 and stages a separate float32 model copy. It does not require pushing E21 files to GitHub. Helper files and model hashes are saved with the run.
''')
stage = next(s for s in basecode if s.startswith('import difflib, shutil'))
stage = stage.replace('policy for E19 CUDA', 'policy for E21 CUDA').replace("'exploratory reused validation; no T4 result claimed before execution'", "'training-only E21 development; no unseen-object or validation claim'")
code(stage)
md('''
## 5. Upload and verify T14-E21-assets.zip
Upload the supplied ZIP through Colab's Files panel to `/content`. This cell watches progress every 15 seconds and stops after five minutes without progress. It does not start the upload itself. If interrupted, keep the runtime, complete the upload, and rerun this cell.

Every input is checked against its expected size and SHA-256. The ZIP includes only the three small paired training subsets, their manifest, and the partial-trained checkpoint. It is not the E20 or original backup ZIP.
''')
identity = json.loads((HERE/'asset_zip_identity.json').read_text())
code('''
expected = json.loads((TOOLS/'assets_expected.json').read_text())
if any(not (ASSET_SOURCE/relative).is_file() for relative in expected):
    expected_bytes = ZIP_BYTES
    previous = None
    changed_at = time.monotonic()
    deadline = changed_at+3600
    while True:
        size = BACKUP_ZIP.stat().st_size if BACKUP_ZIP.is_file() else 0
        print(f'Upload: {size:,} / {expected_bytes:,} bytes ({100*size/expected_bytes:.1f}%)', flush=True)
        if size > expected_bytes:
            raise RuntimeError('Wrong ZIP size. Use T14-E21-assets.zip.')
        if size == expected_bytes and zipfile.is_zipfile(BACKUP_ZIP):
            break
        if size != previous:
            previous = size
            changed_at = time.monotonic()
        if time.monotonic()-changed_at >= 300 or time.monotonic() > deadline:
            raise RuntimeError('Upload stalled or not started. Check Files panel, finish upload, then rerun this cell.')
        time.sleep(15)
    if sha256(BACKUP_ZIP) != 'ZIP_HASH':
        raise ValueError('ZIP checksum mismatch.')
    with zipfile.ZipFile(BACKUP_ZIP) as bundle:
        for relative in expected:
            bundle.extract('T14-E21-assets/'+relative, '/content')
verified = {}
for relative, identity in expected.items():
    path = ASSET_SOURCE/relative
    if path.stat().st_size != identity['bytes'] or sha256(path) != identity['sha256']:
        raise ValueError('Input hash mismatch: '+relative)
    verified[relative] = dict(identity, source=str(path))
(RUN_ROOT/'asset_verification.json').write_text(json.dumps(verified, indent=2))
manifest = json.loads((ASSET_SOURCE/'subset_manifest.json').read_text())
seen = set(manifest['excluded_e20_ids'])
assert len(seen) == 400 and manifest['train_validation_overlap'] == 0
for phase, n in [('fit',600), ('selection',200), ('confirmation',300)]:
    ids = set(manifest['splits'][phase]['shape_ids'])
    assert len(ids) == n and not ids & seen
    seen.update(ids)
    print(phase, n, 'objects;', manifest['splits'][phase]['views'], 'views')
    print('Positive-object support:', manifest['splits'][phase]['positive_objects_by_action'])
CHECKPOINT = ASSET_SOURCE/'checkpoints/best_model_openad_pn2_partial.t7'
print('All input hashes and partition exclusions verified.')
run_logged([ENV_PYTHON, '-m', 'unittest', 'discover', '-s', TOOLS, '-p', 'test_e21.py', '-v'], 'e21_tests')
'''.replace('ZIP_BYTES', str(identity['bytes'])).replace('ZIP_HASH', identity['sha256']))
md('''
## 6. Define phase execution and evidence export
A phase never overwrites an existing result folder. Failed runs remain available for inspection. If a phase fails, run the export cell below to preserve the traceback and logs. Do not change helper code between fitting, selection and confirmation; their hashes must match.
''')
code('''
RESULTS = RUN_ROOT/'results'
RESULTS.mkdir(exist_ok=True)

def run_phase(phase):
    command = [ENV_PYTHON, TOOLS/'run_e21.py', '--phase', phase,
               '--assets', ASSET_SOURCE, '--repo', OPENAD, '--results', RESULTS]
    run_logged(command, phase)
    return json.loads((RESULTS/phase/'run.json').read_text())

def export_evidence():
    from google.colab import files
    target = Path('/content')/(RUN_ROOT.name+'-evidence-'+datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S')+'.zip')
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as bundle:
        for path in RUN_ROOT.rglob('*'):
            if path.is_file():
                relative = path.relative_to(RUN_ROOT)
                if relative.parts[0] != 'OpenAD' and '__pycache__' not in relative.parts:
                    bundle.write(path, str(relative))
    print('Saved evidence:', target)
    files.download(str(target))
''')
md('''
## 7. Smoke check two fitting objects
This small GPU check verifies the real model/data path and that zero-threshold predictions exactly match native canonical argmax. It is not an E21 result and cannot be used as a fitting or confirmation cache. Then continue to the complete fitting phase.
''')
code('''
run_logged([ENV_PYTHON, TOOLS/'cache.py', '--subset-root', ASSET_SOURCE,
            '--repo', OPENAD, '--checkpoint', CHECKPOINT, '--phase', 'fit',
            '--device', 'cuda', '--max-objects', '2', '--output', RUN_ROOT/'smoke'], 'smoke')
''')
md('''
## 8. Fit on 600 training objects
This phase uses fitting scores only. It produces four action-specific vectors and one global comparator. Low-support actions stay at zero in the action-specific vectors. No confirmation or validation score is used. Feature extraction runs once per object; all thresholds reuse the same cached points.
''')
code('''
fit = run_phase('fit')
for candidate in fit['candidates']:
    print(candidate['name'], candidate['thresholds'])
print('Eligible action slots:', fit['fitting']['eligible_actions'])
export_evidence()
''')
md('''
## 9. Select on 200 different training objects and lock
Choose the highest 18-action mIoU candidate that strictly improves mIoU AND lowers background-point FPR versus baseline on this subset. The global comparator is eligible too. If none qualifies, baseline wins and the study stops. Do not change thresholds after viewing these scores.
''')
code('''
selection = run_phase('selection')
print('Locked winner:', selection['winner'])
if selection['winner']['name'] == 'baseline':
    print('No joint gain on selection. Stop here; do not retune from confirmation.')
elif selection['winner']['name'] == 'fit_global':
    print('Global comparator won. This is not evidence of an action-specific advantage.')
export_evidence()
''')
md('''
## 10. Locked confirmation on 300 different training objects
The exact selected vector, fitting record, selection record, software and data identities must match. Only baseline and the winner determine the primary conclusion. The fit-only global comparator is secondary and cannot replace the winner after viewing results.

Report 2,000 paired whole-object bootstrap intervals. The joint criterion requires the entire mIoU-change interval above zero and the entire background-FPR-change interval below zero. An uncertain or negative outcome remains a result. Some actions have only a few positive objects: inspect support and avoid strong per-action generalization claims.
''')
code('''
lock = json.loads((RESULTS/'selection/run.json').read_text())
if lock['winner']['name'] == 'baseline':
    print('Baseline locked: confirmation is intentionally skipped.')
else:
    confirmation = run_phase('confirmation')
    for row in confirmation['results']:
        print(row['name'], 'mIoU18:', round(100*row['miou_18'],3), '%;',
              'background FPR:', round(100*row['background_point_fpr'],3), '%;',
              'foreground recall:', round(100*row['any_foreground_recall'],3), '%')
    print('Paired 95% intervals (fractions, multiply by 100 for percentage points):', confirmation['paired_95_intervals'])
    print('Joint interval criterion met:', confirmation['joint_interval_criterion_met'])
export_evidence()
''')
md('''
## 11. Download evidence and share with your analysis partner
Run this cell at any time after the export function is defined, including after an experiment error. Share the evidence ZIP and this notebook with outputs. The evidence contains logs, readable code, input/source hashes, label audits, cached predictions, candidate scores, locks and confirmation uncertainty. It omits model weights and input data.

These development scores are not directly comparable with E19/E20 validation mIoU because the object populations differ. Even successful training-only confirmation does not establish improved unseen-object performance. Freeze the settings before any later validation. Existing official validation has already been examined and remains exploratory; no validation sweep is authorized by this notebook.
''')
code('export_evidence()')

for i, cell in enumerate(cells):
    cell['id'] = f'e21-{i:03}'
notebook = dict(nbformat=4, nbformat_minor=5, cells=cells,
                metadata={'kernelspec': {'name': 'python3', 'display_name': 'Python 3', 'language': 'python'},
                          'language_info': {'name': 'python'}, 'accelerator': 'GPU',
                          'colab': {'name': 'T14_E21_Action_Thresholds_T4.ipynb', 'provenance': []}})
target = OUT/'T14_E21_Action_Thresholds_T4.ipynb'
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n')
print(target, 'cells:', len(cells))
