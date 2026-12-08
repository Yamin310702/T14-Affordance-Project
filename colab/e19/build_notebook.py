"""Build the readable, standalone E19 T4 notebook from reviewed local helpers."""
from pathlib import Path
import ast
import hashlib
import json
import textwrap

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
OUT = ROOT/'output/colab'
PIN = '1a34447e9f20ade796f180f24b0559ffcd76b2fe'
cells = []
def md(s):
    cells.append({'cell_type': 'markdown', 'metadata': {}, 'source': textwrap.dedent(s).strip().splitlines(keepends=True)})
def code(s):
    s = textwrap.dedent(s).strip()+'\n'
    if not s.startswith('%%writefile'):
        ast.parse(s)
    cells.append({'cell_type': 'code', 'metadata': {}, 'source': s.splitlines(keepends=True), 'execution_count': None, 'outputs': []})
def helper(name):
    # Plain text, visible to the reader. No encoded/compressed code payload.
    s = (HERE/name).read_text()
    if name.endswith('.py'): ast.parse(s)
    cells.append({'cell_type': 'code', 'metadata': {}, 'source': (f'%%writefile /content/T14-e19-tools/{name}\n'+s).splitlines(keepends=True), 'execution_count': None, 'outputs': []})

md('''
# T14 · E19: three prompt strategies on frozen OpenAD

**Research question:** how do fixed descriptive prompts and probability-map averaging affect localization and false alarms relative to label-aligned names?

| Condition | Query / decision |
| --- | --- |
| A | Canonical names such as `grasp`, `pourable`, `press`; fixed `none`. |
| B | The first prewritten paraphrase for every action; fixed `none`. |
| C | Average the three complete paraphrase probability maps, including `none`, then take argmax. |

We freeze model weights, checkpoint, prompts, class order, and preprocessing. Each object has one shared geometry-feature extraction for A/B/C. We do not average embeddings or predicted masks, train a model, or tune thresholds.

**Use:** select **Runtime → Change runtime type → T4 GPU** before starting. Run one cell at a time. This notebook uses `/content` and does not mount Drive. Upload the smaller **T14-E19-assets.zip** (253 MB) through Colab's Files panel, or reuse the already extracted `/content/T14-work-backup` folder. The original larger backup ZIP is also accepted. A shared notebook does not share a runtime or local files.

**Scope:** this is E19, separate from the historical E01–E18 notebook. The primary outcome is **18-action mIoU**, excluding `none`; it is not directly the older 19-class metric. The partial-trained checkpoint is used for both partial views and the full-shape control. Only the two validation datasets and this checkpoint are required.

**Team roles:** runner executes and preserves evidence; analysis partner checks matched inputs, uncertainty, per-action gains/regressions, and false alarms. This notebook uses **E19 label-audit v2**, which handles contradictory partial/full annotations explicitly without dropping objects from localization. Existing local smoke checks are not full validation results. The assistant has not run a Colab T4 experiment.
''')
md('''
## 1. Set paths and start a new run
Run this cell once per intended run. It creates a timestamped results directory; rerunning it starts a different run. Keep the printed path. Existing E01–E18 files and Mac results are untouched.

If the old Python 3.10 environment still exists, setup reuses it. After a Colab reset, rebuild setup and upload the input ZIP again if needed. Save exports before disconnecting because `/content` is temporary.
''')
code('''
from pathlib import Path
import datetime, hashlib, json, os, platform, subprocess, sys, time, urllib.request, zipfile

PREFIX = Path('/content/t14-miniforge')
CONDA = PREFIX/'bin/conda'
ENV_PYTHON = PREFIX/'envs/t14-openad/bin/python'
TOOLS = Path('/content/T14-e19-tools')
PROJECT = Path('/content/T14-e19-source')
ASSET_SOURCE = Path('/content/T14-work-backup')
BACKUP_ZIP = Path('/content/T14-work-backup.zip')
RUN_ROOT = Path('/content')/('T14-E19-'+datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S'))
RUN_ROOT.mkdir(exist_ok=False)
TOOLS.mkdir(exist_ok=True)
LOGS = RUN_ROOT/'logs'
LOGS.mkdir()
SOURCE_COMMIT = '1a34447e9f20ade796f180f24b0559ffcd76b2fe'

def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(8*1024*1024), b''):
            digest.update(chunk)
    return digest.hexdigest()

def run_logged(command, name):
    env = os.environ.copy()
    env.update(PYTHONUNBUFFERED='1', OMP_NUM_THREADS='4', MKL_NUM_THREADS='4')
    command = list(map(str, command))
    logfile = LOGS/(name+'.log')
    # Preserve previous attempts if this setup/check cell is rerun.
    with logfile.open('a') as log:
        log.write('\nCOMMAND: '+repr(command)+'\n')
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, bufsize=1) as process:
            for line in process.stdout:
                print(line, end='', flush=True)
                log.write(line)
                log.flush()
            rc = process.wait()
    if rc:
        raise RuntimeError(f'{name} failed with exit code {rc}. Read the full traceback above or {logfile}.')

print('Run folder:', RUN_ROOT)
print('Input folder:', ASSET_SOURCE)
print('Experiment Python:', ENV_PYTHON)
print('The notebook kernel remains separate:', sys.executable)
'''.replace("log.write('\nCOMMAND: '+repr(command)+'\n')", "log.write('\\nCOMMAND: '+repr(command)+'\\n')"))
md('''
## 2. Confirm the T4 and install isolated Python 3.10
Stop if a T4 is not available. This cell does not bypass Colab usage limits. No kernel restart or modification of the notebook kernel's `sys.path` is needed.
''')
code('''
run_logged(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], 'gpu_inventory')
gpu_info = subprocess.check_output(['nvidia-smi', '--query-gpu=name', '--format=csv,noheader'], text=True)
if 'T4' not in gpu_info:
    raise RuntimeError('Select a T4 GPU runtime before continuing.')
(RUN_ROOT/'gpu_inventory.txt').write_text(subprocess.check_output(['nvidia-smi'], text=True))
if not CONDA.is_file():
    installer = Path('/content/T14-Miniforge.sh')
    url = 'https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-'+platform.machine()+'.sh'
    urllib.request.urlretrieve(url, installer)
    run_logged(['bash', installer, '-b', '-p', PREFIX], 'install_miniforge')
if not ENV_PYTHON.is_file():
    run_logged([CONDA, 'create', '-y', '-n', 't14-openad', '--override-channels', '-c', 'conda-forge', 'python=3.10', 'pip'], 'create_environment')
run_logged([ENV_PYTHON, '-c', 'import sys; assert sys.version_info[:2]==(3,10); print(sys.executable); print(sys.version)'], 'check_python')
''')
md('''
## 3. Install and validate dependencies
We use PyTorch 2.5.1 / CUDA 12.1 and torchvision 0.20.1, plus a pinned OpenAI CLIP source commit. E19 directly uses the archived OpenAD modules and does not need the Gorilla configuration package or Espresso components.

A successful validation executes a real CUDA calculation and prints the T4 name. A `pynvml` deprecation warning alone is not a failed check. Do not mock NVIDIA libraries or allow CPU fallback for the GPU runs.
''')
code('''
run_logged([ENV_PYTHON, '-m', 'pip', 'install', 'torch==2.5.1', 'torchvision==0.20.1', '--index-url', 'https://download.pytorch.org/whl/cu121'], 'install_torch')
run_logged([ENV_PYTHON, '-m', 'pip', 'install', 'numpy<2', 'ftfy', 'regex', 'tqdm', 'pillow', 'setuptools<81'], 'install_support')
run_logged([ENV_PYTHON, '-m', 'pip', 'install', 'git+https://github.com/openai/CLIP.git@d05afc436d78f1c48dc0dbf8e5980a9d471f35f6'], 'install_clip')
validation = """
import sys, torch, torchvision, numpy, clip
assert torch.cuda.is_available(), 'CUDA unavailable; stop.'
assert 'T4' in torch.cuda.get_device_name(0), 'T4 required.'
x = torch.ones(16, 16, device='cuda')
y = x @ x
assert float(y[0,0]) == 16
print('Python:', sys.executable)
print('PyTorch:', torch.__version__)
print('GPU:', torch.cuda.get_device_name(0))
print('Real T4 CUDA and imports OK')
"""
run_logged([ENV_PYTHON, '-c', validation], 'validate_real_t4')
(RUN_ROOT/'pip-freeze.txt').write_text(subprocess.check_output([str(ENV_PYTHON), '-m', 'pip', 'freeze'], text=True))
(RUN_ROOT/'environment.yml').write_text(subprocess.check_output([str(CONDA), 'env', 'export', '-n', 't14-openad', '--no-builds'], text=True))
''')
md('''
## 4. Write the readable experiment files
These cells show all helper code in plain text. Run each `%%writefile` cell in order; it saves exactly the visible text to `/content/T14-e19-tools/`. No encoded strings are used.

The CUDA adaptation preserves the original E19 metric, prompts, sampling/grouping, and full-shape definition of annotation-negative objects. It adds explicit T4 checks, float32 CLIP, disabled TF32, CUDA seed handling, and GPU metadata. Seeded CPU and GPU outputs are not guaranteed to be bitwise identical. [PyTorch numerical accuracy](https://docs.pytorch.org/docs/stable/notes/numerical_accuracy.html)
''')
for filename in ['e19_geometry.py', 'audit_labels.py', 'run_e19_cuda.py', 'verify_forward.py', 'test_e19_cuda.py', 'test_audit_labels.py', 'summarize.py', 'prompts.json', 'assets_expected.json']:
    helper(filename)
md('''
## 5. Obtain pinned model source and stage it separately
The notebook checks out the project commit that contains the archived adapted OpenAD code. It stages a separate model copy and records the float32 CLIP patch and source hashes. It does not apply old Mac patches to a different live upstream checkout.

This only downloads code. The large datasets and checkpoints come from your backup ZIP. Internet access is also needed for CLIP's initial model-weight download during the forward check.
''')
code('''
import difflib, shutil
if not PROJECT.exists():
    run_logged(['git', 'clone', '--no-checkout', 'https://github.com/Yamin310702/T14-Affordance-Project.git', PROJECT], 'clone_project')
    run_logged(['git', '-C', PROJECT, 'checkout', '--detach', SOURCE_COMMIT], 'checkout_source')
actual = subprocess.check_output(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], text=True).strip()
if actual != SOURCE_COMMIT:
    raise RuntimeError('The source checkout has a different commit. Use a separate clean folder; do not reset someone else\'s work.')
if subprocess.check_output(['git', '-C', str(PROJECT), 'status', '--porcelain', '--untracked-files=no'], text=True).strip():
    raise RuntimeError('Tracked source files were modified. Inspect them before continuing.')
OPENAD = RUN_ROOT/'OpenAD'
archive = PROJECT/'research_archive/2026-10-05/code/openad'
if OPENAD.exists():
    raise FileExistsError('Source already staged in this run. Continue to the next cell instead of staging again.')
shutil.copytree(archive, OPENAD)
diffs = []
for name in ['openad_pn2.py', 'openad_dgcnn.py']:
    model_file = OPENAD/'models'/name
    before = model_file.read_text()
    target = 'self.clip_model, _ = clip.load("ViT-B/32", device=self.device)'
    if before.count(target) != 1:
        raise ValueError('Unexpected archived CLIP construction; inspect before modifying.')
    after = before.replace(target, target+'\\n        self.clip_model.float()  # Explicit float32 policy for E19 CUDA')
    model_file.write_text(after)
    diffs.extend(difflib.unified_diff(before.splitlines(True), after.splitlines(True), fromfile='archive/models/'+name, tofile='staged/models/'+name))
(RUN_ROOT/'openad_float32.patch').write_text(''.join(diffs))
(RUN_ROOT/'code').mkdir()
for file in TOOLS.iterdir():
    if file.is_file():
        shutil.copy2(file, RUN_ROOT/'code'/file.name)
manifest = {
    'project_commit': actual,
    'openad_upstream_commit': (archive/'commit.txt').read_text().strip(),
    'archived_files': {str(p.relative_to(archive)): sha256(p) for p in archive.rglob('*') if p.is_file()},
    'staged_files': {str(p.relative_to(OPENAD)): sha256(p) for p in OPENAD.rglob('*') if p.is_file()},
    'helper_files': {p.name: sha256(p) for p in TOOLS.iterdir() if p.is_file()},
    'precision': 'float32 CLIP and point features; no autocast or TF32',
    'claim_scope': 'exploratory reused validation; no T4 result claimed before execution'
}
(RUN_ROOT/'staging_manifest.json').write_text(json.dumps(manifest, indent=2))
print('Staged OpenAD:', OPENAD)
'''.replace("raise RuntimeError('The source checkout has a different commit. Use a separate clean folder; do not reset someone else's work.')", 'raise RuntimeError("The source checkout has a different commit. Use a separate clean folder; do not reset existing work.")'))
md('''
## 6. Wait for the local backup upload and verify inputs
Upload **T14-E19-assets.zip** (253 MB) through the Files panel to `/content`. This contains only the three inputs E19 requires. The original `T14-work-backup.zip` is also accepted. If it is already extracted, the notebook reuses those files. Otherwise this cell waits for upload completion, verifies the ZIP checksum, and extracts only E19's three required files. It does not need the training dataset or full-model checkpoint.

Keep the tab open during a large upload. Do not repeatedly restart it. The cell displays progress every 15 seconds, stops if the upload stalls for five minutes, and waits up to one hour overall. Every extracted input must then match the recorded Mac SHA-256 hash before use. No Drive authorization is required.
''')
code('''
expected = json.loads((TOOLS/'assets_expected.json').read_text())
missing = [relative for relative in expected if not (ASSET_SOURCE/relative).is_file()]
if missing:
    zip_identities = {
        'T14-E19-assets.zip': (253000388, '11dd09aebd34d202288dcc5e130d1a13d22a4d7938704c6d11932a235b0454d1'),
        'T14-work-backup.zip': (1642015117, 'e852c4645849c662ecba3c535f66aca81ab29d6abcbde51ca06ffe85b896be6c')
    }
    candidates = [Path('/content')/name for name in zip_identities]
    deadline = time.monotonic()+3600
    previous = None
    changed_at = time.monotonic()
    while True:
        BACKUP_ZIP = next((path for path in candidates if path.is_file()), candidates[0])
        total_bytes, expected_hash = zip_identities[BACKUP_ZIP.name]
        size = BACKUP_ZIP.stat().st_size if BACKUP_ZIP.is_file() else 0
        print(f'{BACKUP_ZIP.name}: {size:,} / {total_bytes:,} bytes ({100*size/total_bytes:.1f}%)', flush=True)
        if size > total_bytes:
            raise RuntimeError('Wrong ZIP size. Use the supplied E19-assets or original work-backup ZIP.')
        if size == total_bytes and zipfile.is_zipfile(BACKUP_ZIP):
            break
        current = (BACKUP_ZIP.name, size)
        if current != previous:
            previous = current
            changed_at = time.monotonic()
        if time.monotonic()-changed_at >= 300:
            raise RuntimeError('Upload has not progressed for 5 minutes. Check the Files panel. If stalled, cancel and re-upload the small E19 ZIP; do not restart the runtime. Then rerun this cell.')
        if time.monotonic() >= deadline:
            raise TimeoutError('Upload did not finish. Check the Files panel and rerun this cell to wait again.')
        time.sleep(15)
    if sha256(BACKUP_ZIP) != expected_hash:
        raise RuntimeError('ZIP checksum mismatch. Re-upload the original archive.')
    with zipfile.ZipFile(BACKUP_ZIP) as bundle:
        for relative in missing:
            print('Extracting:', relative, flush=True)
            bundle.extract('T14-work-backup/'+relative, '/content')
verified = {}
for relative, identity in expected.items():
    path = ASSET_SOURCE/relative
    if path.stat().st_size != identity['bytes'] or sha256(path) != identity['sha256']:
        raise RuntimeError('Input hash mismatch: '+relative)
    verified[relative] = dict(identity, source=str(path))
    target = OPENAD/relative
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink():
        if target.resolve() != path.resolve():
            raise RuntimeError('Existing asset link points somewhere else: '+str(target))
    elif target.exists():
        if sha256(target) != identity['sha256']:
            raise RuntimeError('Staged asset mismatch: '+str(target))
    else:
        target.symlink_to(path)
    print('Verified:', relative)
(RUN_ROOT/'asset_verification.json').write_text(json.dumps(verified, indent=2))
CHECKPOINT = OPENAD/'checkpoints/best_model_openad_pn2_partial.t7'
print('All E19 assets verified. The same partial-trained checkpoint is used for both splits.')
''')
md('''
## 7. Check the numerical rules and native forward
The unit checks verify probability averaging, class alignment, pooled IoU, the `none` competitor, and paired resampling. The second check compares canonical probabilities and labels against native OpenAD on one real partial-view object using the same sampling seed.

Continue only if both checks pass. Neither is the full experiment. The forward check may download CLIP weights on its first call. All errors are saved in this run's `logs/` folder.
''')
code('''
run_logged([ENV_PYTHON, '-m', 'unittest', 'discover', '-s', TOOLS, '-p', 'test_*.py', '-v'], 'numerical_contracts')
run_logged([ENV_PYTHON, TOOLS/'verify_forward.py', '--repo', OPENAD, '--checkpoint', CHECKPOINT,
            '--prompts', TOOLS/'prompts.json', '--device', 'cuda', '--output', RUN_ROOT/'native_forward_check.json'], 'native_forward_check')
''')
md('''
## 8. Define the experiment launcher and evidence export
The launcher explicitly requests CUDA and checks `run.json`, not just whether the process exited. Completed tasks in this same workspace can be skipped if their runner, prompt, checkpoint and smoke/full settings still match. Existing failed or incomplete task folders are never overwritten; preserve their evidence and begin a new run for a clean retry.

The export includes the visible code, prompts, source hashes/patch, environment, logs, output counts, tables and uncertainty intervals. It excludes large inputs and duplicate OpenAD source. You may call `export_evidence()` after a failure once this cell has run.
''')
code('''
RESULTS = RUN_ROOT/'results'
RESULTS.mkdir(exist_ok=True)

def run_e19(task, split, max_shapes=0, bootstrap=2000):
    destination = RESULTS/task
    if destination.exists():
        record = destination/'run.json'
        saved = json.loads(record.read_text()) if record.is_file() else {}
        same = (saved.get('status') == 'complete' and saved.get('split') == split
                and saved.get('device') == 'cuda' and saved.get('max_shapes') == max_shapes
                and saved.get('bootstrap_resamples') == bootstrap
                and saved.get('prompts_sha256') == sha256(TOOLS/'prompts.json')
                and saved.get('checkpoint_sha256') == sha256(CHECKPOINT)
                and saved.get('runner_sha256') == sha256(TOOLS/'run_e19_cuda.py')
                and saved.get('geometry_helper_sha256') == sha256(TOOLS/'e19_geometry.py')
                and saved.get('label_audit_sha256') == sha256(TOOLS/'audit_labels.py')
                and saved.get('protocol_version') == 'E19_label_audit_v2')
        if same:
            print('Already complete with matching settings:', task)
            return
        raise RuntimeError('Task output already exists and is not a matching complete run. Export it; use a new run folder for retry: '+str(destination))
    run_logged([ENV_PYTHON, TOOLS/'run_e19_cuda.py', '--repo', OPENAD, '--checkpoint', CHECKPOINT,
                '--prompts', TOOLS/'prompts.json', '--split', split, '--device', 'cuda',
                '--max-shapes', str(max_shapes), '--bootstrap', str(bootstrap), '--output-dir', destination], task)
    result = json.loads((destination/'run.json').read_text())
    if result['status'] != 'complete':
        raise RuntimeError('Task did not complete: '+task)
    print('Complete:', task, '| shapes:', result['shape_count'], '| views:', result['view_count'])

def export_evidence():
    from google.colab import files
    snapshot = RUN_ROOT.name+'-evidence-'+datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S')+'.zip'
    output = Path('/content')/snapshot
    with zipfile.ZipFile(output, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as bundle:
        for path in RUN_ROOT.rglob('*'):
            if not path.is_file():
                continue
            relative = path.relative_to(RUN_ROOT)
            if relative.parts[0] == 'OpenAD' or '__pycache__' in relative.parts:
                continue
            bundle.write(path, str(relative))
    print('Evidence ZIP:', output)
    files.download(str(output))
    return output
''')
md('''
## 9. Run the three-object smoke checks
Run partial views first, then full shapes of the same three objects. These use 200 bootstrap draws to test the pipeline quickly. They cover too few action classes to support an 18-action result or improvement claim.

If these fail, stop here, preserve the full traceback, and export evidence. Do not silently reduce points, change prompts, or switch precision to make a run finish.
''')
code("run_e19('smoke_partial', 'partial', max_shapes=3, bootstrap=200)")
code("run_e19('smoke_full', 'full', max_shapes=3, bootstrap=200)\nrun_logged([ENV_PYTHON, TOOLS/'summarize.py', '--workspace', RUN_ROOT], 'smoke_summary')\nexport_evidence()")
md('''
## 10. Run the complete partial-view experiment
This is the primary study: all eligible validation objects and their partial views, 2,000 paired object-bootstrap draws, and all three conditions. There is no smoke limit. Progress is printed after the first object and every 25 objects.

The run can take substantially longer than a smoke check; no runtime estimate is claimed before measuring it. Do not interrupt a progressing task. The runner writes final count arrays at completion, so an interrupted task cannot resume from its last object. Export a completed partial result before starting the full-shape control.
''')
code("run_e19('partial', 'partial')\nrun_logged([ENV_PYTHON, TOOLS/'summarize.py', '--workspace', RUN_ROOT], 'partial_summary')\nexport_evidence()")
md('''
## 11. Run the full-shape control
Use the same partial-trained checkpoint, frozen prompts, and matching object IDs. This tests these prompt strategies with full-shape inputs; it is not a comparison of independently optimized full/partial checkpoints and does not isolate occlusion as a causal factor.
''')
code("run_e19('full', 'full')\nrun_logged([ENV_PYTHON, TOOLS/'summarize.py', '--workspace', RUN_ROOT], 'full_summary')\nexport_evidence()")
md('''
## 12. Read the final comparison and save the handoff
Primary comparison: **C minus A** in 18-action mIoU; secondary comparison: B minus A. Intervals are paired object-bootstrap 95% intervals, expressed in percentage points in the summary CSVs. Objects are resampled with all their views; we do not bootstrap individual points or average per-view IoUs.

For each action, inspect false-positive point fractions and the share of annotation-negative objects with any predicted action point. Positive alarm deltas mean more false alarms. An object's action is eligible for the negative-object test only when absent from all stored full-shape labels and not contradicted by any partial-view positive. The v2 audit marks contradictory pairs unknown and excludes only those pairs from alarm denominators, identically for all prompt conditions and both splits. Every object and label remains in localization evaluation. This is a disclosed annotation-eligibility amendment following the failed original full run; inspect `label_audit.json` and `annotation_conflicts.csv`. An annotation-negative label does not establish physical impossibility.

Read `results/<task>/per_action_summary.csv`, `negative_object_action.csv`, and `run.json` alongside `summary/miou_contrasts.csv` and `summary/negative_alarm_contrasts.csv`. Check object counts, defined-action counts and matching hashes/manifests. A confidence interval crossing zero leaves the direction uncertain. A mIoU gain alone does not demonstrate fewer false alarms. Per-action intervals are exploratory and not adjusted for multiple comparisons.

**Claim limits:** validation data were examined in earlier studies. Results are exploratory reused-validation evidence, not new held-out confirmation. Keep null results and regressions. Do not tune prompts after seeing scores and retain the same experiment identity. The current runner exports counts and tables, not raw point-level probability maps, AUC, or qualitative point-cloud figures; none are claimed.

**Handoff:** send the saved notebook with outputs, the latest evidence ZIP, run date, completed/failed task IDs, GPU name, and any protocol deviations. Save the evidence outside `/content` before disconnecting.
''')
code("run_logged([ENV_PYTHON, TOOLS/'summarize.py', '--workspace', RUN_ROOT], 'final_summary')\nexport_evidence()")

notebook = {'cells': cells, 'metadata': {'colab': {'name': 'T14_E19_Prompt_Strategies_T4.ipynb', 'provenance': []}, 'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'}, 'language_info': {'name': 'python'}, 'accelerator': 'GPU', 't14_source_commit': PIN}, 'nbformat': 4, 'nbformat_minor': 5}
for index,c in enumerate(cells):
    c['id'] = f'e19-{index:03}'
    s = ''.join(c['source'])
    if c['cell_type'] == 'code' and s.startswith('%%writefile'):
        path, body = s.split('\n', 1)
        if path.endswith('.py'): ast.parse(body)
        elif path.endswith('.json'): json.loads(body)
OUT.mkdir(parents=True, exist_ok=True)
target = OUT/'T14_E19_Prompt_Strategies_T4.ipynb'
target.write_text(json.dumps(notebook, ensure_ascii=False, indent=1)+'\n')
print(target, '| cells:', len(cells), '| bytes:', target.stat().st_size)
