"""Build a self-contained Colab notebook with the audited replay utilities embedded."""
import ast,base64,json,zlib
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
HELPERS=['prepare.py','openad_rerun.py','launch.py','sitecustomize.py','check_assets.py','warm_cache.py','report.py','assets_expected.json','README.md','LOCAL_VERIFICATION.json']
payload={n:(HERE/n).read_text() for n in HELPERS}
encoded=base64.b64encode(zlib.compress(json.dumps(payload).encode())).decode()
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':s.splitlines(keepends=True)})
def code(s):
 ast.parse(s)
 cells.append({'cell_type':'code','execution_count':None,'metadata':{},'outputs':[],'source':s.splitlines(keepends=True)})

md('''# T14: reproduce E01–E18 on a Colab T4
This notebook is for rerunning the Mac experiments and diagnosing portability/errors, **not E19**.

1. Select **Runtime → Change runtime type → T4 GPU** before running cells. Reconnecting may replace local files.
2. Run setup and OpenAD smoke checks first. Later cells run full experiments, not shortened samples.
3. Supply the same Mac data/checkpoint files in the asset step. They are not in GitHub.
4. Stop on the first error. Full stdout/stderr is saved to a log and displayed; no NVML mock or automatic CPU fallback is used.

**Fidelity limits:** E04 is a CUDA analogue of an MPS-only check. E02 reproduces the identified Vase case; exact records of other selected failures are incomplete. E01's historical source provenance is incomplete, so the baseline adapter is not a promise of exact historical numbers. The Colab software stack differs from the Mac's. A numeric difference alone is not proof of a bug.

CUDA inference and package installation have not been executed by the assistant in your remote runtime. The helper code passed six local utility tests and the known CPU sample check. See the embedded README for the full audit.
''')
md('## 1. Confirm that a real T4 is attached')
code('''import subprocess

smi = subprocess.run(['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'], capture_output=True, text=True)
print(smi.stdout)
print(smi.stderr)
if smi.returncode != 0 or 'T4' not in smi.stdout:
    raise RuntimeError('A T4 is not visible. Select T4 GPU in Runtime settings and reconnect before proceeding.')
print('T4 hardware check passed. Conda/PyTorch CUDA will be checked separately.')
''')
md('## 2. Create a fresh workspace and unpack the embedded tools\nKeep the printed workspace path. Failed runs are preserved; use a new workspace for a clean retry.')
code('''from pathlib import Path
import base64, datetime, json, subprocess, sys, zlib

WORKSPACE = Path('/content') / ('T14-t4-' + datetime.datetime.now(datetime.timezone.utc).strftime('%Y%m%d-%H%M%S'))
TOOLS = Path('/content/T14-replay-tools')
TOOLS.mkdir(exist_ok=True)
PAYLOAD = json.loads(zlib.decompress(base64.b64decode('''+repr(encoded)+''')))
for name, contents in PAYLOAD.items():
    (TOOLS / name).write_text(contents)

PROJECT = Path('/content/T14-replay-source')
PROJECT_REF = '1a34447e9f20ade796f180f24b0559ffcd76b2fe'
if not PROJECT.exists():
    subprocess.run(['git', 'clone', 'https://github.com/Yamin310702/T14-Affordance-Project.git', str(PROJECT)], check=True)
    subprocess.run(['git', '-C', str(PROJECT), 'checkout', '--detach', PROJECT_REF], check=True)
actual_ref = subprocess.check_output(['git', '-C', str(PROJECT), 'rev-parse', 'HEAD'], text=True).strip()
if actual_ref != PROJECT_REF:
    raise RuntimeError('The source folder has another commit. Choose a new PROJECT folder; do not overwrite local work.')

# Display the complete child-process error and retain it before raising.
def run_logged(command, name, extra_env=None):
    import os
    logs = Path('/content/T14-replay-setup-logs')
    logs.mkdir(exist_ok=True)
    env = os.environ.copy()
    if extra_env:
        env.update(extra_env)
    command = list(map(str, command))
    with (logs / (name + '.log')).open('w') as log:
        log.write('COMMAND: ' + repr(command) + '\\n')
        proc = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
        for line in proc.stdout:
            print(line, end='', flush=True)
            log.write(line)
            log.flush()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f'{name} failed with exit code {rc}. Full error: {logs / (name + ".log")}')

print('Fresh workspace:', WORKSPACE)
print('Source commit:', actual_ref)
print((TOOLS / 'README.md').read_text())
''')
md('## 3. Create the Python 3.10 replay environment\nUse this separate environment even if the notebook kernel is Python 3.13. No `conda init`, shell activation or guessed `conda.sh` path is needed.')
code('''import platform, urllib.request

PREFIX = Path('/content/t14-miniforge')
CONDA = PREFIX / 'bin/conda'
if not CONDA.is_file():
    installer = Path('/content/T14-Miniforge.sh')
    url = 'https://github.com/conda-forge/miniforge/releases/latest/download/' + f'Miniforge3-Linux-{platform.machine()}.sh'
    urllib.request.urlretrieve(url, installer)
    run_logged(['bash', installer, '-b', '-p', PREFIX], 'install_miniforge')
probe = subprocess.run([str(CONDA), 'run', '-n', 't14-replay', 'python', '--version'], capture_output=True)
if probe.returncode != 0:
    run_logged([CONDA, 'create', '-y', '-n', 't14-replay', '--override-channels', '-c', 'conda-forge', 'python=3.10', 'pip'], 'create_replay_env')
ENV_PYTHON = PREFIX / 'envs/t14-replay/bin/python'
run_logged([ENV_PYTHON, '--version'], 'replay_python')
''')
md('## 4. Install packages\nThis uses the matched PyTorch 2.5.1 / torchvision 0.20.1 CUDA 12.1 pair. Supporting packages are pinned where API compatibility matters. This is a Colab compatibility environment, not an exact clone of the Mac software versions; all installed versions are recorded.')
code('''run_logged([ENV_PYTHON, '-m', 'pip', 'install', 'torch==2.5.1', 'torchvision==0.20.1', '--index-url', 'https://download.pytorch.org/whl/cu121'], 'install_torch')
run_logged([ENV_PYTHON, '-m', 'pip', 'install', 'numpy<2', 'opencv-python-headless==4.11.0.86', 'h5py', 'scikit-learn', 'scipy', 'matplotlib', 'tqdm', 'tensorboardX', 'transforms3d', 'gorilla-core', 'six', 'ftfy', 'regex', 'yacs', 'safetensors', 'setuptools<81', 'open_clip_torch==3.3.0', 'timm==1.0.30', 'einops==0.8.2', 'transformers==4.44.2', 'huggingface_hub>=0.26,<1'], 'install_supporting_packages')
run_logged([ENV_PYTHON, '-m', 'pip', 'install', 'git+https://github.com/openai/CLIP.git'], 'install_openai_clip')
''')
md('## 5. Verify real CUDA, GPU computation and Gorilla imports\nThis checks the actual NVIDIA library. Do not fake NVML initialization. If it fails, inspect the complete log before installing anything else.')
code('''validation = """
import json,sys,torch,torchvision,numpy,h5py,sklearn
import clip,tensorboardX,transforms3d,open_clip,transformers,six
from gorilla.config import Config
assert torch.cuda.is_available(), 'PyTorch CUDA unavailable; CPU fallback refused.'
assert 'T4' in torch.cuda.get_device_name(0), 'Expected a T4.'
x=torch.ones(16,16,device='cuda')
y=x@x
torch.cuda.synchronize()
assert float(y[0,0])==16
print(json.dumps({'python':sys.version,'executable':sys.executable,'torch':torch.__version__,'torchvision':torchvision.__version__,'cuda_build':torch.version.cuda,'gpu':torch.cuda.get_device_name(0),'capability':torch.cuda.get_device_capability(0),'bf16_supported':torch.cuda.is_bf16_supported(),'status':'pass'},indent=2))
"""
run_logged([ENV_PYTHON, '-c', validation], 'cuda_import_validation')
freeze = subprocess.check_output([str(ENV_PYTHON), '-m', 'pip', 'freeze'], text=True)
Path('/content/T14-replay-setup-logs/pip-freeze.txt').write_text(freeze)
print('Real T4 CUDA and imports verified.')
''')
md('''## 6. Stage the CUDA copies, then attach the SAME Mac assets
Run this cell once for the fresh workspace. It creates the replay source and saves every adaptation as a patch. It does not edit the source Git checkout or Mac archive.
''')
code('''run_logged([ENV_PYTHON, TOOLS / 'prepare.py', '--project', PROJECT, '--workspace', WORKSPACE], 'stage_cuda_sources')
paths = json.loads((WORKSPACE / 'paths.json').read_text())
OPENAD = Path(paths['openad'])
PILOT = Path(paths['pilot'])
''')
md('''## 7. Mount Drive and choose the asset folder
Upload these existing files from your Mac to `MyDrive/T14-assets/` before continuing. They are absent from GitHub.

```
T14-assets/data/partial_view_val_data.pkl
T14-assets/data/full_shape_val_data.pkl
T14-assets/data/partial_view_train_data.pkl
T14-assets/checkpoints/best_model_openad_pn2_partial.t7
T14-assets/checkpoints/best_model_openad_pn2_estimation.t7
```

The training pickle is needed for E15/E16. Use trusted original files: pickle/checkpoint loading can execute code. This cell requests normal Google Drive authorization. Change `ASSET_SOURCE` if your folder has another name.
''')
code('''from google.colab import drive
import shutil

drive.mount('/content/drive')
ASSET_SOURCE = Path('/content/drive/MyDrive/T14-assets')
expected = json.loads((TOOLS / 'assets_expected.json').read_text())
missing = [rel for rel in expected if not (ASSET_SOURCE / rel).is_file()]
if missing:
    raise FileNotFoundError('Missing asset files: ' + ', '.join(missing))
for rel in expected:
    dest = OPENAD / rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    if not dest.exists():
        print('Copying:', rel, flush=True)
        shutil.copy2(ASSET_SOURCE / rel, dest)
run_logged([ENV_PYTHON, TOOLS / 'check_assets.py', '--repo', OPENAD, '--output', WORKSPACE / 'asset_verification.json'], 'verify_asset_hashes')
print('Dataset and checkpoint identities match the Mac files.')
''')
md('## 8. OpenAD single-object checks first\nE02 replays the identified Vase case, E03 remains CPU, and E04 is explicitly a CUDA analogue. Do not call it an MPS run.')
code('''def replay(only):
    run_logged([ENV_PYTHON, TOOLS / 'launch.py', '--workspace', WORKSPACE, '--only', only], 'tasks_' + only.replace(',', '_'))

replay('E02_sample452,E03_cpu_sample452,E04_cuda_analogue')
''')
md('## 9. Full OpenAD E01 and E05\nThese run the complete datasets at the historical batch sizes. There is no automatic batch reduction on OOM. E01 is an audited adaptation because its original code provenance is incomplete. Save logs before a retry.')
code("replay('E01_partial,E01_full,E05')\n")
md('## 10. E17 full partial-view and full-shape vocabulary comparisons')
code("replay('E17_partial,E17_full')\n")
md('## 11. E18 full fixed-prompt transfer\nOriginal exclusions and query conditions are preserved. This is historical E18, not the E19 three-strategy proposal.')
code("replay('E18')\n")
md('## 12. Download the four PINNED Espresso component snapshots\nThis may download several GB. The manifest records the same HF revisions preserved by E07. Later experiments use this dedicated cache offline.')
code("run_logged([ENV_PYTHON, TOOLS / 'warm_cache.py', '--workspace', WORKSPACE], 'warm_pinned_hf_cache')\n")
md('## 13. Espresso E06 synthetic CUDA smoke check\nRandom weights and synthetic text: this is an engineering check, not accuracy evidence.')
code("replay('E06')\n")
md('## 14. E07 pretrained inference and E08 single-object prompt sensitivity\nStop if the output is nonfinite, incompatible or out of memory. No precision or preprocessing changes are applied automatically.')
code("replay('E07,E08')\n")
for exp,title in [('E09','Ten-object development prompt study'),('E10','Held-out pouring study'),('E11','Grab prompt study'),('E12','Five-affordance prompt study'),('E13','Fixed-paraphrase confirmation'),('E14','Mixed positive/negative study'),('E15','Training-split threshold calibration'),('E16','False-alarm-constrained operating-point study')]:
 md(f'## {int(exp[1:])+6}. {exp}: {title}\nRun in order. All prerequisite predictions must come from this same CUDA workspace. Mac predictions are not reused.')
 code(f"replay('{exp}')\n")
md('## 23. Collect execution errors, object checks and score-map comparisons\nRun this even after an experiment fails. Complete means the script executed successfully, not that it matches the Mac. Missing task reports mean not run. Compare shared point/label arrays before interpreting heatmap differences.')
code("run_logged([ENV_PYTHON, TOOLS / 'report.py', '--workspace', WORKSPACE], 'collect_replay_report')\nprint('Reports:', WORKSPACE)\n")
md('''## 24. Save the evidence before disconnecting
This ZIP includes logs, task records, new prediction arrays, staging hashes/patch, HF revision manifest and the environment package list. Large datasets, checkpoints, model cache and source copies are excluded.

Send this ZIP back for analysis. It contains actual executed results and errors; a notebook alone does not establish a completed run.
''')
code('''import zipfile

archive = Path('/content') / (WORKSPACE.name + '-evidence.zip')
with zipfile.ZipFile(archive, 'w', compression=zipfile.ZIP_DEFLATED) as z:
    for file in WORKSPACE.rglob('*'):
        if not file.is_file():
            continue
        rel = file.relative_to(WORKSPACE)
        parts = rel.parts
        if parts[0] == 'OpenAD':
            continue
        if 'hf_cache' in parts or 'espresso-3d-reimplementation' in parts:
            continue
        if file.suffix in ('.py', '.pyc') or '__pycache__' in parts:
            continue
        z.write(file, str(rel))
    setup_logs = Path('/content/T14-replay-setup-logs')
    for file in setup_logs.glob('*'):
        if file.is_file():
            z.write(file, 'setup_logs/' + file.name)
print('Saved:', archive)
from google.colab import files
files.download(str(archive))
''')
for i,c in enumerate(cells):c['id']=f't14-t4-replay-{i:02}'
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},'colab':{'name':'T14_E01_E18_T4_Reproduction.ipynb','provenance':[]},'accelerator':'GPU'},'cells':cells}
out=ROOT/'output/colab/T14_E01_E18_T4_Reproduction.ipynb';out.parent.mkdir(parents=True,exist_ok=True);out.write_text(json.dumps(nb,indent=2)+'\n')
print(out);print('cells',len(cells),'code cells',sum(c['cell_type']=='code' for c in cells),'bytes',out.stat().st_size)
