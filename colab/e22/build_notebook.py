"""Build a readable E22 notebook using the known E21 runtime setup."""
import ast
import copy
import json
import textwrap
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
OUT = ROOT/'output/e22'
base = json.loads((ROOT/'output/e21/T14_E21_Action_Thresholds_T4.ipynb').read_text())
basecode = [''.join(c['source']) for c in base['cells'] if c['cell_type'] == 'code']
cells = []


def add(kind, source):
    src = source if source.startswith('%%writefile ') else textwrap.dedent(source).strip()+'\n'
    cell = dict(cell_type=kind, metadata={}, source=src.splitlines(keepends=True))
    if kind == 'code':
        if not src.startswith('%%writefile '):
            ast.parse(src)
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def md(s):
    add('markdown', s)


def code(s):
    add('code', s)


md("""
# T14 · E22: a supervised adapter for wrong action labels

E21 reduced false alarms by rejecting action labels, but it could not choose a better action. E22 trains a small residual adapter on frozen OpenAD point features. It may correct action labels, but it can also add errors. The research goal remains **higher 18-action mIoU and lower background false-positive rate**.

Use **T4 GPU** and upload **T14-E22-assets.zip** (about 145 MB) through the Colab Files panel to `/content`. No Drive mount or original backup is needed. All helpers are plain text. The model source is staged from the same pinned commit used for E21; first setup needs internet for the pinned dependencies, source and CLIP weights.

This uses **1,000 training / 250 development / 350 confirmation** objects. All are disjoint and exclude the 1,500 E20/E21 development IDs. They come from official training; the original checkpoint may have seen them. No official validation is run here. Local engineering checks do not constitute T4 results.
""")
md("""
## 1. Set up the run
Run once per new attempt. This creates a separate folder. A runtime reset can erase all of `/content`, so export evidence before you disconnect.
""")
init = next(s for s in basecode if 'PREFIX = Path' in s and 'def run_logged' in s)
code(init.replace('T14-e21', 'T14-e22').replace('T14-E21', 'T14-E22'))
md("""
## 2. Check T4 and install the experiment Python environment
Run both code cells. The second verifies real CUDA computation. There is no CPU fallback. A runtime without T4 cannot run the notebook's experiment.
""")
code(next(s for s in basecode if s.startswith("run_logged(['nvidia-smi'")))
code(next(s for s in basecode if "'install_torch'" in s and "'install_clip'" in s))
md("""
## 3. Save the visible helper code
Run every cell in this section. These write the plain-text sources and fixed protocol to `/content`. Keep them unchanged between stages.
""")
for name in ('audit_labels.py', 'e19_geometry.py', 'metrics.py', 'adapter.py',
             'run_e22.py', 'PROTOCOL.md', 'assets_expected.json'):
    code(f'%%writefile /content/T14-e22-tools/{name}\n'+(HERE/name).read_text())
md("""
## 4. Stage OpenAD
Checks out the model source from the same pinned archive commit and applies the established float32 CLIP policy. The code and provenance hashes are saved with the run.
""")
stage = next(s for s in basecode if s.startswith('import difflib, shutil'))
code(stage.replace('policy for E21 CUDA', 'policy for E22 CUDA')
     .replace('training-only E21 development; no unseen-object or validation claim',
              'E22 official-training subset study; no unseen-object or validation claim'))
md("""
## 5. Upload the asset ZIP and run the input check
In **Files → Upload**, choose **T14-E22-assets.zip**. The code cell below waits for the upload and verifies it before extracting. If the upload stops progressing for five minutes, finish or restart the upload and rerun only this cell.
""")
identity = json.loads((HERE/'asset_zip_identity.json').read_text())
upload = next(s for s in basecode if s.startswith("expected = json.loads((TOOLS/'assets_expected.json')"))
upload = upload[:upload.index("manifest = json.loads((ASSET_SOURCE/'subset_manifest.json')")]
old = json.loads((ROOT/'colab/e21/asset_zip_identity.json').read_text())
code(upload.replace('T14-E21', 'T14-E22').replace(str(old['bytes']), str(identity['bytes']))
     .replace(old['sha256'], identity['sha256'])
     +"print('Verified all E22 inputs. No evaluation predictions have been generated.')\n")
md("""
## 6. Define run and evidence commands
Phase folders are never overwritten. Evidence includes readable code, adapter checkpoints, hashes, results, logs and saved predictions. It excludes raw dataset files, the original OpenAD checkpoint and the temporary training feature cache. Export after important phases and after failures.
""")
code("""
def run_stage(stage):
    run_logged([ENV_PYTHON, TOOLS/'run_e22.py', '--stage', stage, '--assets', ASSET_SOURCE,
                '--repo', OPENAD, '--run', RUN_ROOT], stage)
    return json.loads((RUN_ROOT/stage/'run.json').read_text())

def export_evidence():
    from google.colab import files
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S-%f')
    target = Path('/content')/(RUN_ROOT.name+'-evidence-'+stamp+'.zip')
    with zipfile.ZipFile(target, 'w', zipfile.ZIP_DEFLATED, allowZip64=True) as bundle:
        for path in sorted(RUN_ROOT.rglob('*')):
            rel = path.relative_to(RUN_ROOT)
            if (path.is_file() and rel.parts[0] != 'OpenAD' and '__pycache__' not in rel.parts
                    and path.name != 'train_features.npy'):
                bundle.write(path, str(rel))
    print('Saved evidence:', target)
    files.download(str(target))
""")
md("""
## 7. Test two objects on the T4
At initialization the adapter must produce identical scores and labels. Then a single training update must change the adapter and leave the backbone and text encoder unchanged. Smoke weights are discarded. If it fails, export logs and stop.
""")
code("smoke = run_stage('smoke')\nprint({k: smoke[k] for k in ('objects', 'views', 'identity_logits_and_labels_exact', 'adapter_updated', 'backbone_and_text_unchanged')})")
md("""
## 8. Train the adapter on the 1,000 training objects
Needs about **17 GB free disk for temporary features, plus 1 GiB headroom**. The cell extracts frozen features once to disk, trains for ten epochs and keeps checkpoints at epochs 2, 5 and 10. It deletes the temporary feature file after successful training. A failure may leave that file locally; it isn't in the evidence ZIP. Keep the runtime connected for the next stages. Training does not read development or confirmation predictions.
""")
code("training = run_stage('train')\nprint(training['checkpoints'])")
code('export_evidence()')
md("""
## 9. Evaluate development and lock the choice
Evaluate epochs 2, 5 and 10 against the canonical baseline on the same 250 development objects. A checkpoint qualifies only if mIoU goes up **and** background FPR goes down. If none qualifies, the study stops here. Don't update training after viewing these scores.
""")
code("""
development = run_stage('development')
if development['selected_epoch'] is None:
    print('No checkpoint qualified. Do not run confirmation on another candidate.')
else:
    print('Locked checkpoint: epoch', development['selected_epoch'])
""")
code('export_evidence()')
md("""
## 10. Run the locked comparison once
The runner verifies code, data, software and selected weight hashes before reading the confirmation split. Only the baseline and locked epoch are evaluated on the same 350 objects. The strong criterion requires the paired 95% mIoU-change interval to be entirely above zero and the background FPR-change interval entirely below zero.
""")
code("""
development = json.loads((RUN_ROOT/'development/run.json').read_text())
if development['status'] != 'complete':
    raise RuntimeError('Development did not complete; no confirmation.')
if development['selected_epoch'] is None:
    print('Confirmation skipped as specified; no development checkpoint qualified.')
else:
    result = run_stage('confirmation')
    for name, row in result['results'].items():
        print(name, 'mIoU18:', 100*row['miou_18'], '%; background FPR:',
              100*row['background_point_fpr'], '%; foreground recall:',
              100*row['any_foreground_recall'], '%')
    print('Paired 95% intervals (percentage points):',
          {k: [100*x for x in v] for k, v in result['paired_95_intervals'].items()})
    print('Strong joint criterion met:', result['joint_interval_criterion_met'])
""")
md("""
## 11. Export the evidence
Run this after confirmation, after a no-qualifier stop, or after a failure once the export function above is defined. Share the evidence ZIP and the notebook outputs with the analysis partner. No E22 official validation is performed here.
""")
code('export_evidence()')

for i, cell in enumerate(cells):
    cell['id'] = f'e22-{i:03}'
name = 'T14_E22_Residual_Adapter_T4.ipynb'
metadata = copy.deepcopy(base['metadata'])
metadata['colab']['name'] = name
nb = dict(nbformat=4, nbformat_minor=5, cells=cells, metadata=metadata)
(OUT/name).write_text(json.dumps(nb, ensure_ascii=False, indent=1)+'\n')
print('Built', OUT/name, 'with', len(cells), 'cells.')
