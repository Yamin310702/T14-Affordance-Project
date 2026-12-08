"""Create a standalone, readable E20 training-development T4 notebook."""
from pathlib import Path
import ast,json,textwrap
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e20'
base=json.loads((ROOT/'output/colab/T14_E19_Prompt_Strategies_T4.ipynb').read_text())
basecode=[''.join(c['source']) for c in base['cells'] if c['cell_type']=='code']
cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':textwrap.dedent(s).strip().splitlines(keepends=True)})
def code(s):
 s=textwrap.dedent(s).strip()+'\n';ast.parse(s)
 cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'execution_count':None,'outputs':[]})
def helper(name):
 s=(HERE/name).read_text()
 if name.endswith('.py'):ast.parse(s)
 cells.append({'cell_type':'code','metadata':{},'source':(f'%%writefile /content/T14-e20-tools/{name}\n'+s).splitlines(keepends=True),'execution_count':None,'outputs':[]})
md('''
# T14 · E20: seek higher mIoU with fewer false alarms

This is a **new training-only development study**, separate from completed E19. Keep canonical names and the partial-trained OpenAD model frozen. Increase the `none` logit by one scalar b, so an action needs a stronger margin to be predicted. This can remove false positives, but can also remove true positives; an mIoU gain is a hypothesis.

**Data:** 200 official-training objects for calibration and 200 different official-training objects for locked confirmation. Their IDs do not overlap validation. The checkpoint may have trained on these objects; this is not an unseen-object model test. No validation scores choose b.

**Fixed candidates:** 0, 0.025, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1, 1.5, 2. Select the calibration candidate with highest 18-action mIoU among those improving mIoU and reducing background-point false positives versus b=0. Ties favor smaller b. If none qualifies, retain b=0. Confirmation evaluates only the locked b and b=0; never retune it from confirmation results.

Use **T4 GPU**, run top to bottom, and upload **T14-E20-assets.zip** (about 50 MB) to `/content`. It contains both small training subsets and the checkpoint. The 1.64 GB backup and E19 validation data are not needed for this development notebook. No Drive mount is used. All helper code is readable.

This notebook stops after training-only confirmation. A later same-device, locked validation comparison is still required; previously examined validation remains exploratory. Do not present development scores as improvements on the E19 validation benchmark.
''')
md('''
## 1. Create a fresh E20 workspace
Run once per intended run. The Colab kernel stays separate from the experiment Python 3.10 environment. Existing E19 inputs/results are preserved. The environment is reused if still available. A reset can delete `/content`; download evidence before disconnecting.
''')
init=next(s for s in basecode if 'PREFIX = Path' in s and 'def run_logged' in s)
init=init.replace("Path('/content/T14-e19-tools')","Path('/content/T14-e20-tools')").replace("Path('/content/T14-work-backup')","Path('/content/T14-E20-assets')").replace("Path('/content/T14-work-backup.zip')","Path('/content/T14-E20-assets.zip')").replace("('T14-E19-'","('T14-E20-'")
code(init)
md('''
## 2. Check the T4 and Python environment
No CPU fallback or GPU-limit bypass is used. Select T4 before running. The next cells install/reuse isolated Miniforge and pin the same PyTorch/CLIP stack used by the E19 T4 notebook.
''')
code(next(s for s in basecode if s.startswith("run_logged(['nvidia-smi'")))
code(next(s for s in basecode if "'install_torch'" in s and "'install_clip'" in s).replace("'numpy<2'", "'numpy==1.26.4'"))
md('''
## 3. Write the visible E20 helpers and fixed protocol
Run every `%%writefile` cell. The point-feature helper is reused unchanged from E19, as its filename indicates. The scalar changes only the final `none` decision, not point/text features, model weights, or foreground class ordering.

The protocol is fixed before inference. Positive b can only turn a foreground prediction into `none`; it cannot add a new action prediction. Alarm rates therefore cannot increase on identical points, but mIoU may fall if valid points are removed. Four unit tests check tie behavior, alarm monotonicity, joint-gain selection, and a controlled false-positive example.
''')
for name in ['e19_geometry.py','audit_labels.py','run_e20.py','test_e20.py','PROTOCOL.md','assets_expected.json']:helper(name)
md('''
## 4. Stage pinned archived OpenAD code
Use the same archived adapted model source and explicit float32 CLIP policy. Source hashes and the patch are saved. No old Mac checkout is modified.
''')
code(next(s for s in basecode if s.startswith('import difflib, shutil')))
md('''
## 5. Upload the small E20 input ZIP
Upload **T14-E20-assets.zip** in Colab's Files panel. This cell waits for upload completion and verifies every input. It stops after five minutes without upload progress. Keep the tab open. Already extracted matching files can be reused.

The manifest records original training-source identities, category counts, 200/200 object lists, and checks for train/validation and calibration/confirmation overlap. The false-alarm audit uses the selected full-shape training labels and their partial-view counterparts.
''')
identity=json.loads((HERE/'asset_zip_identity.json').read_text())
assetcode='''
expected = json.loads((TOOLS/'assets_expected.json').read_text())
if any(not (ASSET_SOURCE/relative).is_file() for relative in expected):
    expected_bytes = ZIP_BYTES
    expected_hash = 'ZIP_HASH'
    previous = None
    changed_at = time.monotonic()
    while True:
        size = BACKUP_ZIP.stat().st_size if BACKUP_ZIP.is_file() else 0
        print(f'Upload: {size:,} / {expected_bytes:,} bytes ({100*size/expected_bytes:.1f}%)', flush=True)
        if size > expected_bytes:
            raise RuntimeError('Wrong ZIP size. Use T14-E20-assets.zip.')
        if size == expected_bytes and zipfile.is_zipfile(BACKUP_ZIP):
            break
        if size != previous:
            previous = size
            changed_at = time.monotonic()
        if time.monotonic()-changed_at >= 300:
            raise RuntimeError('Upload stalled or not started. Check the Files panel; do not restart the runtime.')
        time.sleep(15)
    if sha256(BACKUP_ZIP) != expected_hash:
        raise RuntimeError('ZIP checksum mismatch.')
    with zipfile.ZipFile(BACKUP_ZIP) as bundle:
        for relative in expected:
            print('Extracting:', relative, flush=True)
            bundle.extract('T14-E20-assets/'+relative, '/content')
verified = {}
for relative, identity in expected.items():
    path = ASSET_SOURCE/relative
    if path.stat().st_size != identity['bytes'] or sha256(path) != identity['sha256']:
        raise ValueError('Input hash mismatch: '+relative)
    verified[relative] = dict(identity, source=str(path))
(RUN_ROOT/'asset_verification.json').write_text(json.dumps(verified, indent=2))
subset = json.loads((ASSET_SOURCE/'subset_manifest.json').read_text())
calibration_ids = set(subset['splits']['calibration']['shape_ids'])
confirmation_ids = set(subset['splits']['confirmation']['shape_ids'])
assert len(calibration_ids) == len(confirmation_ids) == 200
assert not calibration_ids & confirmation_ids
assert subset['train_validation_overlap'] == 0
CHECKPOINT = ASSET_SOURCE/'checkpoints/best_model_openad_pn2_partial.t7'
print('Verified: 200 calibration + 200 separate confirmation training objects.')
run_logged([ENV_PYTHON, '-m', 'unittest', 'discover', '-s', TOOLS, '-p', 'test_e20.py', '-v'], 'e20_tests')
'''.replace('ZIP_BYTES',str(identity['bytes'])).replace('ZIP_HASH',identity['sha256'])
code(assetcode)
md('''
## 6. Define phase execution and evidence export
A phase saves cached margins/labels/object offsets, baseline and adjusted counts, per-action alarms, candidate or locked results, hashes, and metadata. Failed/incomplete phases are preserved and never overwritten; use a new run folder for a clean retry.

The cached margins support decision-rule reanalysis without new inference. Do not use confirmation or validation caches to choose a new b and call it the same locked experiment.
''')
code('''
RESULTS = RUN_ROOT/'results'
RESULTS.mkdir(exist_ok=True)

def run_phase(phase):
    destination = RESULTS/phase
    if destination.exists():
        raise FileExistsError('This phase already has output. Inspect/export it instead of overwriting: '+str(destination))
    command = [ENV_PYTHON, TOOLS/'run_e20.py', '--subset-root', ASSET_SOURCE,
               '--repo', OPENAD, '--checkpoint', CHECKPOINT, '--phase', phase,
               '--device', 'cuda', '--output', destination]
    if phase == 'confirmation':
        command += ['--locked-setting', RESULTS/'calibration/run.json']
    run_logged(command, phase)
    record = json.loads((destination/'run.json').read_text())
    if record['status'] != 'complete':
        raise RuntimeError('Phase incomplete: '+phase)
    return record

def export_evidence():
    from google.colab import files
    target = Path('/content')/(RUN_ROOT.name+'-evidence-'+datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S')+'.zip')
    with zipfile.ZipFile(target, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as bundle:
        for path in RUN_ROOT.rglob('*'):
            if path.is_file():
                relative = path.relative_to(RUN_ROOT)
                if relative.parts[0] != 'OpenAD' and '__pycache__' not in relative.parts:
                    bundle.write(path, str(relative))
    print('Saved evidence:', target)
    files.download(str(target))
''')
md('''
## 7. Calibrate on the first 200 training objects
The runner extracts canonical geometry/text scores once per object, checks b=0 equals unchanged argmax, and evaluates all fixed b values on those same cached points. It locks the development winner. No confirmation or validation score enters selection.

The baseline here is a training-subset score, not the E19 40.29% validation baseline. Keep those scopes separate.
''')
code("calibration = run_phase('calibration')\nprint('Locked b:', calibration['selected_b'])\nprint('Calibration joint point-estimate gain:', calibration['joint_point_estimate_gain'])\nexport_evidence()")
md('''
## 8. Check the locked choice on the other 200 objects
If calibration found no feasible joint gain, keep b=0 and stop: do not search using confirmation. Otherwise this cell evaluates only b=0 and the locked choice. It requires matching device, software, checkpoint, protocol, runner and subset manifest.

A strong confirmation signal requires the paired 95% mIoU-difference interval above zero and the background-point FPR-difference interval below zero. Point estimates alone do not meet that stronger criterion. These are still official-training objects, potentially seen during checkpoint training.
''')
code('''
locked = json.loads((RESULTS/'calibration/run.json').read_text())
if locked['status'] != 'complete':
    raise RuntimeError('Finish calibration first.')
if not locked['joint_point_estimate_gain']:
    print('No calibration candidate met both goals. Keep b=0; do not tune using confirmation.')
else:
    confirmation = run_phase('confirmation')
    for label, result in [('Baseline', confirmation['baseline']), ('Locked adjustment', confirmation['adjusted'])]:
        print(label, 'mIoU18:', round(100*result['miou_18'], 3), '%; background FPR:', round(100*result['background_point_fpr'], 3), '%')
    print('Paired 95% intervals:', confirmation['paired_95_intervals'])
    print('Joint interval criterion met:', confirmation['joint_interval_criterion_met'])
export_evidence()
''')
md('''
## 9. Handoff and next decision

Share the evidence ZIP and notebook with outputs. Report both point estimates and paired intervals, selected b, per-action alarm rates, label audit, category/object counts and limitations. Do not hide null findings.

If the setting remains promising, freeze the **T4-selected** b and prepare a same-stack comparison on validation partial views and the full-shape control. No validation tuning is allowed. This notebook does not execute that next stage; validation has been examined before and remains exploratory. CPU development results cannot be substituted for a T4 calibration lock.

If the joint interval criterion is not met, report the uncertainty. Do not claim the research goal is achieved or silently use confirmation to retune. The method preserves foreground ranking and may need a different, separately specified follow-up if ranking errors dominate.
''')
for i,c in enumerate(cells):c['id']=f'e20-{i:03}'
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python'},'accelerator':'GPU','colab':{'name':'T14_E20_Development_T4.ipynb','provenance':[]}},'cells':cells}
target=OUT/'T14_E20_Development_T4.ipynb';target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(target,'cells:',len(cells))
