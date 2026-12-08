"""Build the standalone locked-validation notebook using the verified T4 setting."""
from pathlib import Path
import ast,json,textwrap
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e20'
base=json.loads((ROOT/'output/colab/T14_E19_Prompt_Strategies_T4.ipynb').read_text())
sources=[''.join(c['source']) for c in base['cells'] if c['cell_type']=='code'];cells=[]
def md(s):cells.append({'cell_type':'markdown','metadata':{},'source':textwrap.dedent(s).strip().splitlines(keepends=True)})
def code(s):
 s=textwrap.dedent(s).strip()+'\n';ast.parse(s)
 cells.append({'cell_type':'code','metadata':{},'source':s.splitlines(keepends=True),'execution_count':None,'outputs':[]})
def helper(name):
 text=(HERE/name).read_text()
 if name.endswith('.py'):ast.parse(text)
 cells.append({'cell_type':'code','metadata':{},'source':(f'%%writefile /content/T14-e20-validation-tools/{name}\n'+text).splitlines(keepends=True),'execution_count':None,'outputs':[]})
md('''
# T14 · E20: locked full-validation comparison

T4 development selected **b=0.75** using 200 calibration training objects, then passed the joint directional criterion on 200 different training objects. This notebook now evaluates that fixed choice against canonical b=0 on all validation partial views and the full-shape control. It does not search for a new b, train weights, or change prompts.

**Primary outcomes:** global 18-action mIoU and background-point false-positive rate. Secondary outcomes include 19-class mIoU, recall and per-action negative-object alarms. A strong directional result requires a paired 95% mIoU-difference interval above zero and a background-FPR-difference interval below zero. Preserve all null results and regressions.

Select **T4 GPU** before starting. Upload the existing **T14-E19-assets.zip** (253 MB) to `/content`, or reuse the already extracted `/content/T14-work-backup` folder. The older 1.64 GB backup is accepted but unnecessary. The 50 MB E20 development ZIP contains training objects and cannot replace the validation datasets here. No Drive connection is used.

Both input settings use the same partial-trained checkpoint. Keep the exact T4 calibration/confirmation record cells unchanged. This validation data has been examined in prior work and motivated E20; the results remain exploratory reused validation, not untouched held-out confirmation.
''')
md('''
## 1. Start a separate validation workspace
Run once per intended run. Previous E19/E20 results are preserved. A new timestamped folder records code, locks, inputs, logs and predictions. The notebook kernel and experiment Python stay separate. Save evidence outside `/content` before any runtime reset.
''')
init=next(s for s in sources if 'PREFIX = Path' in s and 'def run_logged' in s)
code(init.replace("Path('/content/T14-e19-tools')","Path('/content/T14-e20-validation-tools')").replace("('T14-E19-'","('T14-E20-Validation-'"))
md('''
## 2. Verify the T4 and pinned software
Reuse the isolated Python 3.10 environment if available, otherwise install it. Full validation rejects CPU fallback or a different PyTorch version from the T4 development lock. Colab usage limits cannot be bypassed by this notebook.
''')
code(next(s for s in sources if s.startswith("run_logged(['nvidia-smi'")))
code(next(s for s in sources if "'install_torch'" in s and "'install_clip'" in s).replace("'numpy<2'","'numpy==1.26.4'"))
md('''
## 3. Save readable code and the immutable development records
Run each `%%writefile` cell in order. The original development protocol/runner and exact T4 JSON records are preserved so their hashes can be checked. The new validation runner accepts only the locked scalar; there is no validation-sweep argument.

The canonical point feature path and float32 policy are unchanged. Cached foreground-minus-none margins let the baseline and adjusted predictions use identical geometry and sampling. Label-audit v2 excludes contradictory pairs only from action-negative alarm denominators, retaining every object and label for localization.
''')
for name in ['e19_geometry.py','audit_labels.py','run_e20.py','test_e20.py','PROTOCOL.md','locked_calibration_t4.json','locked_confirmation_t4.json','run_e20_validation.py','test_validation.py','VALIDATION_PROTOCOL.md','validation_assets_expected.json','e19_baseline_reference.json']:helper(name)
md('''
## 4. Stage the same pinned archived model source
This records source hashes and an explicit float32 CLIP patch in a separate folder. The frozen partial-trained checkpoint is unchanged. No historical output is overwritten.
''')
code(next(s for s in sources if s.startswith('import difflib, shutil')))
md('''
## 5. Load validation inputs from /content
Upload **T14-E19-assets.zip**, not the E20 training ZIP, if these three files are not already extracted: partial-view validation, full-shape validation and the released partial checkpoint.

The cell waits for upload completion, validates the ZIP and all file identities, and stops if transfer stalls for five minutes. Keep the tab open. Do not upload another copy with a `(1)` filename or restart the runtime during transfer.
''')
load=next(s for s in sources if s.startswith('expected = json.loads'))
code(load.replace("TOOLS/'assets_expected.json'","TOOLS/'validation_assets_expected.json'"))
md('''
## 6. Verify numerical rules and lock integrity
These seven tests include baseline tie handling, alarm monotonicity and rejection of altered calibration/helper files. The lock is b=0.75 from the completed T4 run, not a value selected from validation. Stop at any failed check.
''')
code("run_logged([ENV_PYTHON, '-m', 'unittest', 'discover', '-s', TOOLS, '-p', 'test_*.py', '-v'], 'validation_contracts')")
md('''
## 7. Define paired validation and exports
Each run records b=0 and b=0.75 counts, class/negative-object summaries, 2,000 paired object-bootstrap intervals and an E19 baseline-fingerprint comparison. It saves float32 margins, labels, foreground slots, offsets and object IDs, allowing offline decision-rule reanalysis. Do not tune a new value from these caches.

Evidence ZIPs can be tens of MB because they include the caches. They exclude input datasets and duplicate OpenAD source. An interrupted inference cannot resume at its last object; preserve logs and use a new run for retry. Existing completed or failed output folders are not overwritten.
''')
code('''
RESULTS = RUN_ROOT/'results'
RESULTS.mkdir(exist_ok=True)

def run_validation(task, split, max_shapes=0):
    destination = RESULTS/task
    if destination.exists():
        raise FileExistsError('Existing output: inspect/export instead of overwriting '+str(destination))
    run_logged([ENV_PYTHON, TOOLS/'run_e20_validation.py', '--repo', OPENAD,
                '--data', OPENAD/'data', '--checkpoint', CHECKPOINT, '--split', split,
                '--device', 'cuda', '--max-shapes', str(max_shapes), '--output', destination], task)
    r = json.loads((destination/'run.json').read_text())
    if r['status'] != 'complete':
        raise RuntimeError('Task did not complete.')
    print('Scope:', r['claim_scope'])
    print('Locked b:', r['selected_b'])
    print('mIoU18:', 100*r['baseline']['miou_18'], '->', 100*r['adjusted']['miou_18'])
    print('Background-point FPR:', 100*r['baseline']['background_point_fpr'], '->', 100*r['adjusted']['background_point_fpr'])
    print('95% intervals:', r['paired_95_intervals'])
    print('Joint directional criterion:', r['joint_interval_criterion_met'])
    print('Baseline matches E19 fingerprint:', r['baseline_matches_E19_reference'])
    return r

def export_evidence():
    from google.colab import files
    path = Path('/content')/(RUN_ROOT.name+'-evidence-'+datetime.datetime.now(datetime.timezone.utc).strftime('%H%M%S')+'.zip')
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED, allowZip64=True) as bundle:
        for file in RUN_ROOT.rglob('*'):
            if file.is_file():
                relative = file.relative_to(RUN_ROOT)
                if relative.parts[0] != 'OpenAD' and '__pycache__' not in relative.parts:
                    bundle.write(file, str(relative))
    print('Evidence:', path)
    files.download(str(path))
''')
md('''
## 8. Run three-object smoke checks
Run both settings. These limited checks are not benchmark evidence and do not authorize changing b. Every object's b=0 margin prediction must equal the unadjusted canonical argmax; the positive adjustment must add no action prediction or alarm.
''')
code("run_validation('smoke_partial', 'partial', max_shapes=3)\nrun_validation('smoke_full', 'full', max_shapes=3)\nexport_evidence()")
md('''
## 9. Full partial-view validation — primary comparison
Evaluate all 2,285 objects / 9,140 views. Wait for completion; progress is printed every 25 objects. Save the partial evidence before proceeding to full shapes. Interpret mIoU and alarms together, including recall losses and per-action regressions.
''')
code("partial = run_validation('partial', 'partial')\nexport_evidence()")
md('''
## 10. Full-shape control
Use the same b=0.75 and partial-trained checkpoint on full shapes of the same objects. This is a control of input setting, not a separately optimized full-shape model, and does not isolate occlusion causally.
''')
code("full = run_validation('full', 'full')\nexport_evidence()")
md('''
## 11. Final pairing and handoff
Check matching object IDs, locks, helpers, checkpoint and label audit. An E19 baseline fingerprint mismatch must be investigated before claiming direct agreement with that old run; within-E20 baseline/adjusted predictions are freshly paired regardless. Never replace an unfavorable new baseline with an older score.

Send the final ZIP, saved notebook with outputs, any errors/deviations and run date. Do not claim success from smoke checks or training scores. Full-validation support must come from these completed full tasks, both primary intervals, secondary alarms/recall and the reused-validation limitation. A negative or uncertain result remains part of the report.
''')
code('''
partial = json.loads((RESULTS/'partial/run.json').read_text())
full = json.loads((RESULTS/'full/run.json').read_text())
assert partial['status'] == full['status'] == 'complete'
for key in ['selected_b','checkpoint_sha256','calibration_record_sha256','confirmation_record_sha256','geometry_sha256','audit_sha256','label_audit','dataset_files']:
    assert partial[key] == full[key], 'Pairing mismatch: '+key
assert (RESULTS/'partial/shape_ids.txt').read_bytes() == (RESULTS/'full/shape_ids.txt').read_bytes()
print('Matching full-validation objects, locked b, checkpoint, code and audit verified.')
export_evidence()
''')
for i,c in enumerate(cells):c['id']=f'e20val-{i:03}'
nb={'nbformat':4,'nbformat_minor':5,'metadata':{'kernelspec':{'name':'python3','language':'python','display_name':'Python 3'},'language_info':{'name':'python'},'accelerator':'GPU','colab':{'name':'T14_E20_Locked_Validation_T4.ipynb','provenance':[]}},'cells':cells}
target=OUT/'T14_E20_Locked_Validation_T4.ipynb';target.write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(target,'cells:',len(cells))
