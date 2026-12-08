"""Build the readable Colab T4 notebook from the established E22 setup."""
import ast
import json
import textwrap
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'output/e23'
nb=json.loads((ROOT/'output/e22/T14_E22_Residual_Adapter_T4.ipynb').read_text())
base=[''.join(c['source']) for c in nb['cells'] if c['cell_type']=='code']
cells=[]


def add(kind,s):
    s=s if s.startswith('%%writefile ') else textwrap.dedent(s).strip()+'\n'
    c=dict(cell_type=kind,metadata={},source=s.splitlines(keepends=True))
    if kind=='code':
        c.update(execution_count=None,outputs=[])
        if not s.startswith('%%writefile '):
            ast.parse(s)
    cells.append(c)


def md(s): add('markdown',s)
def code(s): add('code',s)


md("""
# T14 · E23 matched technique comparison

Compare canonical OpenAD and six supervised recipes: E22-style, split loss,
Aff3DFunc-inspired hard negatives, LM-AD-inspired context, ICRA-inspired
distillation, and LASO-inspired prompt training. These are small T14
adaptations, so the results rank these implementations, not the published
models. Every recipe uses the same data, three fixed seeds and ten epochs.
Development is the only phase that chooses a candidate.

Select **T4 GPU**. Upload **T14-E23-comparison-assets.zip** (about 214 MB)
through Colab's Files panel into `/content`. Don't mount Drive. The asset
ZIP contains the 1,200/400/800 object splits and the verified E22 teacher.
Keep the runtime connected: the full job makes 216,000 small adapter updates
and needs **about 23 GB of free disk** for temporary frozen features and headroom.
The full study has not been run yet.
""")
md('## 1. Create a run and check the T4 environment')
pick=lambda prefix:next(s for s in base if s.startswith(prefix))
code(pick('from pathlib import Path\nimport datetime').replace('T14-E22-assets','T14-E23-comparison-assets')
     .replace('T14-E22-','T14-E23-comparison-').replace('T14-e22','T14-e23'))
code(pick("run_logged(['nvidia-smi'"))
code(next(s for s in base if "'install_torch'" in s and "'install_clip'" in s))
md("""
## 2. Save the fixed protocol and readable helpers

Run every writefile cell. The original E22 code provides reused helper
functions only; the only experiment entry point for these comparisons is
`run_comparison.py`.
""")
for name in ('adapter.py','metrics.py','e19_geometry.py','audit_labels.py','run_e22.py',
             'PROTOCOL.md','assets_expected.json','objective.py','techniques.py','run_comparison.py',
             'COMPARISON_PROTOCOL.md','comparison_assets.json'):
    src=HERE/name if (HERE/name).is_file() else HERE.parent/'e22'/name
    body=src.read_text()
    if name.endswith('.py'): ast.parse(body)
    code(f'%%writefile /content/T14-e23-tools/{name}\n'+body)
md('## 3. Stage the pinned OpenAD code')
code(pick('import difflib, shutil').replace('E22 official-training subset study; no unseen-object or validation claim',
     'E23 matched official-training-subset study; no independent generalization claim'))
md("""
## 4. Verify the input ZIP

Start the file upload in the Files panel. This cell watches progress and
verifies the exact archive and extracted files. No evaluation scores are read.
""")
old=json.loads((HERE.parent/'e22/asset_zip_identity.json').read_text())
new=json.loads((HERE/'comparison_zip.json').read_text())
upload=pick("expected = json.loads((TOOLS/'assets_expected.json')")
code(upload.replace('T14-E22-assets','T14-E23-comparison-assets')
     .replace("TOOLS/'assets_expected.json'","TOOLS/'comparison_assets.json'")
     .replace(str(old['bytes']),str(new['bytes'])).replace(old['sha256'],new['sha256']).replace('all E22 inputs','all E23 inputs'))
md("""
## 5. Define execution and evidence export
Save evidence ZIPs after each stage or a failure. The ZIP omits the raw data,
backbone and large temporary feature cache; it keeps logs, metrics, checkpoints,
predictions and hash records. The development leaderboard is a CSV in the ZIP.
""")
run=pick('def run_stage(stage):').replace("TOOLS/'run_e22.py'","TOOLS/'run_comparison.py'")
code(run)
md("""
## 6. Verify all six training paths on two objects
Every adapter must start at the baseline, then update while the original
encoders stay frozen. This produces no research metrics. Only a successful T4
smoke in the same run unlocks training.
""")
code("smoke = run_stage('smoke')\nprint('Passed:', smoke['checks'])")
md('## 7. Train all methods and save checkpoints at epochs 2, 5 and 10')
code("training = run_stage('train')\nprint('Checkpoints saved:', len(training['checkpoints']))")
code('export_evidence()')
md("""
## 8. Compare on development and lock the winner
Only candidates with strictly higher mIoU and lower background FPR than
canonical OpenAD can win. Among those choose the highest mIoU, then lower FPR.
If no candidate qualifies, stop. The leaderboard compares canonical wording
only; alternate prompts do not enter selection.
""")
code("development = run_stage('development')\nprint('Locked method:', development['winner'])")
code('export_evidence()')
md("""
## 9. Confirm the locked comparison on 800 objects
Only the selected winner and matched E22-style comparator face confirmation
with canonical OpenAD. Report paired intervals, recall, individual seed
results and the secondary stress test with two previously unused templates.
Read the fixed success rule in the protocol. The original pretrained
checkpoint may have seen these objects. No official-validation data is used.
""")
code("""
locked = json.loads((RUN_ROOT/'development/run.json').read_text())
if locked['status'] != 'complete':
    raise RuntimeError('Development did not complete.')
if locked['winner'] is None:
    print('No candidate met both development goals. Confirmation skipped.')
else:
    result = run_stage('confirmation')
    print('Joint criterion:', result['joint_interval_criterion_met'])
    print('Practical and seed stability rule:', result['stability_rule_met'])
""")
md('## 10. Download final evidence')
code('export_evidence()')
name='T14_E23_Technique_Comparison_T4.ipynb'
for i,c in enumerate(cells): c['id']=f'e23c-{i:03}'
nb['cells']=cells
nb['metadata']['colab']['name']=name
(OUT/name).write_text(json.dumps(nb,ensure_ascii=False,indent=1)+'\n')
print(OUT/name,len(cells))
