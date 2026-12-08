"""Build readable standalone E28 Colab using unchanged E27 inputs/setup."""
import ast,json
from pathlib import Path
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e28_background'
nb=json.loads((ROOT/'output/e27_noise/T14_E27_Noise_Adapter_Training_T4.ipynb').read_text());cells=[]
intro='''# T14 · E28 background protection and clean-teacher consistency

**New matched training experiment. Use T4 GPU. No improvement is assumed.**
We follow up E27's noisy-recall/false-alarm trade-off with three small-head arms:
1. **Noise only:** E27-style weighted CE.
2. **Background protection:** same CE plus .25 times foreground probability
   averaged only over ground-truth background training points.
3. **Background + teacher:** same plus .5 times temperature-2 KL from the frozen
   original E24 head on clean inputs to the student on mixed clean/noisy inputs.
   Distil only training points where the teacher's clean top-1 label is correct.

All arms start from original E24 heads. OpenAD and CLIP remain frozen.
**3 methods x 3 seeds x 10 additional epochs = 9 fits, 108,000 updates,
27 checkpoints.** The initial heads already had ten E24 epochs.

Reuse **T14-E27-noise-assets.zip (~215 MB)** in `/content`. No new large input
ZIP or Drive mount is required. Allow >=34 GB free disk for the temporary
feature cache. The full E28 T4 duration is unmeasured. This is not a CPU
research notebook, and it has no mid-training resume. Completed stages can
be rerun safely after identity/hash verification; interrupted stages stay
protected. Export evidence after each stage; `/content` is temporary.

**Scientific status:** this design was chosen AFTER E27 development results.
The same 400 development objects are reused for adaptive development; they
are not a fresh holdout. The 800 E27 confirmation objects were not scored in
the submitted evidence and remain sealed until a qualifying E28 winner is
locked. Both groups come from official training and may have been seen by
the backbone. Do not claim independent/unseen-data generalization.

If neither protected arm passes the original joint mIoU/FPR/recall rules,
stop before confirmation. Do not relax thresholds or inspect confirmation
for tuning. Read E28_PROTOCOL.txt below. No E28 research results yet exist.
'''
for c in nb['cells']:
 s=''.join(c['source']);c=dict(c)
 s=s.replace('/content/T14-e27-tools','/content/T14-e28-tools').replace("('T14-E27-noise-'","('T14-E28-background-'")
 s=s.replace('E27 training on CPU','E28 training on CPU')
 if c['cell_type']=='code' and s.startswith('%%writefile '):
  name=Path(s.splitlines()[0].split(maxsplit=1)[1]).name
  if name=='run_e27.py':name='run_e28.py'
  if name=='E27_PROTOCOL.txt':name='E28_PROTOCOL.txt'
  if (HERE/name).is_file():s=f'%%writefile /content/T14-e28-tools/{name}\n'+(HERE/name).read_text()
 elif c['cell_type']=='code':
  s=s.replace("TOOLS/'run_e27.py'","TOOLS/'run_e28.py'").replace("'run_e27.py'","'run_e28.py'").replace("'E27_PROTOCOL.txt'","'E28_PROTOCOL.txt'")
  if "for name in ['run_e25.py'" in s:s=s.replace("['run_e25.py'","['losses.py','run_e25.py'")
  if "print('Control fallback:'" in s:s=s.replace("print('Control fallback:',development['control_fallback'])","print('Winner:',development['winner'])\nprint('Comparator fallbacks:',development['comparator_fallback'])")
  if s.startswith("locked=json.loads"):
   s="""locked=json.loads((RUN_ROOT/'development/run.json').read_text())
if locked['status']!='complete':raise RuntimeError('Development is incomplete')
if locked['winner'] is None:
    print('No protected arm qualified. STOP before confirmation. Export this development result.')
else:
    print('Locked winner:',locked['winner'])
    confirmation=run_stage('confirmation')
    for field in ['recall_intervals_vs_canonical_within_2pp','clean_intervals_within_0p2pp_allowances','joint_noise_improvement_vs_E24','benefit_vs_noise_only_control','teacher_increment_vs_background_only']:
        if field in confirmation:print(field,confirmation[field])
"""
 if c['cell_type']=='markdown':
  if s.startswith('# T14'):s=intro
  elif s.startswith('## 4.'):
   s='## 4. Write E28 source and fixed protocol\n\nAll source is visible. E25 helpers supply unchanged metrics; the experiment calls run_e28.py.\n'
  elif s.startswith('## 7.'):
   s='## 7. Two-object T4 engineering smoke\n\nChecks all nine inherited-head update paths, finite gradients and frozen encoders. This is not research training.\n'
  elif s.startswith('## 8.'):
   s='## 8. Train all nine fits\n\nExtract features once, then train three methods for each of three seeds. Save additional epochs 2/5/10. Record supervised, background and consistency losses and shared teacher cost. Keep the cell running.\n'
  elif s.startswith('## 9.'):
   s='## 9. Development: lock the winner and comparator settings\n\nAll three arms receive the same epoch/offset search. Only a qualifying bg_protect or bg_teacher arm can win. Select using reused development data only; flag comparator fallbacks. A negative result stops confirmation.\n'
  elif s.startswith('## 10.'):
   s='## 10. Guarded confirmation\n\nIf unlocked, evaluate the three fixed ensembles and nine members, canonical and E24 on all conditions. No retuning. Paired whole-object intervals test the locked winner against E24 and noise-only. Report teacher-versus-background-only separately when applicable.\n'
  else:s=s.replace('E27 source','E28 source')
 c['source']=s.splitlines(keepends=True);cells.append(c)
 if s.startswith('%%writefile ') and s.splitlines()[0].endswith('/run_e28.py'):
  body='%%writefile /content/T14-e28-tools/losses.py\n'+(HERE/'losses.py').read_text()
  cells.append({'cell_type':'code','metadata':{},'source':body.splitlines(keepends=True),'outputs':[],'execution_count':None})
for i,c in enumerate(cells):
 c['id']=f'e28-{i:03}'
 if c['cell_type']=='code':
  s=''.join(c['source'])
  if not s.startswith('%%writefile '):ast.parse(s)
  elif s.splitlines()[0].endswith('.py'):ast.parse(s.split('\n',1)[1])
nb['cells']=cells;name='T14_E28_Background_Teacher_Comparison_T4.ipynb';nb['metadata']['colab']['name']=name
(OUT/name).write_text(json.dumps(nb,indent=1)+'\n');print(OUT/name,len(cells),'cells')
