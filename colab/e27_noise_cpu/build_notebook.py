"""CPU amendment of E27, retaining all scientific controls and assets."""
from pathlib import Path
import ast,json
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e27_noise_cpu'
nb=json.loads((ROOT/'output/e27_noise/T14_E27_Noise_Adapter_Training_T4.ipynb').read_text());cells=[]
for cell in nb['cells']:
 s=''.join(cell['source']);c=dict(cell)
 s=s.replace('/content/T14-e27-tools','/content/T14-e27-cpu-tools').replace("('T14-E27-noise-'","('T14-E27-CPU-noise-'")
 if cell['cell_type']=='code' and s.startswith('import shutil\ngpu_command'):
  tail=s[s.index('if not CONDA.is_file():'):]
  s="import shutil\nrun_logged(['uname','-a'],'cpu_host')\ninfo=subprocess.check_output(['lscpu'],text=True) if shutil.which('lscpu') else platform.platform()\n(RUN_ROOT/'cpu_inventory.txt').write_text(info)\nprint(info)\n"+tail
 elif cell['cell_type']=='code' and "'install_torch'" in s:
  s=s.replace('https://download.pytorch.org/whl/cu121','https://download.pytorch.org/whl/cpu')
  s=s.replace("assert torch.cuda.is_available(), 'CUDA unavailable; stop.'","assert str(torch.__version__) == '2.5.1+cpu', 'Use the pinned CPU wheel.'")
  s=s.replace("assert 'T4' in torch.cuda.get_device_name(0), 'T4 required.'","assert numpy.__version__ == '1.26.4'")
  s=s.replace("device='cuda'","device='cpu'").replace("print('GPU:', torch.cuda.get_device_name(0))","print('Execution device: CPU')")
  s=s.replace('Real T4 CUDA and imports OK','CPU environment and imports OK').replace('validate_real_t4','validate_cpu')
 elif s.startswith('%%writefile ') and s.split('\n',1)[0].endswith('/run_e27.py'):
  s='%%writefile /content/T14-e27-cpu-tools/run_e27_cpu.py\n'+(HERE/'run_e27_cpu.py').read_text()
 elif cell['cell_type']=='code' and s.startswith("frozen=(ASSET_SOURCE/"):
  s='# CPU-only environment: no NVIDIA package alignment is needed.\n'+s[s.index("(RUN_ROOT/'pip-freeze.txt')"):]
  s=s.replace("'run_e27.py'","'run_e27_cpu.py'")
  s=s.replace("['run_e25.py','query_head.py','noise.py'","['CPU_AMENDMENT.txt','run_e25.py','query_head.py','noise.py'")
 if cell['cell_type']=='markdown':
  s=s.replace('Real-T4','CPU').replace('real-T4','CPU').replace('T4 GPU','CPU (no hardware accelerator)').replace('T4 duration','CPU duration').replace('A CPU smoke cannot unlock training.','A successful matching CPU smoke is required before training.').replace('align the core packages','verify the CPU packages').replace('Align the core environment','Record the CPU environment')
  if s.startswith('# T14'):
   s='''# T14 · E27 noise-adapter training on CPU

**This version uses CPU. No NVIDIA GPU, CUDA driver or nvidia-smi is required.**
In Colab select Runtime > Change runtime type > CPU / hardware accelerator None.

The earlier T4-only warning was a platform restriction in that notebook, not
a mathematical requirement. This explicit CPU amendment keeps the data,
initial E24 weights, losses, six fits, ten additional epochs, noise seeds,
development/confirmation rules and evaluation controls unchanged. OpenAD and
CLIP stay frozen. All comparisons are recomputed together on CPU; label these
as CPU results, not T4 measurements or an exact GPU reproduction.

Reuse **T14-E27-noise-assets.zip** (approximately 215 MB) in `/content`.
Allow **at least 34 GB free disk** for the feature cache plus headroom. CPU
speed varies. Feature extraction, training and evaluation may take a sustained
session; no full CPU-job duration has been measured. The smoke records a small
speed probe, not a guaranteed completion time. Keep the runtime connected and
export evidence after completed stages. There is no mid-training resume.

Training: matched clean continuation versus noise augmentation, three original
E24 seeds, ten ADDITIONAL epochs per arm (six fits, 72,000 updates). Both start
from E24 weights, whose original ten training epochs remain part of their
history. New 400/800 groups are adapter-study-fresh but may have been seen by
the backbone. No robustness improvement or unseen-data claim is assumed.

Read **CPU_AMENDMENT.txt** below. Its hardware/CPU eligibility provisions
supersede T4-specific statements in the original E27 protocol. All scientific
selection and reporting rules remain unchanged. No research CPU run has been
performed during notebook preparation.
'''
 c['source']=s.splitlines(keepends=True);cells.append(c)
 # Preserve original protocol, immediately followed by its explicit amendment.
 if s.startswith('%%writefile ') and s.split('\n',1)[0].endswith('/E27_PROTOCOL.txt'):
  body='%%writefile /content/T14-e27-cpu-tools/CPU_AMENDMENT.txt\n'+(HERE/'CPU_AMENDMENT.txt').read_text()
  cells.append({'cell_type':'code','metadata':{},'source':body.splitlines(keepends=True),'outputs':[],'execution_count':None})
for i,c in enumerate(cells):
 c['id']=f'e27cpu-{i:03}'
 if c['cell_type']=='code':
  s=''.join(c['source'])
  if s.startswith('%%writefile '):
   if s.split('\n',1)[0].endswith('.py'):ast.parse(s.split('\n',1)[1])
  else:ast.parse(s)
nb['cells']=cells;nb['metadata']['colab']['name']='T14_E27_Noise_Adapter_Training_CPU.ipynb'
out=OUT/'T14_E27_Noise_Adapter_Training_CPU.ipynb';out.write_text(json.dumps(nb,indent=1)+'\n');print(out,len(cells),'cells')
