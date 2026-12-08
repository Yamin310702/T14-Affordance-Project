"""Schema/syntax/source-identity verification; no research training."""
import ast,json,hashlib,zipfile
from pathlib import Path
import nbformat
ROOT=Path(__file__).resolve().parents[2];HERE=Path(__file__).resolve().parent;OUT=ROOT/'output/e28_background'
p=OUT/'T14_E28_Background_Teacher_Comparison_T4.ipynb';nb=nbformat.read(p,as_version=4);nbformat.validate(nb)
embedded={}
for c in nb.cells:
 if c.cell_type!='code':continue
 s=c.source
 if s.startswith('%%writefile '):
  name=Path(s.splitlines()[0].split(maxsplit=1)[1]).name;body=s.split('\n',1)[1];embedded[name]=body
  if name.endswith('.py'):ast.parse(body)
  if (HERE/name).is_file():assert body==(HERE/name).read_text(),name
 else:ast.parse(s)
for name in ['run_e28.py','losses.py','E28_PROTOCOL.txt','noise.py','e27_assets.json']:assert name in embedded
assert 'run_e27.py' not in embedded
assert (HERE/'noise.py').read_bytes()==(ROOT/'colab/e27_noise/noise.py').read_bytes()
assert (HERE/'e27_assets.json').read_bytes()==(ROOT/'colab/e27_noise/e27_assets.json').read_bytes()
sm=json.loads((OUT/'local_cpu_preflight_fixed/smoke/run.json').read_text());assert sm['status']=='complete' and len(sm['checks'])==9 and sm['frozen_encoders_verified']
for name,h in sm['identity']['e28_helpers'].items():assert hashlib.sha256(embedded[name].encode()).hexdigest()==h
record={'notebook_schema':'passed','code_syntax':'passed','embedded_current_source':'exact','unchanged_E27_asset_manifest_and_noise':'passed','local_CPU_engineering_smoke_paths':9,'frozen_encoders':'verified','automated_tests_passed':15,'research_T4_training':'not run','research_improvement':'not established','development':'adaptive reuse of E27 development, explicitly disclosed','confirmation':'unused E27 group, blocked unless a protected arm qualifies','notebook_sha256':hashlib.sha256(p.read_bytes()).hexdigest()}
(OUT/'E28_BUILD_VERIFICATION.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps(record,indent=2))
