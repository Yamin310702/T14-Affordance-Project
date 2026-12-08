"""Summarize real execution status and comparable Mac/CUDA score-map differences."""
import argparse,csv,json
from pathlib import Path
import numpy as np
from launch import OUTPUTS,ARCHIVE

def arrays_compare(mac,cuda):
 a=np.load(mac);b=np.load(cuda);shared=sorted(set(a.files)&set(b.files))
 geometry=[k for k in shared if 'xyz' in k or k.endswith('gt') or k in ['ground_truth','labels']]
 if not geometry:return {'status':'not_compared','reason':'No shared point-coordinate/label arrays to verify ordering.'}
 for key in geometry:
  if a[key].shape!=b[key].shape or not np.allclose(a[key],b[key],atol=1e-7,rtol=1e-7):
   return {'status':'blocked','reason':'Input/label array mismatch: '+key}
 rows=[]
 for key in shared:
  if key in geometry:continue
  av,bv=a[key],b[key]
  if av.shape==bv.shape and av.dtype.kind in 'fi' and bv.dtype.kind in 'fi':
   if not np.isfinite(av).all() or not np.isfinite(bv).all():
    rows.append({'key':key,'status':'nonfinite'});continue
   d=np.abs(av.astype(float)-bv.astype(float))
   rows.append({'key':key,'status':'compared','max_absolute_difference':float(d.max()),'mean_absolute_difference':float(d.mean()),'allclose_1e5':bool(np.allclose(av,bv,atol=1e-5,rtol=1e-5))})
 return {'status':'compared','verified_geometry_keys':len(geometry),'arrays':rows}

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args()
 w=a.workspace;paths=json.loads((w/'paths.json').read_text());project=Path(paths['project']);pilot=Path(paths['pilot'])
 rows=[];maps={}
 for report in sorted((w/'task_reports').glob('*.json')) if (w/'task_reports').exists() else []:
  r=json.loads(report.read_text());rows.append({'task':r['task'],'status':r['status'],'returncode':r.get('returncode'),
            'elapsed_wall_seconds':r.get('elapsed_wall_seconds'),'log':str(w/'logs'/(r['task']+'.log'))})
  key=r['task']
  if r['status']=='complete' and key in ARCHIVE:
   old=project/'research_archive'/Path(ARCHIVE[key]).parent;new=(pilot/OUTPUTS[key]).parent
   for fname in ['predictions.npz','per_object_heatmaps.npz','calibration_predictions.npz']:
    if (old/fname).exists() and (new/fname).exists():maps[key]=arrays_compare(old/fname,new/fname)
 (w/'execution_summary.json').write_text(json.dumps(rows,indent=2)+'\n')
 (w/'score_map_comparison.json').write_text(json.dumps(maps,indent=2)+'\n')
 if rows:
  with (w/'execution_summary.csv').open('w',newline='') as f:
   writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
 print(json.dumps(rows,indent=2))
 print('No report means not run. A status of complete validates execution, not equality with Mac results.')
