"""Run staged E01-E18 adaptations, stop on genuine failures, preserve every log."""
from __future__ import annotations
import argparse,csv,hashlib,json,os,subprocess,sys,time,traceback
from pathlib import Path

OUTPUTS={'E06':'espresso_cuda_check.json','E07':'espresso_real/run.json','E08':'query_sensitivity/run.json',
 'E09':'multobject_query_sensitivity/run.json','E10':'heldout_query_sensitivity/run.json','E11':'grab_query_sensitivity/run.json',
 'E12':'multiaffordance_prompt_study/run.json','E13':'E13_confirmation/run.json','E14':'E14_mixed_presence/run.json',
 'E15':'E15_threshold_calibration/run.json','E16':'E16_operating_point/run.json'}
SCRIPTS={'E06':'test_espresso_device.py','E07':'run_espresso_real.py','E08':'run_query_sensitivity.py',
 'E09':'run_multobject_query_sensitivity.py','E10':'run_heldout_query_sensitivity.py','E11':'run_grab_query_sensitivity.py',
 'E12':'run_multiaffordance_prompt_study.py','E13':'run_e13_confirmation.py','E14':'run_e14_mixed_presence.py',
 'E15':'run_e15_threshold_calibration.py','E16':'run_e16_operating_point.py'}
ARCHIVE={'E07':'2026-10-05/E07_espresso_pretrained_single_case/run.json',
 'E08':'2026-10-08/E08_query_sensitivity/run.json','E09':'2026-10-08/E09_multobject_query_sensitivity/run.json',
 'E10':'2026-10-08/E10_heldout_query_sensitivity/run.json','E11':'2026-10-11/E11_grab_query_sensitivity/run.json',
 'E12':'2026-10-11/E12_multiaffordance_prompt_study/run.json','E13':'2026-10-11/E13_heldout_prompt_confirmation/run.json',
 'E14':'2026-10-11/E14_mixed_presence/run.json','E15':'2026-10-11/E15_threshold_calibration/run.json',
 'E16':'2026-10-11/E16_operating_point/run.json'}

def run_process(command,log,cwd,env):
 with Path(log).open('w') as f:
  f.write('COMMAND: '+repr(list(map(str,command)))+'\n');f.flush()
  proc=subprocess.Popen(list(map(str,command)),cwd=cwd,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
  for line in proc.stdout:print(line,end='',flush=True);f.write(line);f.flush()
  return proc.wait()

def object_keys(meta):
 def walk(x):
  if isinstance(x,dict):
   if 'shape_id' in x:return [str(x['shape_id'])]
   return sum((walk(v) for v in x.values()),[])
  if isinstance(x,list):return sum((walk(v) for v in x),[])
  return []
 return sorted(walk(meta.get('objects',meta.get('test_objects',[]))))

def compare_run(old,new):
 """Compare frozen object manifests and metric rows; flag changes, never revise prompts."""
 a=object_keys(old);b=object_keys(new)
 result={'same_object_manifest':a==b if a or b else None,'mac_object_entries':len(a),'cuda_object_entries':len(b)}
 for field in ['queries','query_conditions','affordances','prompts']:
  if field in old and field in new:result['same_'+field]=old[field]==new[field]
 for field in ['mean_metrics','metrics']:
  if isinstance(old.get(field),list) and isinstance(new.get(field),list):
   def index(rows):return {tuple(str(r.get(k,'')) for k in ('affordance','condition','name')):r for r in rows}
   oi,ni=index(old[field]),index(new[field]);d=[]
   for k in sorted(oi.keys()&ni.keys()):
    for metric in ['aiou','auc','sim','mae','iou_at_05']:
     av,bv=oi[k].get(metric),ni[k].get(metric)
     if isinstance(av,(int,float)) and isinstance(bv,(int,float)):
      d.append({'key':k,'metric':metric,'mac':av,'cuda':bv,'cuda_minus_mac':bv-av})
   result['metric_differences']=d;break
 if 'summary' in old and 'summary' in new:
  result['vocabulary_metric_differences']=[]
  for condition,av in old['summary'].items():
   if condition not in new['summary']:continue
   for field in ['miou_19_including_none','miou_18_excluding_none','point_accuracy']:
    if field in av and field in new['summary'][condition]:
     result['vocabulary_metric_differences'].append({'condition':condition,'metric':field,'mac':av[field],'cuda':new['summary'][condition][field],'cuda_minus_mac':new['summary'][condition][field]-av[field]})
 if 'per_affordance_summary' in old and 'per_affordance_summary' in new:
  by={r['affordance']:r for r in new['per_affordance_summary']}
  result['transfer_metric_differences']=[]
  for r in old['per_affordance_summary']:
   for condition,av in r['conditions'].items():
    bv=by[r['affordance']]['conditions'][condition]
    for field in ['global_iou','mean_positive_shape_iou','mean_positive_shape_auc','mean_negative_false_positive_fraction','negative_shape_any_alarm_rate']:
     if isinstance(av.get(field),(int,float)) and isinstance(bv.get(field),(int,float)):
      result['transfer_metric_differences'].append({'affordance':r['affordance'],'condition':condition,'metric':field,'mac':av[field],'cuda':bv[field],'cuda_minus_mac':bv[field]-av[field]})
 return result

def tasks(paths,tools):
 w=Path(paths['workspace']);pilot=Path(paths['pilot']);replay=Path(paths['replay']);repo=Path(paths['openad'])
 out=w/'results';out.mkdir(exist_ok=True)
 driver=tools/'openad_rerun.py';plan=[]
 def add(key,cmd,runfile,depends=()):plan.append({'key':key,'command':cmd,'runfile':runfile,'depends':list(depends)})
 def od(key,exp,split='partial',batch=1,device='cuda',depends=()):
  dest=out/key
  add(key,[sys.executable,driver,'--repo',repo,'--output',dest,'--experiment',exp,'--split',split,'--batch-size',str(batch),'--device',device],dest/'run.json',depends)
 od('E01_partial','E01',batch=16);od('E01_full','E01',split='full',batch=16)
 od('E02_sample452','E02');od('E03_cpu_sample452','E03',device='cpu');od('E04_cuda_analogue','E04');od('E05','E05')
 deps={'E07':['E06'],'E08':['E07'],'E09':['E07'],'E10':['E09'],'E11':['E09','E10'],
       'E12':['E09','E10','E11'],'E13':['E09','E10','E11','E12'],'E14':['E09','E10','E11','E12','E13'],
       'E15':['E13','E14'],'E16':['E09','E10','E11','E12','E13','E14','E15']}
 for exp,script in SCRIPTS.items():
  cmd=[sys.executable,pilot/script]
  if exp=='E06':cmd+=['--device','cuda']
  if exp=='E16':cmd+=['--require-cuda']
  add(exp,cmd,pilot/OUTPUTS[exp],deps.get(exp,()))
 for split in ['partial','full']:
  folder=out/'E17'
  add('E17_'+split,[sys.executable,pilot/'run_seen_query_comparison.py','--split',split,'--batch-size','4','--threads','4','--device','cuda','--output-dir',folder],folder/(split+'_validation')/'run.json')
 add('E18',[sys.executable,pilot/'run_e18_openad_prompt_transfer.py','--device','cuda','--output-dir',out/'E18'],out/'E18/run.json')
 return plan

def main():
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);p.add_argument('--only',default='');p.add_argument('--list',action='store_true');a=p.parse_args()
 w=a.workspace.resolve();paths=json.loads((w/'paths.json').read_text());pilot=Path(paths['pilot']);tools=Path(__file__).resolve().parent
 plan=tasks(paths,tools)
 if a.list:
  print('\n'.join(t['key'] for t in plan));return
 import torch
 if not torch.cuda.is_available():raise RuntimeError('T4 CUDA is unavailable. Select GPU runtime; no fallback or NVML mock.')
 if 'T4' not in torch.cuda.get_device_name(0):raise RuntimeError('This comparison requests a T4; current GPU is '+torch.cuda.get_device_name(0))
 logs=w/'logs';logs.mkdir(exist_ok=True);reports=w/'task_reports';reports.mkdir(exist_ok=True)
 env=os.environ.copy();env.update(HF_HOME=str(pilot/'hf_cache'),HF_HUB_OFFLINE='1',TRANSFORMERS_OFFLINE='1',PYTHONUNBUFFERED='1',OPENAD_REPO=paths['openad'],OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONPATH=str(tools)+os.pathsep+str(pilot))
 selected=set(a.only.split(',')) if a.only else {t['key'] for t in plan}
 unknown=selected-{t['key'] for t in plan}
 if unknown:raise ValueError('Unknown tasks: '+str(unknown))
 lookup={t['key']:t for t in plan}
 for t in plan:
  key=t['key']
  if key not in selected:continue
  report=reports/(key+'.json')
  if report.exists():
   old=json.loads(report.read_text())
   if old['status']=='complete':print(key+': previously complete; skipping');continue
   raise RuntimeError(key+' has a prior failed/incomplete report. Inspect it and use a new workspace for a clean retry.')
  for dep in t['depends']:
   rp=reports/(dep+'.json')
   if not rp.exists() or json.loads(rp.read_text())['status']!='complete':
    raise RuntimeError(key+' requires completed CUDA rerun '+dep+'. Run in listed order; never substitute archived Mac predictions.')
  if Path(t['runfile']).exists():raise FileExistsError('Refusing to overwrite '+str(t['runfile']))
  meta={'task':key,'status':'running','device':'cpu' if key=='E03_cpu_sample452' else 'cuda','command':list(map(str,t['command'])),'start_time_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())}
  report.write_text(json.dumps(meta,indent=2)+'\n');started=time.monotonic()
  rc=run_process(t['command'],logs/(key+'.log'),w,env)
  meta.update(returncode=rc,elapsed_wall_seconds=time.monotonic()-started)
  if Path(t['runfile']).exists():
   native=json.loads(Path(t['runfile']).read_text());meta['native_status']=native.get('status');meta['result_record']=str(t['runfile'])
   complete=native.get('status') in ['complete','passed']
   archived_rel=ARCHIVE.get(key)
   if key.startswith('E17_'):archived_rel='2026-10-11/seen_query_comparison/'+key.split('_')[1]+'_validation/run.json'
   if key=='E18':archived_rel='2026-10-11/E18_openad_prompt_transfer/run.json'
   if archived_rel:
    archived=Path(paths['project'])/'research_archive'/archived_rel
    if archived.exists():meta['comparison']=compare_run(json.loads(archived.read_text()),native)
  else:complete=False
  meta['status']='complete' if rc==0 and complete else 'failed'
  report.write_text(json.dumps(meta,indent=2)+'\n')
  if meta['status']!='complete':raise RuntimeError(key+' failed. Read '+str(logs/(key+'.log'))+'. No later tasks were started.')
 print('Requested tasks complete. Save the entire workspace before the Colab runtime disconnects.')
if __name__=='__main__':main()
