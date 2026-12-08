"""Recover only E28's known negative-development finalization bug.
No model execution, no retraining, no source/identity changes, no confirmation.
"""
import argparse,hashlib,importlib,json,shutil,sys
from pathlib import Path
import numpy as np

def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for x in iter(lambda:f.read(8<<20),b''):h.update(x)
 return h.hexdigest()

def recover(root,tools):
 root=Path(root);tools=Path(tools);file=root/'development/run.json';record=json.loads(file.read_text())
 if record.get('status')=='complete' and 'finalization_recovery' in record:
  print('Already recovered. Winner:',record.get('winner'));return record
 if record.get('status')!='failed' or 'NameError' not in record.get('traceback','') or "dev" not in record.get('error',''):raise ValueError('Not the known E28 dev finalization error; leave records unchanged')
 sys.path.insert(0,str(tools));r=importlib.import_module('run_e28')
 for field,base in [('helpers',tools),('e28_helpers',tools)]:
  for name,h in record['identity'][field].items():
   if sha(base/name)!=h:raise ValueError('Recorded source changed: '+name+'; do not replace the original runner')
 trainfile=root/'train/run.json';train=json.loads(trainfile.read_text())
 if train['status']!='complete' or train['identity']!=record['identity'] or sha(trainfile)!=record['training_record_sha256']:raise ValueError('Training lock mismatch')
 if len(train['checkpoints'])!=27:raise ValueError('Expected all 27 checkpoints')
 for ck in train['checkpoints'].values():
  if sha(root/'train'/ck['name'])!=ck['sha256']:raise ValueError('Checkpoint changed: '+ck['name'])
 manifest=json.loads((root/'split_manifest.json').read_text())
 if sha(root/'split_manifest.json')!=record['identity']['manifest']:raise ValueError('Manifest changed')
 tables=record['results'];expected_names={'baseline','e24_fixed'}|{r.key(m,e,b) for m in r.METHODS for e in r.EPOCHS for b in r.OFFSETS}
 if set(tables)!=set(r.CONDITIONS) or record['objects']!=400:raise ValueError('Incomplete development conditions')
 for cond in r.CONDITIONS:
  folder=root/'development'/cond;ev=record['evidence'][cond]
  for name in ('predictions','paired_counts'):
   if sha(folder/(name+'.npz'))!=ev[name+'_sha256']:raise ValueError('Evidence hash changed')
  with np.load(folder/'predictions.npz',allow_pickle=False) as pred,np.load(folder/'paired_counts.npz',allow_pickle=False) as stored:
   if pred['shape_ids'].tolist()!=manifest['splits']['development']['shape_ids'] or not np.array_equal(pred['shape_ids'],stored['shape_ids']):raise ValueError('Object IDs changed')
   gt=pred['gt']
   if gt.shape!=(400,8192) or gt.max()>18 or set(tables[cond])!=expected_names:raise ValueError('Incomplete prediction table')
   for name in expected_names:
    pp=pred[name]
    if pp.shape!=gt.shape or pp.max()>18:raise ValueError('Invalid point predictions')
    ct=np.stack([r.ref.counts(y,z) for y,z in zip(gt,pp)])
    np.testing.assert_array_equal(ct,stored[name])
    score=r.fixed_score(ct.sum(0));tab=tables[cond][name]
    np.testing.assert_allclose(score,[tab[k] for k in ('miou_18','background_point_fpr','any_foreground_recall')],atol=1e-14,rtol=0)
  print('Verified saved predictions/counts/metrics:',cond,flush=True)
 chosen,qualified,winner=r.select(tables)
 if chosen!=record['selected_candidates'] or qualified!=record['qualified'] or winner!=record['winner']:raise ValueError('Selection lock changed')
 if winner is not None:raise ValueError('This recovery is limited to negative development; positive recovery needs separate verification')
 if (root/'confirmation').exists():raise ValueError('Unexpected confirmation folder; inspect before recovering')
 backup=file.with_name('run.failed-finalization.original.json')
 if backup.exists():raise FileExistsError('Recovery backup already exists; inspect before proceeding')
 shutil.copy2(file,backup)
 script=Path(__file__).resolve();copy=root/'code/recover_development.py'
 if script!=copy.resolve():shutil.copy2(script,copy)
 fixed=dict(record);fixed.pop('error',None);fixed.pop('traceback',None)
 fixed.update(status='complete',finalization_recovery={'reason':'Development completed, then confirmation-only block was incorrectly reached due to indentation. No scores or selection rules changed.','original_failed_record_sha256':sha(backup),'recovery_script_sha256':sha(copy),'predictions_counts_metrics_and_selection_verified':True,'confirmation':'not run; no qualifying protected method'})
 r.ref.save_json(file,fixed)
 print('Development recovered. Qualified:',qualified,'Winner:',winner,flush=True)
 print('STOP before confirmation. No retraining or model inference was performed.',flush=True)
 return fixed
if __name__=='__main__':
 p=argparse.ArgumentParser(description=__doc__);p.add_argument('--run',required=True,type=Path);p.add_argument('--tools',type=Path,default=Path('/content/T14-e28-tools'));a=p.parse_args();recover(a.run,a.tools)
