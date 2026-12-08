"""Build a small, deterministic training-only E20 calibration/confirmation package."""
from pathlib import Path
import argparse,collections,hashlib,json,pickle,zipfile
import numpy as np

LABELS=['grasp','contain','lift','openable','layable','sittable','support','wrap_grasp','pourable','move','displaY','pushable','pull','listen','wear','press','cut','stab']
SEED=20261115

def sha(path):
 h=hashlib.sha256()
 with Path(path).open('rb') as f:
  for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
 return h.hexdigest()

def select(rows,n,tag):
 rank=lambda row:hashlib.sha256(f'{SEED}:{tag}:{row["shape_id"]}'.encode()).hexdigest()
 candidates={str(row['shape_id']):row for row in rows}
 presence={sid:set(np.unique(np.concatenate([np.asarray(v['label']).ravel() for v in row['partial'].values()])).astype(int)) & set(range(18)) for sid,row in candidates.items()}
 selected=[];remaining=set(candidates);uncovered=set(range(18))
 while uncovered:
  sid=min(remaining,key=lambda k:(-len(presence[k]&uncovered),rank(candidates[k])))
  if not presence[sid]&uncovered:raise ValueError('Some actions absent from remaining training objects.')
  selected.append(sid);remaining.remove(sid);uncovered-=presence[sid]
 groups=collections.defaultdict(list)
 for sid in remaining:groups[str(candidates[sid]['semantic class'])].append(sid)
 for group in groups.values():group.sort(key=lambda sid:rank(candidates[sid]))
 counts=collections.Counter(str(candidates[sid]['semantic class']) for sid in selected)
 while len(selected)<n:
  available=[cat for cat,group in groups.items() if group]
  if not available:raise ValueError('Not enough training objects.')
  cat=min(available,key=lambda c:(counts[c],c))
  selected.append(groups[cat].pop(0));counts[cat]+=1
 return sorted(selected)

def main():
 p=argparse.ArgumentParser();p.add_argument('--data',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--objects',type=int,default=200);a=p.parse_args()
 a.output.mkdir(parents=True,exist_ok=False)
 with (a.data/'partial_view_train_data.pkl').open('rb') as f:train=pickle.load(f)
 with (a.data/'full_shape_train_data.pkl').open('rb') as f:full=pickle.load(f)
 with (a.data/'full_shape_val_data.pkl').open('rb') as f:val=pickle.load(f)
 ids=[str(r['shape_id']) for r in train];fids=[str(r['shape_id']) for r in full];vids={str(r['shape_id']) for r in val}
 if len(set(ids))!=len(ids) or len(set(fids))!=len(fids):raise ValueError('Duplicate train object IDs.')
 if set(ids)!=set(fids):raise ValueError('Train full/partial object sets differ.')
 if set(ids)&vids:raise ValueError('Official training and validation objects overlap.')
 if any(list(r['affordance'])!=LABELS for r in train+full):raise ValueError('Unexpected action slot order.')
 calibration=select(train,a.objects,'calibration')
 confirmation=select([r for r in train if str(r['shape_id']) not in set(calibration)],a.objects,'confirmation')
 manifest={'seed':SEED,'selection':'label coverage then category-balanced fill; deterministic SHA-256 ranking','training_object_count':len(train),'validation_object_count':len(vids),'train_validation_overlap':0,'calibration_confirmation_overlap':0,'splits':{},'source_files':{name:sha(a.data/name) for name in ['partial_view_train_data.pkl','full_shape_train_data.pkl','full_shape_val_data.pkl']},'scope':'selected official-training objects; not independent of checkpoint training'}
 for split,chosen in [('calibration',calibration),('confirmation',confirmation)]:
  folder=a.output/split/'data';folder.mkdir(parents=True)
  subset=[r for r in train if str(r['shape_id']) in set(chosen)];subset_full=[r for r in full if str(r['shape_id']) in set(chosen)]
  for name,rows in [('partial_view_train_data.pkl',subset),('full_shape_train_data.pkl',subset_full)]:
   with (folder/name).open('wb') as f:pickle.dump(rows,f,protocol=4)
  manifest['splits'][split]={'shape_ids':chosen,'objects':len(chosen),'views':sum(len(r['partial']) for r in subset),'categories':dict(collections.Counter(r['semantic class'] for r in subset)),'files':{str(path.relative_to(a.output)): {'bytes':path.stat().st_size,'sha256':sha(path)} for path in folder.iterdir()}}
 (a.output/'subset_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')
 archive=a.output.with_suffix('.zip')
 with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for path in a.output.rglob('*'):
   if path.is_file():z.write(path,str(Path(a.output.name)/path.relative_to(a.output)))
 print(json.dumps({'training_objects':len(train),'calibration_objects':len(calibration),'confirmation_objects':len(confirmation),'overlap':0,'zip':str(archive),'zip_bytes':archive.stat().st_size},indent=2),flush=True)
if __name__=='__main__':main()
