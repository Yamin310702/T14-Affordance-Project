"""Verify local data/weight identity before exposing pickle/checkpoint files to loaders."""
from pathlib import Path
import argparse,hashlib,json

def verify(root,expected):
 rows=[]
 for rel,spec in expected.items():
  p=Path(root)/rel
  row={'file':rel,'status':'missing'}
  if p.is_file():
   h=hashlib.sha256()
   with p.open('rb') as f:
    for b in iter(lambda:f.read(4*1024*1024),b''):h.update(b)
   row.update(bytes=p.stat().st_size,sha256=h.hexdigest())
   row['status']='match' if row['bytes']==spec['bytes'] and row['sha256']==spec['sha256'] else 'mismatch'
  rows.append(row)
 return rows

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--repo',type=Path,required=True);p.add_argument('--output',type=Path,required=True)
 a=p.parse_args();expected=json.loads(Path(__file__).with_name('assets_expected.json').read_text())
 rows=verify(a.repo,expected);a.output.write_text(json.dumps(rows,indent=2)+'\n')
 for row in rows:print(row['status'],row['file'],flush=True)
 if any(r['status']!='match' for r in rows):raise SystemExit('Asset preflight failed. Copy the same Mac dataset/checkpoints; do not silently substitute files.')
 print('All required external asset identities match the Mac files.')
