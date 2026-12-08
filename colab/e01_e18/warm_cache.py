"""Create a dedicated offline HF mirror at the four revisions recorded by E07."""
import argparse,json,os
from pathlib import Path
PINS={
 'mikaelaangel/partfield-ckpt':('90b9b1e08b6a12fdcb6ee26b4854a26235e1765f',['model_objaverse.ckpt']),
 'UCSC-VLAA/ViT-L-16-HTxt-Recap-CLIP':('445500e40a7d73d3f9fde2538c18f7799cc54802',None),
 'bert-base-uncased':('86b5e0934494bd15c9632b12f734a8a67f723594',['*.json','vocab.txt','*.model','*.txt']),
 'LHC0312/espresso-3d-reimplementation':('7dcbbb1af72a59f0b939e175627a98f5f5bad148',['espresso3d_affogato_pretrain.safetensors'])}
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--workspace',type=Path,required=True);a=p.parse_args()
 paths=json.loads((a.workspace/'paths.json').read_text());cache=Path(paths['pilot'])/'hf_cache';cache.mkdir(exist_ok=True)
 os.environ['HF_HOME']=str(cache);os.environ['HF_HUB_OFFLINE']='0';os.environ['TRANSFORMERS_OFFLINE']='0'
 from huggingface_hub import snapshot_download
 records=[]
 for repo,(revision,patterns) in PINS.items():
  print('Caching pinned snapshot:',repo,revision,flush=True)
  folder=Path(snapshot_download(repo_id=repo,revision=revision,allow_patterns=patterns,cache_dir=cache/'hub'))
  if folder.name!=revision:raise RuntimeError('Unexpected snapshot identity.')
  # Archived loaders ask for main. Bind main only inside this dedicated mirror to
  # the audited commit, so offline reads cannot drift to a newer remote main.
  refs=folder.parent.parent/'refs';refs.mkdir(exist_ok=True);(refs/'main').write_text(revision)
  records.append({'repo':repo,'revision':revision,'local_snapshot':str(folder),'offline_main_alias':revision})
 (a.workspace/'hf_revision_manifest.json').write_text(json.dumps(records,indent=2)+'\n')
 print('Pinned offline mirror ready.')
