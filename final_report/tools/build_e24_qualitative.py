"""Descriptive final-presentation figures from fixed E24 predictions; no fitting."""
from pathlib import Path
import argparse, csv, hashlib, json, os, pickle
os.environ.setdefault('MPLCONFIGDIR','/tmp/t14-final-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[2]
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data',type=Path,required=True,help='Official partial_view_val_data.pkl (verified before loading)')
parser.add_argument('--evidence',type=Path,required=True,help='Original E24 partial-run folder containing run.json and predictions.npz')
parser.add_argument('--output',type=Path,required=True,help='New output directory for the figure PNGs and verification records')
a=parser.parse_args()
DATA=a.data.resolve()
E=a.evidence.resolve()
OUT=a.output.resolve()
if OUT.exists():
 raise FileExistsError('Use a new --output directory so existing evidence is preserved: '+str(OUT))
OUT.mkdir(parents=True)

LABELS=['grasp','contain','lift','openable','layable','sittable','support','wrap_grasp','pourable','move','displaY','pushable','pull','listen','wear','press','cut','stab','none']
def sha(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
spec=json.loads((ROOT/'colab/e24/recall/official_validation/official_assets.json').read_text())['data/partial_view_val_data.pkl']
assert DATA.stat().st_size==spec['bytes'] and sha(DATA)==spec['sha256']
rec=json.loads((E/'run.json').read_text())
assert sha(E/'predictions.npz')==rec['predictions_sha256']
with np.load(E/'predictions.npz',allow_pickle=False) as z:cache={k:z[k] for k in z.files}
# Locally prepared input, verified against the official-run asset manifest before unpickling.
with DATA.open('rb') as f:raw=pickle.load(f)
byid={str(r['shape_id']):r for r in raw}
colors=np.array([plt.get_cmap('tab20')(i) for i in range(19)])
colors[18]=matplotlib.colors.to_rgba('#d7dce2')
metrics=[]
for name in ['baseline','epoch10_offset0','e24_epoch10_offset0.5']:
 gt=cache['gt'].ravel(); pr=cache[name].ravel()
 cm=np.bincount(gt.astype(np.int64)*19+pr,minlength=361).reshape(19,19)
 tp=np.diag(cm);union=cm.sum(0)+cm.sum(1)-tp
 metrics.append({'condition':name,'miou_percent':float(np.mean(np.divide(tp,union,out=np.zeros(19),where=union>0)[:18])*100),'background_fpr_percent':float(cm[18,:18].sum()/cm[18].sum()*100),'foreground_recall_percent':float(cm[:18,:18].sum()/cm[:18].sum()*100)})
with (OUT/'E24_Official_Ablation.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(metrics[0]));w.writeheader();w.writerows(metrics)
rows=[];views={}
for oi,sid in enumerate(cache['shape_ids'].tolist()):
 obj=byid[sid];n=0
 for vi,(vid,v) in enumerate(obj['partial'].items()):
  sl=slice(n,n+len(v['label']));n=sl.stop
  gt=cache['gt'][oi,sl];b=cache['baseline'][oi,sl];u=cache['epoch10_offset0'][oi,sl];p=cache['e24_epoch10_offset0.5'][oi,sl]
  np.testing.assert_array_equal(gt,np.asarray(v['label']).ravel().astype(np.uint8))
  fg=gt<18;bg=~fg
  entry={'shape_id':sid,'view_id':str(vid),'category':str(obj['semantic class']),
   'correct_action_gain':int(np.sum(fg&(p==gt))-np.sum(fg&(b==gt))),
   'background_fp_removed_net':int(np.sum(bg&(b<18))-np.sum(bg&(p<18))),
   'foreground_recovered_by_offset':int(np.sum(fg&(u==18)&(p==gt))),
   'baseline_correct_action':int(np.sum(fg&(b==gt))),'e24_correct_action':int(np.sum(fg&(p==gt))),
   'baseline_background_fp':int(np.sum(bg&(b<18))),'e24_background_fp':int(np.sum(bg&(p<18)))}
  key=(sid,str(vid));rows.append(entry);views[key]=(oi,sl,v)
 assert n==8192
assert len(rows)==9140
with (OUT/'E24_View_Diagnostics.csv').open('w',newline='') as f:
 w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
# Deterministic extremes, displayed as explanatory examples, never representative estimates.
choices=[];used=set()
for field,reverse,title in [('correct_action_gain',True,'Largest gain in correct action points'),('background_fp_removed_net',True,'Largest net reduction in background alarms'),('foreground_recovered_by_offset',True,'Largest correct foreground recovery from offset'),('correct_action_gain',False,'Largest loss in correct action points')]:
 candidates=sorted(rows,key=lambda r:((-r[field] if reverse else r[field]),r['shape_id'],r['view_id']))
 chosen=next(r for r in candidates if r['shape_id'] not in used)
 used.add(chosen['shape_id']);choices.append((title,chosen))
for index,(title,r) in enumerate(choices,1):
 oi,sl,v=views[(r['shape_id'],r['view_id'])]
 xyz=np.asarray(v['coordinate'],dtype=np.float32);xyz-=xyz.mean(0);xyz/=max(np.linalg.norm(xyz,axis=1))
 gt=cache['gt'][oi,sl];base=cache['baseline'][oi,sl];unshifted=cache['epoch10_offset0'][oi,sl];pred=cache['e24_epoch10_offset0.5'][oi,sl]
 err=np.zeros(len(gt),dtype=np.uint8)
 err[(gt==18)&(pred<18)]=1;err[(gt<18)&(pred<18)&(pred!=gt)]=2;err[(gt<18)&(pred==18)]=3
 ec=np.array(['#d7dce2','#ad60bc','#d05252','#e7a235'])
 fig=plt.figure(figsize=(17,5),facecolor='white')
 panels=[('Ground truth',colors[gt]),('Canonical OpenAD',colors[base]),('Ensemble, no offset',colors[unshifted]),('Locked E24, offset 0.5',colors[pred]),('Remaining E24 errors',ec[err])]
 center=(xyz.max(0)+xyz.min(0))/2;lim=np.ptp(xyz,axis=0).max()*.54
 for i,(label,c) in enumerate(panels,1):
  ax=fig.add_subplot(1,5,i,projection='3d');ax.scatter(*xyz.T,c=c,s=8,depthshade=False,edgecolors='none')
  ax.set(xlim=(center[0]-lim,center[0]+lim),ylim=(center[1]-lim,center[1]+lim),zlim=(center[2]-lim,center[2]+lim))
  ax.set_box_aspect((1,1,1));ax.view_init(elev=22,azim=-60);ax.set_axis_off();ax.set_title(label,fontsize=10,pad=0)
 fig.suptitle(f'{index:02d}  {title} | {r["category"]}',x=.025,ha='left',fontsize=15,y=.98,color='#183247')
 present=sorted(set(gt.tolist())|set(base.tolist())|set(unshifted.tolist())|set(pred.tolist()))
 handles=[Line2D([],[],marker='o',linestyle='',color=colors[c],label=LABELS[c],markersize=6) for c in present]
 fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.02,.12),ncol=9,frameon=False,fontsize=8)
 handles=[Line2D([],[],marker='o',linestyle='',color=ec[i],label=t,markersize=6) for i,t in enumerate(['correct / background','background false alarm','wrong action','missed foreground'])]
 fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.02,.073),ncol=4,frameon=False,fontsize=8)
 fig.text(.025,.045,f'Correct action points: {r["baseline_correct_action"]} -> {r["e24_correct_action"]} | Background FP: {r["baseline_background_fp"]} -> {r["e24_background_fp"]} | Shape {r["shape_id"]} / view {r["view_id"]}',fontsize=8)
 fig.text(.025,.012,'Selected extreme among 9,140 official partial views; illustrative, not typical. Identical coordinates, labels and camera across panels.',fontsize=8,color='#566477')
 fig.subplots_adjust(left=.01,right=.99,bottom=.22,top=.86,wspace=.02)
 name=f'E24_Case_{index:02d}.png';fig.savefig(OUT/name,dpi=170);plt.close(fig);r['figure']=name;r['selection_rule']=title
# Individual metrics retain separate scales; recall is not an optimization target alone.
fig,axs=plt.subplots(1,3,figsize=(12,4.2))
for ax,(key,title) in zip(axs,[('miou_percent','18-action mIoU (%)'),('background_fpr_percent','Background FPR (%)'),('foreground_recall_percent','Foreground recall (%)')]):
 vals=[m[key] for m in metrics];bars=ax.bar(['Canonical','Ensemble\nno offset','E24\noffset 0.5'],vals,color=['#8b9baa','#c5a472','#287f81'],width=.62)
 ax.set_title(title,fontsize=11);ax.set_ylim(0,100 if 'recall' in key else 50);ax.spines[['top','right']].set_visible(False)
 for bar,value in zip(bars,vals):ax.text(bar.get_x()+bar.get_width()/2,value+.6,f'{value:.2f}',ha='center',fontsize=10)
fig.suptitle('The fixed offset recovers foreground recall',fontsize=15,color='#183247')
fig.text(.02,.02,'Same 2,285 objects / 9,140 partial views. Descriptive ablation; exploratory reused validation. No new selection or fitting.',fontsize=8)
fig.tight_layout(rect=(0,.06,1,.93));fig.savefig(OUT/'E24_Official_Ablation.png',dpi=180);plt.close(fig)
record={'status':'verified','new_inference_or_training':False,'dataset_sha256':spec['sha256'],'predictions_sha256':sha(E/'predictions.npz'),'objects_checked':2285,'views_checked':9140,'all_ground_truth_labels_match_raw_dataset':True,'ablation':metrics,'case_selection':'deterministic extremes, distinct objects, same camera; descriptive, not representative','selected_cases':[r for _,r in choices]}
(OUT/'E24_Figure_Verification.json').write_text(json.dumps(record,indent=2)+'\n')
print(json.dumps({'verified_objects':2285,'verified_views':9140,'ablation':metrics,'figures':[r['figure'] for _,r in choices]},indent=2))
