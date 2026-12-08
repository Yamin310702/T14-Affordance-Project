"""Descriptive E21 error audit; no model inference, fitting or threshold changes.

Use fitting objects for diagnosis. Confirmation appears only in an aggregate
accounting table for the existing locked method. Examples are deterministic
high-error fitting views, not random or representative performance estimates.
"""
from pathlib import Path
import csv, hashlib, json, os, pickle, sys, tempfile
import numpy as np
if sys.version_info >= (3,13) and int(np.__version__.split('.')[0]) < 2:
 raise RuntimeError('Use the project Python 3.10 environment; NumPy 1.x is unsupported on Python 3.13+.')
from scipy.spatial import cKDTree
os.environ.setdefault('MPLCONFIGDIR',str(Path(tempfile.gettempdir())/'t14-e21-mpl-cache'))
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/'colab/e21'))
from metrics import LABELS, sha
from decision import predict
OUT=Path(__file__).resolve().parent
EVIDENCE=ROOT/'research_archive/2026-11-15/E21_colab_T4_development/evidence'
ASSETS=ROOT/'output/e21/T14-E21-assets'
ERRORS=['correct_background','correct_action','background_false_alarm','wrong_action','missed_foreground']
COLORS=['#d4d8dd','#21867a','#9a54c7','#d24c52','#eb9c32']

def dump(p,value):p.write_text(json.dumps(value,indent=2)+'\n')
def write_csv(path,rows):
 with path.open('w',newline='') as f:
  w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def error_kind(gt,pr):
 e=np.zeros(len(gt),dtype=np.uint8)
 e[(gt<18)&(pr==gt)]=1
 e[(gt==18)&(pr<18)]=2
 e[(gt<18)&(pr<18)&(pr!=gt)]=3
 e[(gt<18)&(pr==18)]=4
 return e

def budget(cache,thresholds):
 gt=cache['gt'];base=predict(cache['margin'],cache['foreground'],[0]*18);adj=predict(cache['margin'],cache['foreground'],thresholds)
 eb,ea=error_kind(gt,base),error_kind(gt,adj);removed=(base<18)&(adj==18)
 result={'points':len(gt),'baseline':dict(zip(ERRORS,np.bincount(eb,minlength=5).tolist())),
         'locked':dict(zip(ERRORS,np.bincount(ea,minlength=5).tolist())),
         'removed':{'correct_action':int(np.sum(removed&(eb==1))),
                    'background_false_alarm':int(np.sum(removed&(eb==2))),
                    'wrong_action':int(np.sum(removed&(eb==3)))}}
 assert sum(result['baseline'].values())==sum(result['locked'].values())==len(gt)
 assert sum(result['removed'].values())==int(removed.sum())
 assert np.all((adj==18)|(adj==base))
 return result,base,adj,eb,ea

def neighborhood(xyz,gt,base,eb):
 # Fixed 16 neighbors, excluding the point itself. Smallest label wins a tie.
 # This is a descriptive probe, not a selected or validated new predictor.
 _,idx=cKDTree(xyz).query(xyz,k=17)
 neighbors=np.array([r[r!=i][:16] for i,r in enumerate(idx)])
 votes=np.zeros((len(xyz),19),dtype=np.int16)
 for c in range(19):votes[:,c]=np.sum(base[neighbors]==c,axis=1)
 majority=votes.argmax(1)
 agreement=votes[np.arange(len(xyz)),base]/16
 # GT-local purity only measures how often the annotation boundary is nearby.
 gt_agree=np.mean(gt[neighbors]==gt[:,None],axis=1)
 result={}
 for label,mask in [('background_false_alarm',eb==2),('wrong_action',eb==3),('missed_foreground',eb==4),('correct_action',eb==1),('correct_background',eb==0)]:
  result[label+'_points']=int(mask.sum())
  result[label+'_majority_matches_gt']=int(np.sum(mask&(majority==gt)))
  result[label+'_majority_changes_correct_to_wrong']=int(np.sum(mask&(majority!=gt))) if label.startswith('correct_') else 0
  result[label+'_low_prediction_agreement']=int(np.sum(mask&(agreement<.5)))
  result[label+'_interior_gt_purity_90pct']=int(np.sum(mask&(gt_agree>=.9)))
 return result

def render_case(case,index):
 xyz,gt,base,adj,eb,ea=[case[k] for k in ['xyz','gt','base','adj','eb','ea']]
 xyz=xyz-xyz.mean(0);xyz=xyz/max(np.linalg.norm(xyz,axis=1))
 label_colors=np.array([plt.get_cmap('tab20')(i) for i in range(19)])
 label_colors[18]=matplotlib.colors.to_rgba('#d4d8dd')
 changes=np.zeros(len(gt),dtype=np.uint8)
 removed=(base<18)&(adj==18)
 changes[removed&(eb==2)]=1
 changes[removed&(eb==3)]=2
 changes[removed&(eb==1)]=3
 change_colors=np.array(['#d4d8dd','#21867a','#617dc2','#d89119'])
 fig=plt.figure(figsize=(18,5.4),facecolor='white')
 panels=[('Ground truth',label_colors[gt]),('Baseline',label_colors[base]),('Global b = 0.5',label_colors[adj]),('Baseline error types',np.array(COLORS)[eb]),('What rejection removed',change_colors[changes])]
 limit=max(np.ptp(xyz,axis=0).max()/2,.1)*1.06
 center=(xyz.max(0)+xyz.min(0))/2
 for i,(title,colors) in enumerate(panels):
  ax=fig.add_subplot(1,5,i+1,projection='3d')
  ax.scatter(*xyz.T,c=colors,s=7,depthshade=False,edgecolors='none',rasterized=True)
  ax.set(xlim=(center[0]-limit,center[0]+limit),ylim=(center[1]-limit,center[1]+limit),zlim=(center[2]-limit,center[2]+limit))
  ax.set_box_aspect((1,1,1));ax.view_init(elev=22,azim=-60);ax.set_axis_off();ax.set_title(title,fontsize=11,pad=0,color='#223047')
 fig.suptitle(f"{index:02d}  {case['kind'].replace('_',' ').title()} | {case['category']} | {case['view_id']}",x=.03,ha='left',fontsize=15,color='#223047',y=.98)
 present=sorted(set(gt.tolist())|set(base.tolist())|set(adj.tolist()))
 handles=[Line2D([0],[0],marker='o',linestyle='',color=label_colors[c],label=(LABELS+['none'])[c],markersize=6) for c in present]
 fig.legend(handles=handles,loc='lower left',bbox_to_anchor=(.03,.12),ncol=min(len(handles),9),frameon=False,fontsize=9)
 error_handles=[Line2D([0],[0],marker='o',linestyle='',color=COLORS[i],label=ERRORS[i].replace('_',' '),markersize=6) for i in [2,3,4]]
 fig.legend(handles=error_handles,loc='lower left',bbox_to_anchor=(.03,.066),ncol=3,frameon=False,fontsize=9)
 fig.text(.03,.035,'Removal panel: green = background FP removed; blue = wrong action removed; gold = correct action lost; gray = unchanged.',fontsize=9,color='#46536a')
 fig.text(.03,.008,f"Shape: {case['shape_id']} | baseline FP-on-background: {int((eb==2).sum())} | wrong-action points: {int((eb==3).sum())} | correct-action points lost: {int(np.sum(removed&(eb==1)))}",fontsize=8,color='#46536a')
 fig.subplots_adjust(left=.01,right=.99,bottom=.23,top=.86,wspace=.02)
 target=OUT/f"case_{index:02d}_{case['kind']}.png";fig.savefig(target,dpi=160,facecolor='white');plt.close(fig)
 return target.name

def main():
 verification=json.loads((ROOT/'output/e21/E21_T4_Verification.json').read_text())
 assert verification['status']=='verified'
 manifest=json.loads((ASSETS/'subset_manifest.json').read_text())
 lock=json.loads((EVIDENCE/'results/selection/run.json').read_text());thresholds=lock['winner']['thresholds']
 assert thresholds==[.5]*18
 phase_budgets={};fit_cache=None
 for phase in ['fit','selection','confirmation']:
  folder=EVIDENCE/f'results/{phase}/cache';record=json.loads((folder/'run.json').read_text())
  assert sha(folder/'cached_margins.npz')==record['cache_sha256']
  with np.load(folder/'cached_margins.npz',allow_pickle=False) as z:cache={k:z[k] for k in z.files}
  assert cache['shape_ids'].tolist()==manifest['splits'][phase]['shape_ids']
  phase_budgets[phase]=budget(cache,thresholds)[0]
  if phase=='fit':fit_cache=cache
 expected=json.loads((ROOT/'colab/e21/assets_expected.json').read_text())
 data=ASSETS/'fit/data/partial_view_train_data.pkl'
 assert sha(data)==expected['fit/data/partial_view_train_data.pkl']['sha256']
 with data.open('rb') as f:raw=pickle.load(f) # Trusted locally prepared, hash-verified input.
 byid={str(r['shape_id']):r for r in raw}
 gt=fit_cache['gt'];_,base,adj,eb,ea=budget(fit_cache,thresholds)
 cm=np.bincount(gt.astype(np.int64)*19+base,minlength=361).reshape(19,19)
 wrong=cm[:18,:18].copy();np.fill_diagonal(wrong,0)
 pairs=sorted([(int(wrong[i,j]),i,j) for i in range(18) for j in range(18) if i!=j],reverse=True)
 pairrows=[{'ground_truth':LABELS[i],'predicted':LABELS[j],'points':n} for n,i,j in pairs if n]
 write_csv(OUT/'foreground_confusions.csv',pairrows)
 viewrows=[];neighbors_total={};stored={}
 for oi,sid in enumerate(fit_cache['shape_ids'].tolist()):
  obj=byid[sid];start,end=fit_cache['offsets'][oi:oi+2];offset=start
  for view_id,view in obj['partial'].items():
   n=len(view['label']);sl=slice(offset,offset+n);offset+=n
   vgt=np.asarray(view['label']).ravel().astype(np.uint8)
   np.testing.assert_array_equal(gt[sl],vgt)
   vbase,vadj,veb,vea=base[sl],adj[sl],eb[sl],ea[sl]
   xyz=np.asarray(view['coordinate'],dtype=np.float64)
   removed=(vbase<18)&(vadj==18)
   present=np.bincount(vgt,minlength=19)>0
   spill=(veb==2)&present[vbase]
   stats=neighborhood(xyz,vgt,vbase,veb)
   for k,v in stats.items():neighbors_total[k]=neighbors_total.get(k,0)+v
   row={'shape_id':sid,'category':str(obj['semantic class']),'view_id':view_id,'points':n,
        'baseline_background_fp':int((veb==2).sum()),'spillover_into_background_for_present_action':int(spill.sum()),
        'baseline_wrong_action':int((veb==3).sum()),'baseline_missed_foreground':int((veb==4).sum()),
        'correct_action_removed':int((removed&(veb==1)).sum()),
        'background_fp_removed':int((removed&(veb==2)).sum()),'wrong_action_removed':int((removed&(veb==3)).sum()),
        'foreground_gt_points':int((vgt<18).sum()),'foreground_correct_baseline':int((veb==1).sum()),**stats}
   viewrows.append(row)
   stored[(sid,view_id)]={'xyz':xyz,'gt':vgt,'base':vbase,'adj':vadj,'eb':veb,'ea':vea,**{k:row[k] for k in ['shape_id','category','view_id']}}
  assert offset==end
  if (oi+1)%100==0:print(f'Fitting neighborhood audit: {oi+1}/600 objects',flush=True)
 assert len(viewrows)==2400
 write_csv(OUT/'fitting_view_errors.csv',viewrows)
 definitions=[('region_spillover','spillover_into_background_for_present_action'),('wrong_action','baseline_wrong_action'),('correct_region_removed','correct_action_removed')]
 chosen=[];used=set()
 for kind,key in definitions:
  ranked=sorted(viewrows,key=lambda r:(-r[key],r['shape_id'],r['view_id']))
  categories=set();taken=0
  for r in ranked:
   if r['shape_id'] in used or r['category'] in categories or r[key]==0:continue
   used.add(r['shape_id']);categories.add(r['category']);taken+=1
   case=dict(stored[(r['shape_id'],r['view_id'])],kind=kind)
   picture=render_case(case,len(chosen)+1)
   chosen.append({'kind':kind,'ranking_metric':key,'ranking_value':r[key],'figure':picture,
                  **{k:r[k] for k in ['shape_id','category','view_id','baseline_background_fp','baseline_wrong_action','correct_action_removed']}})
   if taken==2:break
 # Error budget chart includes confirmation only as fixed-method accounting.
 fig,axes=plt.subplots(1,2,figsize=(11,4.4),facecolor='white')
 b=phase_budgets['confirmation'];total=b['points']
 for i,(title,key) in enumerate([('Baseline point outcomes','baseline'),('Outcomes after fixed rejection','locked')]):
  values=[100*b[key][e]/total for e in ERRORS]
  axes[i].barh(np.arange(5),values,color=COLORS)
  axes[i].set_yticks(np.arange(5),[e.replace('_',' ') for e in ERRORS]);axes[i].invert_yaxis()
  axes[i].set_xlim(0,60);axes[i].set_xlabel('Percent of all confirmation points');axes[i].set_title(title,fontsize=12)
  axes[i].spines[['top','right']].set_visible(False)
  for y,v in enumerate(values):axes[i].text(v+.5,y,f'{v:.2f}%',va='center',fontsize=9)
 fig.suptitle('E21 error accounting | locked global b = 0.5 | 300 confirmation objects',fontsize=13)
 fig.tight_layout();fig.savefig(OUT/'confirmation_error_budget.png',dpi=170);plt.close(fig)
 write_csv(OUT/'phase_error_budgets.csv',[{'phase':phase,'state':state,**b[state]} for phase,b in phase_budgets.items() for state in ['baseline','locked']])
 summary={'scope':'post-hoc descriptive error analysis; fitting-only neighborhood probe and example selection; no new method fitting or validation',
          'phase_budgets':phase_budgets,'fitting_neighbor_probe':neighbors_total,
          'neighbor_probe_definition':'16 spatial nearest neighbors excluding self; majority over saved baseline predictions; lowest class index wins ties. Descriptive only, not a new calibrated predictor or reported mIoU experiment.',
          'example_selection':'Two highest-count fitting views per error family, different objects and categories within each family; globally unique objects. Deliberately high-error examples, not random or typical cases.',
          'examples':chosen,'top_foreground_confusions':pairrows[:15],
          'provenance':{'selection_record_sha256':sha(EVIDENCE/'results/selection/run.json'),'input_manifest_sha256':sha(ASSETS/'subset_manifest.json'),
                        'source_sha256':sha(Path(__file__)),'python_version':sys.version,'numpy_version':np.__version__,
                        'no_new_model_inference':True,'no_threshold_changes':True}}
 dump(OUT/'error_diagnosis.json',summary)
 print(json.dumps({'phase_budgets':phase_budgets,'fitting_neighbor_probe':neighbors_total,'examples':chosen},indent=2),flush=True)
if __name__=='__main__':main()
