"""CPU-only charts and LaTeX tables from bundled, verified CSVs."""
from pathlib import Path
import os,csv
os.environ.setdefault('MPLCONFIGDIR','/tmp/t14-report-mpl')
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
B=Path(__file__).resolve().parents[1];T=B/'02_tables';F=B/'03_figures';L=T/'latex';F.mkdir(exist_ok=True);L.mkdir(exist_ok=True)
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.dpi':250})
def rows(name):
 with (T/name).open() as f:return list(csv.DictReader(f))
def save(fig,name):
 for ext in ['pdf','png']:fig.savefig(F/(name+'.'+ext),bbox_inches='tight',facecolor='white')
 plt.close(fig)
def esc(s):
 for a,b in [('_',r'\_'),('%',r'\%'),('&',r'\&')]:s=str(s).replace(a,b)
 return s
def table(name,headers,data,caption):
 col='l'+'r'*(len(headers)-1)
 s='\\begin{table*}[t]\n\\centering\\small\n\\begin{tabular}{'+col+'}\n\\toprule\n'
 s+=' & '.join(headers)+r' \\'+'\n\\midrule\n'
 s+='\n'.join(' & '.join(esc(v) for v in row)+r' \\' for row in data)
 s+='\n\\bottomrule\n\\end{tabular}\n\\caption{'+caption+'}\n\\label{tab:'+name.lower()+'}\n\\end{table*}\n'
 (L/(name+'.tex')).write_text(s)
off=rows('Table01_Official_Validation_Percent.csv');part=[r for r in off if r['scope']=='partial']
get=lambda r,k:float(r[k])
for split in ['partial','full']:
 rr=[r for r in off if r['scope']==split]
 table('Official_'+split,['Method','mIoU18 (\\%)','BG FPR (\\%)','FG recall (\\%)'],[[r['method']]+[f'{get(r,k):.2f}' for k in ['miou_18','background_point_fpr','any_foreground_recall']] for r in rr],f'{split.capitalize()} official-validation comparison on 2,285 objects. Partial: 9,140 views; full: 2,285 clouds. Identical data and canonical queries within each scope; reused validation, exploratory. Model complexity and training budgets differ; cost is reported separately.')
prompt=rows('Table00_E19_Proposal_Comparison_Percent.csv')
table('E19_Proposal',['Query condition','mIoU18 (\\%)','BG FPR (\\%)','FG recall (\\%)'],[[r['condition']]+[f'{get(r,k):.2f}' for k in ['miou_18_percent','background_point_fpr_percent','foreground_recall_percent']] for r in prompt if r['scope']=='partial'],'E19 original proposal comparison on 2,285 partial-view objects. Prompt ensembling did not provide a positive average localization gain. Alarm suppression accompanies substantial foreground loss.')
ab=rows('Table04_E24_Ablation_Percent.csv')
table('E24_Ablation',['Condition','mIoU18 (\\%)','BG FPR (\\%)','FG recall (\\%)'],[[r['condition']]+[f'{get(r,k):.2f}' for k in ['miou_percent','background_fpr_percent','foreground_recall_percent']] for r in ab],'E24 ablation on the same 9,140 partial views. Subtracting 0.5 from the none logit recovers foreground recall relative to the unshifted ensemble. Selected conditions are fixed; gains are not from three backbone passes.')
cost=rows('Table05_T4_Inference_Cost.csv')
table('E24_Cost',['Method','ms/object','Allocated MiB','Views/s'],[[r['method']]+[f'{get(r,k):.2f}' for k in ['wall_mean_ms_per_object','peak_allocated_MiB','views_per_second']] for r in cost],'Tesla T4, 100 objects, four views/object, three timing repetitions per method. GPU inference segment only; excludes loading, preprocessing, text encoding and host transfers. Allocated memory is not reserved memory or total device memory.')
for exp,num in [(27,8),(28,9)]:
 rr=rows(f'Table{num:02}_E{exp}_Matched_Epoch10_Offset05_Percent.csv')
 table(f'E{exp}_Development',['Condition / method','mIoU18 (\\%)','BG FPR (\\%)','FG recall (\\%)'],[[r['condition']+' / '+r['method']]+[f'{get(r,k):.2f}' for k in ['miou_18_percent','background_point_fpr_percent','any_foreground_recall_percent']] for r in rr],f'E{exp} diagnostic matched additional epoch 10 / offset 0.5. Development only, 400 objects; no qualifying protected candidate and no confirmation. E28 reuses E27 development adaptively. These are diagnostic settings, not accepted winners.')
# Figure: E24 paired intervals, units pp.
ci=[r for r in rows('Table02_Official_Differences_and_CIs_pp.csv') if r['experiment']=='E24' and r['scope']=='partial']
fig,axes=plt.subplots(1,3,figsize=(9.4,2.6))
labels={'miou_18':'mIoU18 change','background_point_fpr':'Background FPR change','any_foreground_recall':'Foreground recall change'}
for ax,r in zip(axes,ci):
 v=get(r,'change_pp');lo=get(r,'ci95_lower_pp');hi=get(r,'ci95_upper_pp')
 ax.axvline(0,color='#999999',lw=1);ax.errorbar(v,0,xerr=[[v-lo],[hi-v]],fmt='o',capsize=6,color='#245c73');ax.set_yticks([]);ax.set_title(labels[r['metric']],fontsize=10);ax.set_xlabel('Percentage points');ax.text(.5,.82,f'{v:+.3f} [{lo:+.3f}, {hi:+.3f}]',transform=ax.transAxes,ha='center',fontsize=8)
 if r['metric']=='any_foreground_recall':ax.axvline(-2,color='#a85b34',ls='--');ax.set_xlim(-2.15,.15)
 ax.set_ylim(-1,1)
fig.suptitle('E24 minus canonical: paired object-bootstrap 95% intervals',fontsize=11);fig.tight_layout();save(fig,'Figure01_E24_Main_Paired_Intervals')
# Noise study alone: same objects/conditions, no implied across-study progression.
rob=rows('Table07_E26_Robustness_Percent.csv');fig,axes=plt.subplots(1,3,figsize=(10,3.1));conditions=['clean','noise_001','noise_002']
for ax,k,label in zip(axes,['miou_18_percent','background_point_fpr_percent','foreground_recall_percent'],['mIoU18 (%)','Background FPR (%)','Foreground recall (%)']):
 for m,color in [('baseline','#7e858b'),('e24','#245c73')]:
  vals=[get(next(r for r in rob if r['condition']==c and r['method']==m),k) for c in conditions];ax.plot(range(3),vals,'o-',label='Canonical' if m=='baseline' else 'E24',color=color)
 ax.set_xticks(range(3),['Clean','Noise .01','Noise .02']);ax.set_ylabel(label);ax.grid(axis='y',alpha=.2)
axes[0].legend(frameon=False);fig.suptitle('E26: 400 reused validation objects; coordinate-noise stress',fontsize=11);fig.tight_layout();save(fig,'Figure02_E26_Noise_Limits')
# E28 same epoch/offset comparison.
e28=rows('Table09_E28_Matched_Epoch10_Offset05_Percent.csv');heavy=[r for r in e28 if r['condition']=='noise_002'];fig,ax=plt.subplots(figsize=(6.8,4))
labels2={'baseline':'Canonical','e24_fixed':'E24','noise_aug_e10_b0.5':'Noise only','bg_protect_e10_b0.5':'+ Background','bg_teacher_e10_b0.5':'+ Background + teacher'}
for r,color,dy in zip(heavy,['#91989c','#245c73','#ba7748','#469586','#896a9c'],[-14,-16,9,-17,10]):
 x=get(r,'background_point_fpr_percent');y=get(r,'miou_18_percent');ax.scatter(x,y,s=48,color=color);ax.annotate(labels2[r['method']],(x,y),xytext=(6,dy),textcoords='offset points',fontsize=9)
ax.set(xlabel='Background-point FPR (%) — lower is better',ylabel='18-action mIoU (%) — higher is better',xlim=(12.4,23),ylim=(29.8,34));ax.grid(alpha=.2);ax.set_title('E28 strong-noise development: matched epoch 10 / offset 0.5',fontsize=10);fig.tight_layout();save(fig,'Figure03_E28_Tradeoff')
# Architecture as vector boxes.
fig,ax=plt.subplots(figsize=(10,3.3));ax.set(xlim=(0,10),ylim=(0,3.3));ax.axis('off')
boxes=[(.1,1.7,1.6,.85,'Point cloud\n4 x 2,048 XYZ','#e7edf0'),(2.1,1.7,1.65,.85,'Frozen OpenAD\n512-D point features','#dbe7ec'),(4.15,1.7,1.65,.85,'3 residual heads\n512 → 64 → 512','#dce9e0'),(6.2,1.7,1.55,.85,'Cosine logits\nmean across heads','#e9e4da'),(8.15,1.7,1.7,.85,'None logit − 0.5\npoint-wise argmax','#ece2dd'),(2.1,.2,1.65,.8,'Canonical names\n18 actions + none','#e7edf0'),(4.15,.2,1.65,.8,'Frozen CLIP\ntext embeddings','#dbe7ec')]
for x,y,w,h,t,c in boxes:ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle='round,pad=.025',facecolor=c,edgecolor='#6b7a83',lw=.8));ax.text(x+w/2,y+h/2,t,ha='center',va='center',fontsize=9)
for x1,x2 in [(1.7,2.1),(3.75,4.15),(5.8,6.2),(7.75,8.15)]:ax.annotate('',xy=(x2,2.12),xytext=(x1,2.12),arrowprops={'arrowstyle':'->','color':'#49565e'})
ax.annotate('',xy=(4.15,.6),xytext=(3.75,.6),arrowprops={'arrowstyle':'->'});ax.annotate('',xy=(6.95,1.7),xytext=(5.8,.6),arrowprops={'arrowstyle':'->'});ax.text(.1,3,'E24: train small heads; share frozen backbone features',fontsize=12);ax.text(.1,.03,'66,112 parameters per head; the offset subtracts from background, increasing foreground recall.',fontsize=9);fig.tight_layout();save(fig,'Figure04_E24_Architecture')
print('Rebuilt four vector/PNG figures and seven LaTeX table files.')
