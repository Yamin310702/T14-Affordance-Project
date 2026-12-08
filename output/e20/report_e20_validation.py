from pathlib import Path
import csv,json,os
import numpy as np
ROOT=Path('/Users/yaminmyataung/Documents/ChatGPT/3D Vision Research');OUT=ROOT/'output/e20';ARCHIVE=ROOT/'research_archive/2026-11-15/E20_colab_T4_validation'
a=json.loads((OUT/'E20_Full_Validation_Analysis.json').read_text());v=json.loads((OUT/'E20_Full_Validation_Verification.json').read_text());per_action=list(csv.DictReader((OUT/'E20_Validation_Per_Action.csv').open()))
# Object diagnostics use a defined foreground micro-IoU, not an average over
# object-specific action sets; they are only for future qualitative selection.
cases=[]
for split in ['partial','full']:
 with np.load(ARCHIVE/'evidence/results'/split/'paired_counts.npz',allow_pickle=False) as pack:
  base=pack['baseline'];adj=pack['adjusted'];ids=pack['shape_ids'].astype(str)
  b=base[:,:18,0].sum(1)/base[:,:18,:].sum((1,2));c=adj[:,:18,0].sum(1)/adj[:,:18,:].sum((1,2))
  for sid,x,y in zip(ids,b,c):cases.append({'split':split,'shape_id':sid,'baseline_foreground_micro_iou_percent':100*float(x),'adjusted_foreground_micro_iou_percent':100*float(y),'delta_foreground_micro_iou_pp':100*float(y-x),'scope':'diagnostic only; not primary pooled 18-action macro IoU'})
with (OUT/'E20_Validation_Object_Diagnostics.csv').open('w',newline='') as f:
 writer=csv.DictWriter(f,fieldnames=list(cases[0]));writer.writeheader();writer.writerows(cases)
lines=['# E20 full T4 validation — verified results','',
'Both full runs completed with the T4-selected **b=0.75 unchanged**. False positives fell substantially in both input settings. Partial-view mIoU increased only slightly and its paired interval crosses zero. Full-shape mIoU decreased, with its interval entirely below zero. **The predeclared strong joint validation criterion was not met in either setting.**','',
'This completes the locked E20 experiment; it is not a software failure or a reason to silently retune the validation bias. The promising training-only confirmation did not transfer reliably to this validation population.','',
'## Primary results','',
'| Input | Baseline 18-action mIoU | Adjusted mIoU | Difference (pp), 95% interval |','| --- | ---: | ---: | ---: |']
for split,name in [('partial','Partial views'),('full','Full-shape control')]:
 x=a[split];ci=x['paired_intervals_pp']['miou_18_difference'];lines.append(f"| {name} | {100*x['baseline']['miou_18']:.2f}% | {100*x['adjusted']['miou_18']:.2f}% | {x['delta_miou_pp']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
lines+=['','| Input | Baseline background-point FPR | Adjusted FPR | Difference (pp), 95% interval |','| --- | ---: | ---: | ---: |']
for split,name in [('partial','Partial views'),('full','Full-shape control')]:
 x=a[split];ci=x['paired_intervals_pp']['background_point_fpr_difference'];lines.append(f"| {name} | {100*x['baseline']['background_point_fpr']:.2f}% | {100*x['adjusted']['background_point_fpr']:.2f}% | {x['delta_background_fpr_pp']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] |")
lines+=['',
'Intervals use 2,000 paired object resamples, seed 20261115, carrying all views with each sampled object and recomputing the global metric. “pp” means percentage points. The primary IoU macro excludes `none`; all 18 actions are defined for all full-run conditions. Background-point FPR is the fraction of annotated `none` points assigned any foreground action.','',
'For partial views, the data support a large false-positive reduction but do not establish an mIoU improvement. The interval permits a small decrease or a small increase; do not call this equivalence or proven preservation. For full shapes, the adjustment loses about 1.59 pp mIoU while reducing false positives.','',
'## Secondary outcomes and costs','',
'| Input | Any-foreground recall: baseline → adjusted | 19-class mIoU: baseline → adjusted | Macro action negative-object alarm rate: baseline → adjusted |','| --- | ---: | ---: | ---: |']
for split,name in [('partial','Partial views'),('full','Full-shape control')]:
 x=a[split];b=x['baseline'];c=x['adjusted'];lines.append(f"| {name} | {100*b['any_foreground_recall']:.2f}% → {100*c['any_foreground_recall']:.2f}% | {100*b['miou_19']:.2f}% → {100*c['miou_19']:.2f}% | {100*b['macro_negative_object_any_alarm']:.3f}% → {100*c['macro_negative_object_any_alarm']:.3f}% |")
lines+=['',
'Any-foreground recall counts a true foreground point as detected if any action is predicted, even a wrong action. It falls by 10.52 pp on partial views and 15.28 pp on full shapes. The secondary alarm column is an unweighted mean of the 18 per-action annotation-negative-object any-point rates; it has no new aggregate interval here and differs from background-point FPR. Per-action denominators and rates remain in the exported tables.','',
'Every positive-b prediction was checked pointwise: it either keeps the baseline action or changes it to `none`. No new action alarm is added. Thus alarm reduction is expected for this conservative family; the substantive localization question is whether removed false positives outweigh the cost of missed true regions. That gain was not established here.','',
'## Per-action localization','',
'On partial views, 10 actions improve and 8 worsen. On full shapes, 8 improve and 10 worsen. These action differences are descriptive; no class-IoU intervals or multiplicity-adjusted claims are added.','',
'| Action | Partial A | Partial adjusted | Difference (pp) | Full A | Full adjusted | Difference (pp) |','| --- | ---: | ---: | ---: | ---: | ---: | ---: |']
labels=[r['action'] for r in per_action if r['split']=='partial']
for label in labels:
 values=[]
 for split in ['partial','full']:
  r=next(r for r in per_action if r['split']==split and r['action']==label)
  values.extend([f"{float(r['baseline_iou_percent']):.2f}%",f"{float(r['adjusted_iou_percent']):.2f}%",f"{float(r['delta_iou_pp']):+.2f}"])
 lines.append('| '+label+' | '+' | '.join(values)+' |')
lines+=['',
'The largest partial-view losses are `move` (−6.30 pp) and `openable` (−4.08 pp); larger gains include `press` (+5.71 pp) and `layable` (+4.75 pp). The largest full-shape losses include `displaY` (−10.80 pp) and `move` (−10.36 pp). A single global decision change affects actions unevenly. These diagnostics can motivate a separately declared training-only follow-up, but must not be used to tune this validation result and retain the E20 identity.','',
'## Verification and provenance','',
'- Partial evaluation: 2,285 objects, 9,140 views and 18,718,720 points. Full-shape control: the same 2,285 objects, 2,285 inputs and 4,679,680 points.','- Both use the same frozen partial-trained checkpoint, canonical names, geometry implementation, audit, seed and T4 environment. The full-shape input setting is a control, not a separately optimized model.','- The packaged calibration and confirmation JSONs are byte-identical to the previously verified T4 development records; their hash chain and b=0.75 lock are intact. No validation scalar selection occurred.','- Input identities, checkpoint and source/helper hashes match expected records. The baseline count arrays match the verified E19 canonical baseline exactly for every object and class in both input settings.','- I recomputed every baseline and adjusted point prediction from cached margins, foreground slots and labels, then verified paired counts, metrics, per-action tables, negative eligibility and both 2,000-draw intervals. All agree. Uploaded helper code was read as evidence and not executed.','- The same 14 contradictory object/action pairs are retained for localization and excluded only from action-negative alarm denominators. All cached eligibility masks agree with E19 label-audit v2.','',
'## Which ZIP is the final evidence?','',
'Keep **T14-E20-Validation-20261114-201924-evidence-204613.zip** as the complete snapshot. The ZIP ending `204602` has identical files and results; these are duplicate exports, not independent repeats. The ZIP ending `203731` contains completed partial validation but no full control. The ZIP ending `202813` contains only smoke checks. All originals have been archived.','',
'## Research conclusion and next work','',
'Use this conclusion: **“A training-selected global background-margin adjustment substantially reduced false positives. Its partial-view mIoU change was small and uncertain, while full-shape localization deteriorated. The proposed joint validation criterion was not met.”**','',
'Keep E19 and E20 as completed experiments, including the development-to-validation gap. The next reporting step is representative point-cloud figures and a discussion of class-specific losses, missing regions, and retained/rejected false positives. The new caches contain predicted class slots, margins, labels and object offsets; reconstruct point coordinates from the hash-matched source dataset for such figures. Diagnostic object-level foreground micro-IoUs are saved only to help select gains and regressions; they are not the primary pooled macro metric.','',
'If pursuing a new method, write a separate protocol and fit it using training/development data. Do not sweep new biases on this validation cache to select a winner and call it the locked E20. Any future result on this previously examined validation remains exploratory. An independent external/unused evaluation would be needed for a stronger generalization claim.','',
'## Limits','',
'There is one inference seed. Object-bootstrap intervals measure variation over objects, not independent model or sampling runs. Earlier validation results motivated E20, and the development subsets were category-balanced official-training objects potentially seen during checkpoint training. The transfer gap does not by itself establish its cause. Full/partial differences with a partial-trained checkpoint do not isolate occlusion causally. The 19-class metric is secondary; changing the primary metric after seeing results would not rescue the predeclared criterion. Annotation-negative is not independently verified physical impossibility.','',
f'Evidence archive: {ARCHIVE}. Machine-readable checks: {OUT}/E20_Full_Validation_Verification.json. Source ZIPs and earlier development results are preserved unchanged.']
text='\n'.join(lines)+'\n';(OUT/'E20_Full_Validation_Results.md').write_text(text);(ARCHIVE/'README.md').write_text(text)
# Plot the paired effect intervals using standard scientific plotting tools.
os.environ['MPLCONFIGDIR']='/private/tmp/e20-validation-matplotlib'
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':11,'axes.spines.top':False,'axes.spines.right':False})
fig,axes=plt.subplots(1,2,figsize=(11.5,4.1))
for ax,metric,ci_key,title in [(axes[0],'delta_miou_pp','miou_18_difference','18-action mIoU difference'),(axes[1],'delta_background_fpr_pp','background_point_fpr_difference','Background-point FPR difference')]:
 for y,split,color in [(1,'partial','#25777B'),(0,'full','#747E91')]:
  x=a[split][metric];lo,hi=a[split]['paired_intervals_pp'][ci_key]
  ax.errorbar(x,y,xerr=np.array([[x-lo],[hi-x]]),fmt='o',capsize=6,markersize=8,color=color,lw=2)
  ax.annotate(f'{x:+.2f} [{lo:+.2f}, {hi:+.2f}]',xy=(x,y),xytext=(0,16),textcoords='offset points',ha='center',fontsize=10)
 ax.axvline(0,color='#B58B52',ls='--',lw=1.2);ax.set_yticks([1,0],['Partial views','Full-shape control']);ax.set_ylim(-.5,1.65);ax.set_title(title,fontweight='bold',pad=14);ax.set_xlabel('Adjusted − baseline (percentage points)');ax.xaxis.grid(True,alpha=.15);ax.set_axisbelow(True)
 axes[0].set_xlim(-2.5,1);axes[1].set_xlim(-15,1)
fig.suptitle('E20 validation · fewer false positives, joint criterion not met',fontsize=15,fontweight='bold',y=.99)
fig.text(.5,.015,'Fixed b=0.75 · 2,285 matched objects · 95% paired object-bootstrap intervals · exploratory reused validation',ha='center',fontsize=9,color='#555555')
fig.tight_layout(rect=[0,.07,1,.91]);fig.savefig(OUT/'E20_Full_Validation_Overview.png',dpi=180,bbox_inches='tight');plt.close(fig)
print(OUT/'E20_Full_Validation_Results.md');print(OUT/'E20_Full_Validation_Overview.png')
