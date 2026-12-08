"""Summarize verified, recovered E28; no further model execution."""
import sys,json,csv,hashlib
from pathlib import Path
ROOT=Path(__file__).resolve().parents[3];HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'colab/e28_background'));import run_e28 as r
p=ROOT/'research_archive/2026-12-09/E28_background_T4/evidence';d=json.loads((p/'development/run.json').read_text());t=json.loads((p/'train/run.json').read_text())
assert d['status']=='complete' and d['finalization_recovery']['predictions_counts_metrics_and_selection_verified']
chosen,qualified,winner=r.select(d['results']);assert chosen==d['selected_candidates'] and qualified==d['qualified'] and winner is None
rows=[];counts={};failures={}
for cond,tab in d['results'].items():
 for name,z in tab.items():rows.append({'condition':cond,'candidate':name,**{k:z[k] for k in ['miou_18','background_point_fpr','any_foreground_recall']}})
for m in r.METHODS:
 counts[m]={'clean_mIoU_guard':0,'clean_FPR_guard':0,'clean_recall_guard':0,'all_clean_guards':0,'qualified_all_conditions':0}
 for e in r.EPOCHS:
  for b in r.OFFSETS:
   name=r.key(m,e,b);tab=d['results']['clean'];z=tab[name];old=tab['e24_fixed'];base=tab['baseline'];c=counts[m]
   c['clean_mIoU_guard']+=int(z['miou_18']>=old['miou_18']);c['clean_FPR_guard']+=int(z['background_point_fpr']<=old['background_point_fpr']);c['clean_recall_guard']+=int(z['any_foreground_recall']>=base['any_foreground_recall']-.02-1e-12);c['all_clean_guards']+=int(r.clean_guard(d['results'],m,(e,b)));c['qualified_all_conditions']+=int(r.qualifies(d['results'],m,(e,b)))
   why=[]
   for cond,tab in d['results'].items():
    z=tab[name];old=tab['e24_fixed'];base=tab['baseline']
    if z['miou_18']<old['miou_18']:why.append(cond+':mIoU_below_E24')
    if z['background_point_fpr']>old['background_point_fpr']:why.append(cond+':FPR_above_E24')
    if z['any_foreground_recall']<base['any_foreground_recall']-.02-1e-12:why.append(cond+':recall_below_guard')
   failures[name]=why
prior=json.loads((ROOT/'research_archive/2026-12-09/E27_noise_T4/evidence/development/run.json').read_text())
identical=all(d['results'][c][n]==z for c,table in prior['results'].items() for n,z in table.items() if n in ('baseline','e24_fixed') or n.startswith('noise_aug'))
record={'status':'all saved core metrics/counts/predictions verified by recovery script','hardware':t['identity']['gpu'],'training_runs':t['training_runs'],'checkpoints':len(t['checkpoints']),'updates':t['object_updates'],'development_objects':d['objects'],'source_export_status':'failed finalization; recovered locally with original record preserved','recovery':d['finalization_recovery'],'selected_comparator_settings':chosen,'qualified':qualified,'winner':winner,'confirmation_present':(p/'confirmation').exists(),'candidate_guard_pass_counts_out_of_24':counts,'failures':failures,'E27_noise_control_metrics_reproduced_exactly':identical,'confirmation_or_significance_claim':'none; development-only adaptive follow-up'}
(HERE/'E28_T4_Verification.json').write_text(json.dumps(record,indent=2)+'\n')
with (HERE/'E28_Development_Verified_Table.csv').open('w') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
lines=['E28: verified development-only negative result','', 'All nine training fits and 27 checkpoints completed on T4. The source export','still marked development failed because confirmation-only code was reached','after successful scoring/selection. A local recovery verified all 222 saved','candidate/condition prediction tables, per-object counts and core metrics,','checkpoint hashes and selection, then finalized the record. Original failed','record and original runner retained unchanged. No inference or training rerun.','', 'None of 24 candidates per method passed all clean guards. No qualifying','protected method exists. Confirmation intentionally remains unused.','', 'Matched epoch-10, offset-.5 diagnostic comparison (percentages):','condition, method, mIoU, background-point FPR, any-foreground recall']
for cond,tab in d['results'].items():
 for name in ['baseline','e24_fixed']+[r.key(m,10,.5) for m in r.METHODS]:
  z=tab[name];lines.append(', '.join([cond,name]+[f'{100*z[k]:.4f}' for k in ['miou_18','background_point_fpr','any_foreground_recall']]))
lines+=['','At identical epoch/offset, background protection reduces false alarms versus','noise-only training. Its .02-noise mIoU remains higher than E24 but FPR is','also higher, and clean mIoU is lower. Thus it partially addresses E27 without','meeting the joint objective. Teacher consistency adds a small descriptive','recall/noisy-mIoU change with slightly higher FPR than background-only; no','confirmed teacher benefit or significance claim.','', 'The selected fallback settings use offset 1 for the protected methods and','offset .5 for noise-only. These fallback choices do not qualify, and are not','the same-offset attribution comparison above. Never call them winners.','', 'Development reuses E27 scores/objects adaptively; no independent validation','claim. The pretrained backbone may have seen these training-set objects.','Keep E24 as the supported primary method. Report E28 and its failed gate','honestly; do not relax selection rules to unlock confirmation.']
(HERE/'E28_Results_and_Decision.txt').write_text('\n'.join(lines)+'\n')
print('E27 exact replication:',identical);print(json.dumps(counts,indent=2));print(HERE/'E28_Results_and_Decision.txt')
