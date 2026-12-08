"""Summarize existing verified metrics; perform no new inference or tuning."""
from pathlib import Path
import hashlib
import json

ROOT=Path(__file__).resolve().parents[2]
OUT=Path(__file__).resolve().parent


def read(name):
    return json.loads((ROOT/name).read_text())


def values(d):
    return {k:100*d[k] for k in ('miou_18','background_point_fpr','any_foreground_recall')}


def row(label,scope,base,method,ci,pass_joint,**extra):
    a,b=values(base),values(method)
    return dict(experiment=label,scope=scope,baseline_percent=a,method_percent=b,
                changes_pp={k:b[k]-a[k] for k in a},
                intervals_pp={k:[100*x for x in v] for k,v in ci.items()},
                joint_interval_criterion_met=pass_joint,**extra)


def main():
    official=[]
    m20=read('output/e20/E20_Full_Validation_Analysis.json')
    m22=read('output/e22/E22_Validation_Analysis.json')
    m24=read('output/e24/E24_Official_Analysis.json')
    for split in ('partial','full'):
        x=m20[split]
        # The E20 verified report stores intervals in percentage points.
        ci={k:[v/100 for v in val] for k,val in x['paired_intervals_pp'].items()}
        official.append(row('E20',split,x['baseline'],x['adjusted'],ci,x['primary_joint_criterion_met']))
        x=m22[split]
        official.append(row('E22',split,x['results']['baseline'],x['results']['epoch_5'],
                            x['paired_95_intervals'],x['joint_interval_criterion_met']))
        x=m24[split]
        official.append(row('E24',split,x['results']['baseline'],x['results']['e24_epoch10_offset0.5'],
                            x['paired_95_intervals'],x['all_three_targets_met'],
                            recall_interval_above_minus_2pp=x['recall_interval_above_minus_2pp']))
    for split in ('partial','full'):
        selected=[r for r in official if r['scope']==split]
        assert all(r['baseline_percent']==selected[0]['baseline_percent'] for r in selected)
    confirmation=[]
    c20=read('research_archive/2026-11-15/E20_colab_T4_development/evidence/results/confirmation/run.json')
    confirmation.append(row('E20','200 training confirmation objects',c20['baseline'],c20['adjusted'],
                            c20['paired_95_intervals'],c20['joint_interval_criterion_met']))
    c21=read('output/e21/E21_T4_Analysis.json')
    confirmation.append(row('E21','300 training confirmation objects',c21['confirmation'][0],c21['confirmation'][1],
                            c21['paired_95_intervals'],c21['joint_interval_criterion_met']))
    c22=read('output/e22/E22_T4_Analysis.json')
    confirmation.append(row('E22','350 training confirmation objects',c22['confirmation']['results']['baseline'],
                            c22['confirmation']['results']['epoch_5'],c22['confirmation_intervals'],
                            c22['joint_interval_criterion_met']))
    c23=read('output/e23/E23_T4_Analysis.json')
    confirmation.append(row('E23','800 E23 confirmation objects',c23['confirmation']['results']['baseline'],
                            c23['confirmation']['results']['e22_style_e10'],c23['paired_95_intervals'],
                            c23['joint_interval_criterion_met'],practical_stability_rule_met=c23['stability_rule_met']))
    c24=read('output/e24/E24_Recall_Analysis.json')
    confirmation.append(row('E24','800 different E24 confirmation objects',c24['confirmation']['results']['baseline'],
                            c24['confirmation']['results']['epoch_10_offset_0.5'],c24['paired_95_intervals'],
                            c24['all_three_targets_met'],
                            recall_interval_above_minus_2pp=c24['recall_interval_above_minus_2pp']))
    data={'official_validation':official,'adapter_confirmation':confirmation,
          'note':'All changes are paired within an experiment. Do not add gains across experiments. Confirmation groups differ and may have been seen by the pretrained backbone.'}
    (OUT/'T14_Verified_Modern_Metrics.json').write_text(json.dumps(data,indent=2)+'\n')
    lines=[]
    for r in official:
        d=r['changes_pp']
        lines.append(f"| {r['experiment']} | {r['scope']} | {r['method_percent']['miou_18']:.2f}% | {d['miou_18']:+.2f} | {r['method_percent']['background_point_fpr']:.2f}% | {d['background_point_fpr']:+.2f} | {d['any_foreground_recall']:+.2f} | {'Pass' if r['joint_interval_criterion_met'] else 'Not met'} |")
    (OUT/'official_table.txt').write_text('\n'.join(lines)+'\n')
    lines=[]
    for r in confirmation:
        b,m,d=r['baseline_percent'],r['method_percent'],r['changes_pp']
        lines.append(f"| {r['experiment']} | {r['scope']} | {b['miou_18']:.2f}% → {m['miou_18']:.2f}% | {d['miou_18']:+.2f} | {d['background_point_fpr']:+.2f} | {d['any_foreground_recall']:+.2f} | {'Pass' if r['joint_interval_criterion_met'] else 'Not met'} |")
    (OUT/'confirmation_table.txt').write_text('\n'.join(lines)+'\n')
    print('Official validation\n'+(OUT/'official_table.txt').read_text())
    print('Confirmation\n'+(OUT/'confirmation_table.txt').read_text())


if __name__=='__main__':
    main()
