"""Summarize paired E19 comparisons without selecting prompts or tuning thresholds."""
import argparse
import csv
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument('--workspace', type=Path, required=True)
a = p.parse_args()
rows = []
negative_rows = []
records = {}
for task in ('smoke_partial', 'smoke_full', 'partial', 'full'):
    run = a.workspace/'results'/task/'run.json'
    if not run.exists():
        print(task, ': not run / no run record')
        continue
    r = json.loads(run.read_text())
    print(task, ':', r['status'], '| shapes:', r.get('shape_count'), '| scope:', r.get('claim_scope'))
    records[task] = r
    if r['status'] != 'complete' or task.startswith('smoke'):
        continue
    for condition, iou in r['macro_iou_18'].items():
        print(f'  {condition}: {100*iou:.4f}%  (defined actions: {r["defined_action_count"][condition]}/18)')
    for condition in ('B_single_paraphrase', 'C_three_map_average'):
        interval = r['paired_95_intervals'][condition+'_minus_A']
        delta = r['macro_iou_18'][condition]-r['macro_iou_18']['A_canonical']
        rows.append({'split': task, 'contrast': condition+'_minus_A',
                     'delta_miou_pp': 100*delta, 'ci95_low_pp': 100*interval[0],
                     'ci95_high_pp': 100*interval[1]})
        print(f'  {condition} minus A: {100*delta:+.4f} pp; 95% interval [{100*interval[0]:+.4f}, {100*interval[1]:+.4f}]')
    for action, values in r['negative_paired_differences'].items():
        for contrast, effect in values.items():
            negative_rows.append({'split': task, 'action': action, 'contrast': contrast,
                                  'delta_pp': 100*effect['delta'],
                                  'ci95_low_pp': 100*effect['ci95'][0],
                                  'ci95_high_pp': 100*effect['ci95'][1]})

for partial, full in [('smoke_partial', 'smoke_full'), ('partial', 'full')]:
    if all(k in records and records[k]['status'] == 'complete' for k in (partial, full)):
        x, y = records[partial], records[full]
        for key in ('prompts_sha256', 'checkpoint_sha256', 'runner_sha256', 'device', 'protocol_version', 'label_audit_sha256', 'label_audit'):
            if x[key] != y[key]:
                raise ValueError(f'{partial}/{full}: mismatched {key}')
        if (a.workspace/'results'/partial/'shape_ids.txt').read_text() != (a.workspace/'results'/full/'shape_ids.txt').read_text():
            raise ValueError(f'{partial}/{full}: object manifests do not match')
        print(partial, '/', full, ': shared prompts, checkpoint, runner, device and object IDs verified')

a.workspace.joinpath('summary').mkdir(exist_ok=True)
for filename, values in [('miou_contrasts.csv', rows), ('negative_alarm_contrasts.csv', negative_rows)]:
    if values:
        with (a.workspace/'summary'/filename).open('w', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(values[0]))
            writer.writeheader()
            writer.writerows(values)
print('Read false-alarm contrasts together with mIoU. Positive alarm differences mean more false alarms.')
print('Smoke checks are excluded from the benchmark summary. Validation was examined previously; findings remain exploratory.')
