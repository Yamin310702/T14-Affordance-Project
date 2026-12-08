"""Package the verified error audit into a portable static review page."""
from pathlib import Path
import base64,csv,hashlib,html,json,sys,zipfile
import numpy as np
from PIL import Image
HERE=Path(__file__).resolve().parent;ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'colab/e21'))
from metrics import counts,sha
from decision import predict
r=json.loads((HERE/'error_diagnosis.json').read_text())
assert r['provenance']['source_sha256']==sha(HERE/'analyze_errors.py')
# Independent accounting via confusion matrices, rather than error_kind masks.
for phase,b in r['phase_budgets'].items():
 p=ROOT/f'research_archive/2026-11-15/E21_colab_T4_development/evidence/results/{phase}/cache/cached_margins.npz'
 with np.load(p,allow_pickle=False) as z:
  gt=z['gt'];fg=z['foreground'];margin=z['margin']
  for state,threshold in [('baseline',0),('locked',.5)]:
   pr=predict(margin,fg,[threshold]*18);cm=np.bincount(gt.astype(np.int64)*19+pr,minlength=361).reshape(19,19)
   independent={'correct_background':int(cm[18,18]),'correct_action':int(np.trace(cm[:18,:18])),
                'background_false_alarm':int(cm[18,:18].sum()),'wrong_action':int(cm[:18,:18].sum()-np.trace(cm[:18,:18])),
                'missed_foreground':int(cm[:18,18].sum())}
   assert independent==b[state],phase
 assert b['locked']['missed_foreground']-b['baseline']['missed_foreground']==b['removed']['correct_action']+b['removed']['wrong_action']
rows=list(csv.DictReader((HERE/'fitting_view_errors.csv').open()))
assert len(rows)==2400 and len({row['shape_id'] for row in rows})==600
for key,total in r['fitting_neighbor_probe'].items():assert sum(int(row[key]) for row in rows)==total,key
assert len(r['examples'])==len({e['shape_id'] for e in r['examples']})==6
for e in r['examples']:
 row=next(x for x in rows if x['shape_id']==e['shape_id'] and x['view_id']==e['view_id'])
 assert int(row[e['ranking_metric']])==e['ranking_value']

def picture(name):
 path=HERE/name
 with Image.open(path) as im:im.verify()
 return 'data:image/png;base64,'+base64.b64encode(path.read_bytes()).decode()
notes={
 'region_spillover':'An action appears elsewhere in the annotation, but its prediction extends into background. This is a benchmark-label disagreement; it does not prove a unique geometric cause.',
 'wrong_action':'A coherent foreground region receives a different action label. Rejection cannot replace it with the correct action. The vase and bottle maps are nearly unchanged.',
 'correct_region_removed':'The baseline is correct on many points that the threshold removes. Gold in the final panel marks the lost correct actions.'}
sections=[]
for i,e in enumerate(r['examples'],1):
 sections.append(f'''<section><h2>{i}. {html.escape(e['kind'].replace('_',' ').title())} · {html.escape(e['category'])}</h2>
 <p>{html.escape(notes[e['kind']])}</p><img src="{picture(e['figure'])}" alt="Five matched point-cloud panels for {html.escape(e['category'])}">
 <p class="caption">{html.escape(e['shape_id'])} · {html.escape(e['view_id'])} · ranking count {e['ranking_value']:,}. Examples deliberately show high-error fitting views; they are not random or typical.</p></section>''')
page='''<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>T14 · E21 error review</title><style>
*{box-sizing:border-box}body{margin:0;background:#f5f6f8;color:#25334a;font:17px/1.65 system-ui,-apple-system,Segoe UI,sans-serif}
main{max-width:1440px;margin:0 auto;padding:48px 30px}h1{font-size:40px;line-height:1.2;font-weight:600;letter-spacing:-.7px}h2{font-size:25px;font-weight:550;margin-top:0}h3{font-size:20px}p{max-width:1000px}section,header{background:white;padding:32px;margin-bottom:24px;border:1px solid #e2e6eb;border-radius:12px}img{display:block;width:100%;height:auto;margin:24px 0}
.tag,.caption{font-size:13px;color:#5c697d}.tag{letter-spacing:1px;text-transform:uppercase}table{border-collapse:collapse;max-width:100%;width:920px;margin:24px 0;font-size:16px}td,th{text-align:left;padding:12px 16px;border-bottom:1px solid #e2e6eb}th{background:#f2f5f7;font-weight:600}.note{border-left:3px solid #cc9a3b;padding-left:18px;color:#4c5668}strong{font-weight:650}
@media(max-width:700px){main{padding:15px}section,header{padding:18px}h1{font-size:30px}body{font-size:16px}td,th{padding:8px;font-size:13px}}
@media print{body{background:white}main{padding:0}section,header{border:0;padding:16px 0;break-inside:avoid}img{max-height:300px;object-fit:contain}}
</style></head><body><main><header><div class="tag">Team 07 · T14 · Descriptive review · 15 November 2026</div>
<h1>Why rejection did not improve mIoU reliably</h1><p>The fixed threshold removes some false alarms, but also deletes correct foreground regions. It leaves most wrong action labels unchanged.</p>
<p class="note">No new model inference, training, threshold changes or validation. Spatial diagnosis and examples use 600 fitting objects only. Confirmation appears solely in accounting for the already locked E21 method.</p></header>
<section><h2>1. The cost of rejection</h2><table><tr><th>Confirmation outcome</th><th>Baseline</th><th>After b = 0.5</th></tr>
<tr><td>Action on annotated background</td><td>281,652</td><td>191,936</td></tr><tr><td>Wrong foreground action</td><td>237,815</td><td>225,330</td></tr>
<tr><td>Correct foreground action</td><td>1,034,271</td><td>968,045</td></tr><tr><td>Foreground predicted as none</td><td>134,772</td><td>213,483</td></tr></table>
<p>Rejection removed <strong>89,716 background false positives</strong>, but also <strong>66,226 correct actions</strong>. It left <strong>94.75% of wrong-action points unchanged</strong>. A removed wrong action becomes a miss, not the correct action.</p>
<p>These are pooled counts, not macro mIoU. The E21 mIoU change remains uncertain: 49.5181% → 49.5529%, with a 95% change interval of −0.7498 to +0.6071 percentage points.</p>
<img src="BUDGET_IMAGE" alt="Baseline and locked confirmation point-outcome percentages"><p class="caption">Chart denominator: all confirmation points. Background-point FPR uses a different denominator: annotated background only.</p></section>
<section><h2>2. Simple smoothing has limited support as the main fix</h2><p>On fitting views, a fixed 16-neighbor majority of baseline labels matches the annotation for only <strong>4.44% of wrong-action points</strong>, 3.16% of background false alarms, and 4.29% of misses. It would also disagree with annotations on 64,953 currently correct points. This is a descriptive probe, not a new mIoU experiment.</p>
<p>Many errors are spatially coherent. The largest foreground confusion is <strong>move ↔ support</strong>: 55.46% of fitting wrong-action points. Common classes dominate pooled counts; all 18 actions still matter for the research endpoint.</p></section>
<section><h2>3. Read the matched visual examples</h2><p>Every image uses identical points and camera across five panels: annotation, baseline, rejection, baseline errors, and removed predictions. In the final panel, <strong>gold marks correct actions lost</strong>; green marks removed background errors; blue marks removed wrong actions; gray is unchanged.</p><p class="note">These six views deliberately show large errors. Multiple affordances may be physically plausible at one location; the figures measure agreement with the dataset's single-class encoding. They do not prove the model lacks physical understanding or that an annotation should be changed.</p></section>
CASES
<section><h2>4. Next direction</h2><p><strong>Prioritize foreground-ranking correction.</strong> A proposed E22 can train a small residual adapter on frozen OpenAD point features while keeping canonical text queries fixed. Unlike rejection, it can promote a different foreground action.</p>
<p>This is a supervised extension beyond the frozen decision-rule studies. It is only a proposal: no E22 model has been trained and no gain is promised. Define a fixed protocol and new object-disjoint development/confirmation groups, excluding the 1,500 E20/E21 development objects already examined. Learned correction can add false alarms, so the joint goal must be tested again.</p>
<p>Spatial diagnosis identifies failure patterns, not a unique cause. Geometry, annotations and point–text alignment may all contribute. Independent evaluation is needed for stronger generalization claims.</p></section>
</main></body></html>'''
page=page.replace('BUDGET_IMAGE',picture('confirmation_error_budget.png')).replace('CASES',''.join(sections))
(HERE/'E21_Error_Review.html').write_text(page)
verification={'status':'verified','analysis_runtime':r['provenance']['python_version'],'numpy':r['provenance']['numpy_version'],
 'phase_budgets_independently_match_confusion_matrices':True,'view_rows':2400,'fitting_objects':600,
 'neighbor_totals_match_all_view_rows':True,'unique_visual_case_objects':6,'all_pngs_decodable':True,
 'visual_inspection':'All six case panels and the error-budget chart inspected; matched cameras, legends and labels legible.',
 'no_training_or_threshold_changes':True,'no_new_model_inference':True,
 'artifact_sha256':{p.name:sha(p) for p in sorted(HERE.iterdir()) if p.is_file() and p.suffix in ['.png','.md','.json','.py','.html','.csv'] and p.name!='DIAGNOSTIC_VERIFICATION.json'}}
(HERE/'DIAGNOSTIC_VERIFICATION.json').write_text(json.dumps(verification,indent=2)+'\n')
target=HERE.parent/'T14_E21_Error_Review_Package.zip'
with zipfile.ZipFile(target,'w',zipfile.ZIP_DEFLATED) as z:
 for p in sorted(HERE.iterdir()):
  if p.is_file():z.write(p,'E21_Error_Review/'+p.name)
assert zipfile.ZipFile(target).testzip() is None
print('Verified diagnostic accounting and created:',target)
print('Standalone HTML bytes:',(HERE/'E21_Error_Review.html').stat().st_size)
