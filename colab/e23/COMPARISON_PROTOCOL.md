# E23 matched comparison: six recipes, one locked winner

This pre-scoring protocol extends the original E23 design. Reserve the original
1,200 training / 400 development / 800 confirmation objects for this one
comparison. No E23 scores were available when the candidates were specified.
Keep all earlier findings and checkpoints unchanged.

Canonical OpenAD is the shared no-adapter baseline. Fit six recipes on the
same training points and compare on the same development points:

| Recipe | Single difference from E23 split loss |
| --- | --- |
| E22-style | Use the original weighted 19-class cross-entropy. |
| E23 split | Foreground ranking cross-entropy plus balanced presence loss. |
| Contrastive | Add foreground text-anchor hard-negative margin (0.5), coefficient 0.25, inspired by Aff3DFunc. |
| Context | Feed each point local features plus 0.25 times centered per-view context pooled using action scores; same trainable adapter. Inspired by LM-AD. |
| Distillation | Add KL from verified E22 epoch-5 teacher, temperature 2 and weight 0.25 (with T² normalization). Inspired by ICRA 2024 distillation. |
| Language | Rotate canonical inputs and two fixed paraphrase templates during training. Inspired by LASO. |

These are controlled T14 adaptations. The contrastive variant uses text anchors
rather than reproducing Aff3DFunc's multilevel alignment; the distillation
teacher is E22 rather than the paper's published architecture. They neither
reproduce nor rank the papers themselves. The fixed teacher is used only on
adapter-training objects, not to supply development or confirmation targets.

All adapters use the same parameter count, frozen OpenAD/CLIP, class weights
from adapter-training labels, ten epochs, one object (four views) per update,
and E22's AdamW settings. Seeds 20261115, 20261116, 20261117 define shared
initialization and object order across methods. Cache one set of float32
training features on disk for all 18 fits; about 20.2 GB plus headroom.
Score equal-weight three-seed logit ensembles at epochs 2, 5, 10. Development
uses only canonical action queries and the original 19-way argmax.

Select independently within each method from candidates that strictly improve
mIoU18 and lower background-point FPR versus canonical. Maximize mIoU, then
minimize FPR, then favor earlier epoch. Apply the same metric ordering across
the per-method winners, breaking exact recipe ties by method name. If none
qualifies, stop before confirmation. The complete development leaderboard is
exploratory and ranks these implementations under this budget.

Lock the overall winner and E22-style comparator. If E22-style has no jointly
qualifying checkpoint, use its highest-development-mIoU epoch with the same
tie breaks as comparator only. Confirm on 800 objects with canonical OpenAD,
the winner and the comparator; no other recipe enters this split. Report both
ensembles, per-seed results, per-class metrics, action-label transitions, recall,
the existing negative-object audit, and paired whole-object 95% bootstrap
intervals (2,000 draws, seed 20261115). Compare winner against both baselines
when distinct. Relative to canonical, the joint criterion requires the mIoU
interval above zero and the background FPR interval below zero. Call it
practically promising and stable only with at least +0.50 pp mIoU, −1.00 pp
background FPR, recall drop ≤2.00 pp, and two of three seeds showing both
desired point-estimate directions. This bootstrap conditions on the fitted
ensemble; seed results are a separate stability check.

A secondary word-change stress test on the locked models uses two more
fixed templates never used in fitting or selection. Training templates
use the same verb phrases, so this tests new phrasing patterns for canonical
actions, not unseen actions or independent geometry. Do not choose the
winner using these prompt scores.

The two evaluation groups exclude all 3,100 E20–E22 study objects. Training
reuses 122 earlier E22 training objects; no old evaluation objects are used.
All IDs are from official training, so the released backbone may have seen
them. No reused official-validation scores enter selection. A subsequent fixed
validation check would still be exploratory; no independent test is secured.

Paper references: [Aff3DFunc (ACM MM 2025)](https://eprints.gla.ac.uk/360521/),
[LM-AD (MVA 2025)](https://arxiv.org/abs/2506.19312),
[Knowledge Distillation and Text–Point Correlation (ICRA 2024)](https://arxiv.org/abs/2309.10932),
and [LASO (CVPR 2024)](https://openaccess.thecvf.com/content/CVPR2024/papers/Li_LASO_Language-guided_Affordance_Segmentation_on_3D_Object_CVPR_2024_paper.pdf).
