# E23 matched technique comparison: verified T4 results

**The E22-style weighted cross-entropy adapter won development at epoch 10.**
Its three-seed ensemble passed the joint mIoU/background-FPR criterion on
the 800-object confirmation set, but missed the prespecified practical
stability rule because foreground recall dropped by 7.93 percentage points
(pp), compared with the allowed 2.00 pp. None of the four paper-inspired
adaptations beat the matched E22-style recipe under the development rule.

## Development: choose a candidate

All 18 training runs (six recipes × three seeds) completed ten epochs and
saved 54 checkpoints. Below are the best qualifying checkpoints on the 400
development objects. Language training had no qualifier; its highest-mIoU
checkpoint is shown for context. Measurements are percentages.

| Recipe | Epoch | mIoU18 | Background FPR | Foreground recall |
| --- | ---: | ---: | ---: | ---: |
| Canonical OpenAD | — | 48.32 | 28.31 | 89.07 |
| **E22-style weighted cross-entropy (selected)** | 10 | **49.83** | **17.83** | 81.53 |
| Distillation (strongest paper-inspired variant) | 10 | 49.43 | 20.28 | 81.77 |
| Contrastive | 2 | 48.98 | 24.67 | 83.61 |
| Object context | 2 | 48.89 | 22.72 | 82.31 |
| E23 split loss | 2 | 48.84 | 23.44 | 82.94 |
| Language training (did not qualify) | 10 | 48.37 | 20.39 | 81.17 |

Only the locked winner was needed for confirmation because it was also the
prespecified matched E22-style comparator. Other recipes were evaluated on
development only. The result ranks these small T14 adaptations under the
shared budget, not the published methods themselves.

## Locked confirmation: 800 objects, 3,200 partial views

| Metric | Canonical | Epoch-10 ensemble | Change (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| 18-action mIoU | 50.0216% | 51.3012% | +1.2796 | +0.1470 to +2.1906 |
| Background-point FPR | 28.3493% | 16.9476% | −11.4016 | −12.2240 to −10.6385 |
| Any-foreground recall | 88.9322% | 81.0037% | −7.9285 | — |

Both primary intervals clear zero in the intended direction, and all three
individual seeds had better mIoU and lower background FPR point estimates.
All three seeds also had lower recall. The primary intervals use 2,000 paired
whole-object bootstrap draws and condition on the fitted ensemble; they do
not quantify variation across arbitrary training seeds. The joint result
meets the practical magnitude targets of +0.50 and −1.00 pp, but fails the
recall guardrail. This does not establish a low-cost or deployment-ready
improvement.

The ensemble removed 305,824 baseline background false-positive points and
added five. It corrected 40,321 wrong foreground action labels and
introduced 41,297 new wrong-action labels. Total wrong foreground labels
fell from 641,870 to 584,377 because many previously wrong predictions
became foreground misses. It also lost 289,769 correct action labels
(either missed or relabeled). Class changes were mixed: for example, layable
increased 9.73 pp (12 positive objects) and contain decreased 5.02 pp
(159 positive objects). These are descriptive, with particularly limited
support for rare classes.

On the two unused paraphrase templates, the selected adapter had lower mIoU
than the matched canonical model under the same wording (27.08% → 25.61%
and 28.05% → 25.39%). This is a secondary wording stress test for the
locked E22-style winner, not a confirmation test of the language recipe.

## What to conclude

The original adapter recipe is the strongest candidate in this comparison,
but the epoch-10 version trades away substantial foreground recall. The
confirmation objects were new to E23 adaptation and selection, but came
from official training and may have been seen by pretrained OpenAD. No E23
official validation or independent evaluation ran. Do not compare the
absolute confirmation mIoU with earlier official-validation scores.

Keep this epoch-10 result frozen. If a new experiment is needed for the
proposal, incorporate the recall guardrail in **development selection**,
not only the final confirmation rule, and use a new evaluation partition.
Do not choose an earlier E23 epoch using these confirmation outcomes.

## Evidence

The three ZIPs are progressive exports of one run; the complete one ends
in `030146-794215.zip`. Recorded epoch work totaled 2,901 seconds (48 minutes,
21 seconds), excluding feature extraction and evaluation. Earlier exports
end at training and development. The analysis matched the source, input and
54 checkpoint hashes, verified the lock chain, and recomputed label audits,
predictions-based metrics, leaderboard, and intervals without new model
inference or running code from the uploads.

[Development leaderboard](E23_Development_Leaderboard.csv) ·
[Recomputed analysis](E23_T4_Analysis.json) ·
[Verification record](E23_T4_Verification.json)
