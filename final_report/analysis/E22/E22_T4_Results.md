# E22 T4: locked confirmation results

**E22 met the prespecified joint criterion on its 350-object confirmation
subset.** The epoch-5 adapter improved 18-action mIoU by 1.1134 percentage
points and reduced background-point false-positive rate by 2.7937 points.
The gain in mIoU is modest: the lower end of the 95% interval is only
+0.0373 points. This is supervised development evidence within the official
training distribution. The original OpenAD checkpoint may have seen these
objects. No E22 official validation or independent model test has run.

## Matched partial views: 350 objects, 1,400 views

| Metric | Canonical OpenAD | Locked epoch 5 | Change (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| 18-action mIoU | 49.3260% | 50.4394% | +1.1134 | +0.0373 to +1.9661 |
| Background-point FPR | 30.4314% | 27.6378% | −2.7937 | −3.3257 to −2.2740 |
| Any-foreground recall | 88.4176% | 86.5991% | −1.8185 | — |
| Macro negative-object any-point alarm rate | 1.4887% | 1.4513% | −0.0373 | — |
| Macro negative-object FP point fraction | 0.0996% | 0.0999% | +0.0003 | — |

Intervals are from 2,000 paired whole-object bootstrap draws, seed 20261115.
Both primary intervals clear zero in the prespecified direction. Background
FPR measures foreground predictions on points labeled background. The
negative-object metrics measure action alarms for an action absent from the
object annotation, and are secondary. They do not establish a general reduction
across all false-alarm definitions.

## What was selected and why

All 10 epochs trained on the 1,000 reserved training objects. All three fixed
checkpoint candidates improved the two primary point estimates on development.
Epoch 5 had the highest mIoU among them and was locked before confirmation.
Epoch 10 suppressed more background false positives but had a larger recall
drop and lower mIoU than epoch 5. It was not evaluated on confirmation.

| Condition | Dev mIoU18 | Dev background FPR | Dev foreground recall |
| --- | ---: | ---: | ---: |
| Canonical OpenAD | 50.56% | 28.91% | 91.04% |
| Epoch 2 | 51.22% | 24.31% | 88.89% |
| Epoch 5 (locked) | 52.08% | 25.84% | 89.44% |
| Epoch 10 | 51.19% | 17.19% | 81.83% |

## What changed in the predictions

- The adapter removed 39,211 existing background false positives and added
  5,724 new ones, a net reduction of 33,487 on the same background points.
- It corrected 19,336 previously wrong foreground action labels. It also
  introduced 25,383 wrong-action points that the baseline had either labeled
  correctly or missed. A further 6,413 baseline wrong-action points turned into
  foreground misses. Total wrong-action points on annotated foreground changed
  only from 274,878 to 274,512. The macro mIoU gain does not mean foreground
  action errors broadly disappeared.
- 11 of 18 action IoUs improved and 7 declined. Examples include openable
  +1.35 pp and pourable −8.02 pp. The largest gain, layable +9.57 pp, has only
  five positive objects. Class-level changes remain descriptive.

## Evidence and next step

All three exports are progressive snapshots of **one** T4 run. The complete
export is `T14-E22-20261114-221117-evidence-223543-704259.zip`. The earlier
exports stop after training and development, respectively. The latest ZIP
includes the locked epoch-5 weights, hashes, predictions and logs.

Reanalysis checked that the three stages used their reserved IDs, excluded all
1,500 E20/E21 development IDs, and used the prepared model, helper code, asset
and checkpoint identities. It verified the T4 smoke → train → development →
confirmation hash chain, recomputed training class counts and weights, matched
saved target labels to local inputs, and recomputed the action-negative masks,
selection, metrics, per-object counts and bootstrap intervals. Three
contradictory object–action pairs in development and two in confirmation
were excluded only from the relevant negative-object alarm denominators. No
model inference or retraining was performed in this review.

Keep epoch 5 frozen. The next meaningful measurement is a same-stack locked
comparison against canonical OpenAD on official validation, disclosing reuse
of that validation from earlier studies. Use the same points and sampling;
apply no new threshold or checkpoint selection. Independent evaluation would
be needed for a stronger generalization claim.

[Analysis JSON](E22_T4_Analysis.json) · [Verification](E22_T4_Verification.json)
