# E24 recall guardrail confirmation results

**E24 met all three prespecified targets on its 800-object confirmation
split.** The frozen E23 epoch-10 three-seed ensemble, with a 0.5 subtraction
from its background logit, improved 18-action mIoU and reduced background
false-positive rate while limiting foreground recall loss to 0.50 percentage
points (pp). The entire recall interval also stayed within the 2 pp limit.

The subsequent [official-validation report](E24_Official_Results.md) is now
available. The confirmation results below remain unchanged.

## Locked confirmation on 800 objects and 3200 views

| Metric | Canonical OpenAD | Locked E24 candidate | Change (pp) | Paired 95% interval (pp) |
| --- | ---: | ---: | ---: | ---: |
| 18-action mIoU | 48.2634% | 51.4451% | +3.1817 | +1.0156 to +4.5403 |
| Background-point FPR | 26.9298% | 25.8180% | −1.1117 | −1.4588 to −0.7398 |
| Any-foreground recall | 87.9124% | 87.4135% | −0.4989 | −0.7214 to −0.2783 |

The two primary intervals clear zero in the desired directions. Recall remains
slightly lower than canonical OpenAD; its full interval is above the allowed
−2 pp boundary. This meets the point-estimate guardrail and gives stronger
support that the loss stays within the allowance on this split.

Intervals use 2,000 paired whole-object draws, seed 20261117. The prespecified
bootstrap keeps all 18 action slots in each macro denominator, assigning
zero IoU when a class union is empty. It conditions on the frozen three-seed
ensemble and does not measure arbitrary training-seed variation.

## Development selected the checkpoint and offset

All weights stayed frozen. E24 compared three original E23 E22-style
ensembles (epochs 2, 5 and 10), each with eight fixed background offsets, on
the reused 400-object E23 development set. The selection rule required
higher mIoU, lower background FPR and no more than a 2 pp foreground recall
drop versus the canonical baseline.

The locked winner was **epoch 10, offset 0.5**. On development it changed
mIoU 48.3230% → 49.9763%, background FPR 28.3100% → 26.7150%, and recall
89.0656% → 88.5128%. The epoch and offset were locked before reading the
confirmation inputs.

## The recall and false-alarm trade-off

On these same confirmation objects, the unadjusted epoch-10 ensemble had
52.3497% mIoU, 16.1951% background FPR and 80.3131% foreground recall. Its
recall loss exceeded the allowance. E24 restores some rejected predictions:
compared with that unadjusted ensemble, it restored 220,201 correct
foreground labels, 46,618 incorrect foreground labels, and 269,038 background
false positives. The adjusted candidate gives up some of the unadjusted
model's mIoU and alarm reduction to recover recall, while still improving
both primary outcomes versus canonical OpenAD.

Relative to canonical, the locked candidate corrected 42,717 previously
wrong foreground labels and introduced 46,970 new wrong-action points.
Some wrong labels instead became misses. Total wrong foreground labels
changed from 611,047 to 600,972. Macro negative-object any-point alarm rate
changed 1.3991% → 1.2297%, and its FP point fraction changed 0.07846% →
0.07281%; these are secondary measures without separate interval claims.

Thirteen action IoUs improved and five declined. Some of the largest gains
were for sparse classes: pull +28.21 pp (two positive objects), layable
+9.00 pp (three), and lift +8.48 pp (one). Contain declined 1.64 pp and
support declined 0.85 pp. The macro result gives equal weight to all actions,
so sparse-class effects matter substantially. Class-level generalization
needs more supporting data; all per-action counts remain available in the
analysis JSON.

## Scope and next evaluation

The confirmation objects are disjoint from development, official validation
and all 5,378 distinct E20–E23 study objects. They came from official training,
so the original OpenAD checkpoint may already have trained on them. Split
construction deliberately ensured rare-action coverage and approximately
matched category proportions; it was not random sampling.

This is a positive fresh-object confirmation for adapter selection, not an
independent unseen-object test of the pretrained model. It does not show
that E24 will retain all three benefits on official validation. Keep the
epoch-10 ensemble and 0.5 offset frozen for a later official-validation
comparison with canonical OpenAD. Because that validation was previously
examined, describe it as exploratory transfer evidence. No additional
offset tuning should use its scores.

## Verified evidence

Both exports describe one run. Keep the complete archive ending in
`203012-684378.zip`. The earlier archive ends after development. Results and
lock files shared between the exports are unchanged; the later setup log
only appends another check that the CUDA dependencies were already installed.

The verification matched prepared helper and model-source hashes, all nine
frozen checkpoints, original E23 lock records, exact input identities, split
exclusions and target labels. The E24 canonical and three zero-offset
development prediction maps reproduce E23 exactly. Label audits and negative
masks, all 24 development candidates, the winner, confirmation counts and
the three intervals were recomputed from saved predictions. The unchanged
annotation audit found four contradictory pairs in development and three
in confirmation; exclusions affect only negative-object alarm denominators.

[Recomputed analysis](E24_Recall_Analysis.json) ·
[Verification record](E24_Recall_Verification.json) ·
[Development leaderboard](E24_Recall_Development_Leaderboard.csv)
