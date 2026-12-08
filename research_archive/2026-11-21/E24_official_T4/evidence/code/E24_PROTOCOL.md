# E24: foreground recall guardrail

E23's ensemble improved mIoU and background-point FPR on its confirmation
objects, with a recall loss far beyond the 2 pp limit. E24 freezes all nine
verified E22-style adapters (three seeds, epochs 2/5/10). It trains nothing.
Evaluate each epoch's equal-weight mean logits with a fixed background-logit
subtraction of 0, .10, .25, .50, .75, 1, 1.5 or 2. Positive offsets can restore
action predictions relative to that same checkpoint at zero offset, but may
restore false alarms or choose the wrong action. The no-adapter baseline uses
the original canonical OpenAD argmax, with no offset. Include unmodified E23
epoch 10 as a secondary comparison.

The 400 development objects deliberately reuse E23's development split; the
old E23 confirmation results motivated the recall guardrail but are not used
for E24 candidate scoring or selection. The 800-object confirmation group is
disjoint from development, official validation, and all 5,378 distinct
E20–E23 objects. This keeps the sole unused lift-positive object in
confirmation and gives development representation for all actions.
All views of each object stay together. The
original OpenAD backbone may have trained on these official-training objects.
Rare actions have limited representation. The manifest records support; the
coverage-then-category design is not a random sample or a power guarantee.

A candidate qualifies on development only if 18-action mIoU is strictly
higher, background-point FPR strictly lower, and any-foreground recall at
most 2.00 percentage points lower than canonical OpenAD on the same objects.
Choose higher mIoU, then lower FPR, then higher recall, then smaller offset,
then earlier epoch. Lock the exact choice before loading confirmation; if
none qualifies, stop. Canonical, the locked candidate and unadjusted epoch 10
share one frozen feature extraction per object. No re-selection after testing.

On confirmation, report whole-object paired 95% bootstrap intervals for mIoU,
background FPR and recall (2,000 shared draws; seed 20261117). In each
resample keep all 18 actions in the macro denominator, assigning zero IoU
if the class union is empty. The two primary intervals must
clear zero in the intended directions; the recall point estimate must stay
within 2 pp of baseline. Separately say whether the entire recall interval
also stays within the limit; that is stronger evidence for the guardrail.
Report secondary per-action IoU and support, annotation-audited negative-object
alarms, and changes in correct and wrong action predictions. Foreground recall
is any action on annotated foreground; it does not measure label correctness.

This is an adapter selection/confirmation study on the existing data.
No official validation or independent generalization test is performed.
