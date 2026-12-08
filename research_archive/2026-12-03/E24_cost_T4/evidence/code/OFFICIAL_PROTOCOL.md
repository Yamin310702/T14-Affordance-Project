# E24 locked official validation

Specified before E24 official-validation scores. Freeze the confirmed
three-seed E23 E22-style epoch-10 ensemble and subtract exactly 0.5 from
its background logit. The baseline is canonical OpenAD without adapter
or offset. Include the unshifted epoch-10 ensemble as a secondary control.
No fitting, new seed, checkpoint choice or offset search is allowed.

Primary evaluation: 2,285 validation objects and all 9,140 partial views.
Secondary full-shape control: the same 2,285 objects with one full shape
each, using the same partial-trained checkpoint. Keep the two results
separate. These official-validation objects were examined in E19–E22;
report the new comparison as exploratory reused-validation evidence.

Require the exact confirmed input/code/checkpoint hash chain and E23
epoch-10 weight hashes. Use real T4, Python 3.10, torch 2.5.1+cu121,
NumPy 1.26.4, the pinned CLIP/CUDA packages, float32, and the established
shape-ID sampling seed. Baseline and both adapter conditions share
one feature extraction per object. Compare the baseline per-object count
fingerprint to verified E19; investigate discrepancies before interpreting
historical comparisons. Preserve failed runs and do not overwrite output.

For the fixed candidate versus canonical OpenAD, report pooled macro
18-action mIoU, background-point FPR, foreground recall and 2,000 paired
whole-object bootstrap intervals, using E24's seed 20261117 and fixed
18-class resampling denominator (zero IoU for an empty union). All three
targets pass only if the mIoU interval clears zero upward, FPR interval
clears zero downward, and recall point-estimate loss is no greater than
2 pp. Separately report whether the entire recall interval is above
or at −2 pp. Report the unshifted model, per-action support/IoU,
negative-object alarms and point transitions as secondary results.
Do not select a model using the control or validation outcomes.

Use the same label-audit-v2 rule: exclude the 14 contradictory object/action
pairs only from eligible negative-object alarm denominators, while retaining
all labels and objects for localization. A two-object smoke check on each
input type verifies the execution path without reporting research metrics.
The full CUDA evaluation requires a completed matching T4 smoke record.
CPU is allowed only for that engineering check.
