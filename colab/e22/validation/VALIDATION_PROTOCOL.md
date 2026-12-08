# E22 locked official-validation protocol

Use the exact verified epoch-5 residual adapter from the E22 T4 run ending in
223543-704259. Verify the smoke, training, development and confirmation record
hashes and the selection rule before loading that adapter. No fitting, threshold
adjustment or alternate epoch is allowed.

Primary comparison: canonical OpenAD and epoch-5 adapter on all 2,285 official
validation objects (9,140 partial views). Secondary control: the same paired
comparison on the aligned 2,285 full shapes using the same partial-trained
checkpoint and weights. Keep results separate; the full-shape control cannot
substitute for the primary result. Earlier experiments used this validation
set, so these results are exploratory reused-validation evidence.

Use Tesla T4, the locked E22 OpenAD source and canonical CLIP input, torch
2.5.1+cu121, NumPy 1.26.4, float32, and the same shape-ID geometry seed as
E19/E22. Require the relevant pinned GPU packages; record whether the entire
package inventory matches E22. The unchanged baseline and adapter share one
point-feature pass per object. Compare the baseline per-object count hash
to the verified E19 reference; a mismatch must be investigated before claiming
historical baseline parity, even if the within-run comparison remains paired.

Prespecify higher pooled 18-action mIoU and lower background-point FPR as
the two primary outcomes. Report paired 95% intervals from 2,000 object
bootstrap draws using seed 20261115. The joint criterion passes only if the
mIoU interval lies entirely above zero and the FPR interval entirely below
zero. Also report recall, per-action metrics, negative-object alarms with the
E19 label audit, and point-label transitions. The adapter may add alarms.
Report both conditions without dropping regressing actions or objects.

A two-object smoke check verifies model, inputs, and hashes but records no
metrics and cannot count toward the experiment. CPU is allowed only for that
engineering check. No repeat experiments or settings are selected from the
official validation results.
