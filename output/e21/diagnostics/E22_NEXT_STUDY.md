# Proposed E22 direction — not implemented or run

Recommendation: frozen OpenAD backbone and canonical CLIP text embeddings,
with a small learned residual adapter on its 512-dimensional point features.
The local archived source projects point features through conv1/bn1 to 512
channels before point–text cosine scores. An adapter can modify foreground
rankings; E20/E21 rejection cannot. Keep the identity/no-adapter path as the
matched baseline. This is a separately supervised extension of the project.

A small candidate architecture is a 512 → 64 → 512 residual MLP, applied per
point to the frozen features, with the final layer initialized to zero so the
initial adapted features reproduce the baseline. Keep the original text
embeddings, score definition, canonical action order and `none`. Decide loss,
normalization, training duration, optimizer and seed policy in a fixed protocol
before seeing any new evaluation results. No chosen hyperparameters or learning
rate are claimed to be optimal here.

Start with a single adapter design; use a no-adapter ablation. Add pooled object
context only in a separately specified ablation if justified; do not turn the
study into an unrestricted architecture search. Use a training-only label/support
audit to design sampling and avoid allowing frequent support/move points to
hide rare-action behavior. Report all 18 actions and foreground recall.

Create new object-disjoint development and confirmation groups excluding the
400 E20 and 1,100 E21 development objects already examined. Use the remaining
official-training pool for adapter training, keeping the new development and
confirmation IDs excluded. Record that the pretrained OpenAD checkpoint may
have seen all of them. Reused E21 fitting objects can enter adapter training if
explicitly disclosed; they cannot be called fresh confirmation. Only truly
independent evaluation would establish stronger generalization.

Use development only for a predeclared checkpoint/setting selection rule that
requires higher mIoU18 AND lower background-point FPR than canonical baseline.
If none qualifies, retain baseline and report no qualifying candidate. Freeze
before confirmation. Compute paired object intervals and the same label-audit-v2
negative-object alarms. A learned adapter may switch/add actions; no alarm
monotonicity guarantee applies. A same-stack full validation, if later run, must
use the frozen model and remain labeled exploratory reused validation.

Before spending a full GPU run: verify identity initialization matches baseline
scores and argmax, only adapter parameters receive gradients, group splits do
not overlap, and a small forward/backward smoke run works on real T4. Full point
features and all 19 scores are not stored in E21's margin cache; they require
new inference. Stream features or manage their storage explicitly; 512-channel
point features are much larger than the current margin cache.

No E22 code, feature cache, training run or performance claim exists yet. The
first task is to prepare the exact protocol and auditable dataset manifests.
