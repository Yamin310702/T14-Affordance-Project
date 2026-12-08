# E24 · Matched comparison of paper-inspired techniques

Specified before scoring. Training and development reuse E23's reserved
1,200 and 400 objects for comparability (the fit recipe here differs). E23's
800 confirmation IDs are never loaded. E24 has 800 separate official-training
confirmation objects disjoint from every earlier E20–E23 study ID, as well as
official validation. All four views stay grouped. Some rare action classes
have very few eligible objects; report the exact support and do not generalize
class gains from them. OpenAD's released checkpoint may have seen these shapes.

## Methods and controls
- **Canonical**: unchanged OpenAD PN2 and 19 canonical queries.
- **Weighted CE**: matched E22-style adapter control, with original loss.
- **Split loss**: E23-style ranking + presence objective, matched control.
- **Contrastive**: split loss + 0.10 supervised contrastive loss inspired by
  Aff3DFunc (ACM MM 2025). Sample up to 16 foreground points per annotated
  action per object; contrast against other objects only, temperature 0.10.
  Anchors without a cross-object positive are skipped.
- **Context**: split loss with a pooled per-object feature branch and learned
  gate on the object-level action scores. Inspired by LM-AD (MVA 2025), which
  motivates richer conditioning. This is a small surrogate, not its query
  module, pretrained language model, or reproduction.
- **Distillation**: split loss + 0.25 KL at temperature 2 from the locked
  E22 epoch-5 adapter on teacher-correct annotated training points. Inspired
  by the ICRA 2024 distillation paper; its teacher/model and text–point
  correlation block are not reproduced. The teacher gives this arm access
  to previously learned information from E22; record that difference.
- **Language stress check**: diagnostic only. Use the first fixed E19
  paraphrase per action, leaving none unchanged, on the baseline and locked
  winner. Inspired by LASO's linguistic task; not a LASO test-set
  reproduction, and paraphrases do not choose a winner.

Freeze the point and text encoders, canonical prompts and score scale. For
all learned arms, run ten epochs with paired seeds 20261115/16/17, same
two objects per optimizer step, matched object shuffle per seed, AdamW
0.001/0.0001 and training-only E22 class weights. Use a single cache of
frozen float32 training features (~20.1 GB plus headroom). The context arm
adds trainable parameters and is a model comparison, not a size-matched
causal ablation. Use zero-initialized residuals and verify all arms start
with the same canonical scores.

## Selection and confirmation
For each method, average the three seed logits before argmax at fixed
epochs 2, 5 and 10. Development is the only leaderboard used for selection.
A candidate qualifies if mIoU18 increases and background-point FPR decreases
versus canonical OpenAD and foreground recall falls by no more than 2 pp.
Across all candidates choose highest mIoU18, then lowest FPR, earlier epoch,
then method name. All comparisons use unrounded values. If none qualifies,
report that no winner was found and never open confirmation for tuning.

Lock the winning method, epoch and all three weight hashes. Confirm only
that winner versus canonical OpenAD on the separate 800-object split.
Report the three individual seeds and the fixed ensemble; run the language
stress check separately on those same objects without changing the lock.
Use 2,000 paired object bootstraps, fixed seed 20261115. The joint criterion
requires both 95% change intervals to clear zero in the desired directions.
Call it practically promising only if the changes also meet +0.50 pp mIoU,
−1.00 pp FPR, the ≤2 pp recall loss guardrail, and at least two of three seeds
show both desired directions. Report per-action metrics, class supports,
transitions, and E19 label-audit-v2 negative-object alarms. No candidate
is established as better than every other learned arm on confirmation,
since only the selected winner transfers to it. Do not retune. This is
adapter confirmation, not an independent test of the pretrained backbone.
