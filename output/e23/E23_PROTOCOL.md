# E23: test whether stronger foreground ranking transfers

> **Implementation update:** The [matched technique comparison](../../colab/e23/COMPARISON_PROTOCOL.md) extends this original design on the same reserved splits. Use the [run guide](E23_COMPARISON_START_HERE.md) for the current workflow. Run only the matched comparison on these splits.

**Status:** design and object reservations made before E23 scoring. The loss
has engineering checks only. A full runner, Colab notebook, and T4 experiment
are not yet available.

E22 reduced background FPR on primary official validation by 2.67 percentage
points (pp). The mIoU change was +0.23 pp, with a paired 95% interval of −0.16
to +0.74 pp. It corrected 111,312 wrong action labels but introduced 151,913
new wrong-action points. The next study tests whether directly supervising
the foreground ranking alongside the background decision gives a more
reliable joint benefit. This is a hypothesis.

## Keep evaluation separate

Use the fixed IDs in [E23_split_manifest.json](E23_split_manifest.json).
There are 1,200 adapter-training, 400 development and 800 confirmation
objects. All four views stay together. Development and confirmation exclude
all 3,100 E20–E22 study objects and are disjoint from each other, adapter
training, and official validation. Only adapter training may reuse objects
from E22's training split; no earlier calibration, selection or confirmation
objects are reused. Record class and category support. The support floor is
20 positive objects per action in training, eight in development and 12 in
confirmation. These are split construction constraints, not a power
calculation. The splits are deliberately enriched for rare action labels.

All three E23 groups come from official training. The original released
OpenAD checkpoint may have seen them. This gives a fresh evaluation of the
adapter fit and selection, with the limits of the existing checkpoint.
The previously used official validation can be a secondary transfer check
after locking. A stronger external claim requires a compatible independent
labeled dataset with a predefined action/background mapping and evidence
that objects and sources do not overlap model training. Such a dataset has
not yet been secured.

## One change to the training objective

Compare three methods on identical partial points: canonical frozen OpenAD,
an E22-style adapter retrained with the original weighted 19-class loss, and
the same adapter with the E23 split loss. Retain the E22 512→64→512 residual
adapter, zero-initialized final layer, float32 geometry and text features,
canonical prompts and learned backbone scale. Keep the backbone and text
encoder frozen. Neither adapter may add a threshold sweep. Predictions use
the original 19-way argmax. The historical epoch-5 result stays unchanged.

Use the same train objects, feature cache, ten-epoch budget, training-only
class weights, AdamW settings and checkpoint schedule as the E22 recipe, but
with the new split. Use three prespecified seeds: 20261115, 20261116, 20261117.
For each seed, share initial weights and object order between the two losses.
For the E23 loss, sum foreground-only weighted cross-entropy over the 18
actions and a binary presence loss based on the largest action logit minus
the background logit. For presence, average the foreground and background
group means equally when both exist; otherwise use the available group.
No weights or coefficients are fitted on the evaluation splits. Save both
loss components and verify complete per-seed checkpoints.

## Select once, then require stability

On the 400 development objects, for each recipe and each fixed epoch (2, 5,
10), average the three models' logits before taking argmax. This fixed
ensemble is the primary prediction rule; also report each matched seed.
Choose each recipe's epoch independently: a candidate qualifies if it has
both higher mIoU18 and lower background-point FPR than canonical baseline.
Maximize mIoU18 among qualifiers, then minimize FPR, then choose the earlier
epoch. If E23 has no qualifier, stop without opening confirmation. If the
E22-style comparator has no qualifier, lock its highest-mIoU candidate
(same tie break), label it nonqualifying, and retain it for comparison.
Hash all selected checkpoint weights and development decisions before
opening the 800-object confirmation data.

On confirmation, report the primary ensemble and all individual seeds at the
locked epochs. Use paired 95% whole-object bootstrap intervals with 2,000
resamples and seed 20261115 for each primary difference versus canonical
OpenAD. The primary joint gain requires the mIoU interval above zero and
the FPR interval below zero. To call it **practically promising and stable**,
also require point estimates of at least +0.50 pp mIoU and −1.00 pp background
FPR, a foreground recall drop no larger than 2.00 pp, and that at least two
of the three E23 individual seeds show both desired point-estimate directions.
Those are fixed project targets, not universal thresholds. The intervals
measure object variation conditional on the trained ensemble; they do not
measure all possible training seeds. Report the E22-style recipe on the same
objects; improvement over canonical alone does not show that the new loss
beats the original loss. Report the direct E23 vs E22-style paired intervals
and avoid a superiority claim if they do not support it.

Also report per-action metrics/support, foreground recall, negative-object
alarms under the existing label audit, and newly introduced versus corrected
action errors. Save null findings. No post-confirmation any othetuning or extra
seed selection. If more changes are needed, use a separately specified
study and a new evaluation partition.

Next implementation: reuse frozen features across the six fits (about
20.1 GB of float32 training features), add a T4 forward/backward smoke check,
and package the Colab runner and export audit. No E23 performance is known.
