# E22: correct wrong action labels on frozen OpenAD

**Start here:** Open [the E22 notebook](T14_E22_Residual_Adapter_T4.ipynb) in
Colab, select **T4 GPU**, and upload [the asset ZIP](T14-E22-assets.zip)
(145 MB) through the Files panel into `/content`. Run sections 1–7 to finish
the T4 smoke check. If it passes, proceed to training and development.
Training needs about 17 GB temporary feature space, plus 1 GiB headroom.
Export evidence after each completed phase. Confirmation is skipped if no
development checkpoint qualifies.

The original T4 run completed; see [verified results](E22_T4_Results.md). This
guide documents the run procedure. The separate [locked official-validation report](E22_Full_Validation_Results.md) is also available.

## 1. Decide what success means

E21's threshold removed false alarms but left about 95% of wrong-action
points unchanged on its confirmation subset. E22 tests whether a small
supervised adapter can change the action ranking and improve both primary
metrics on the same points:

- Higher pooled 18-action macro mIoU (exclude `none`).
- Lower background-point false-positive rate: predicted action among
  points annotated `none`.

Also report foreground recall, per-action IoU and support, negative-object
alarm rate with the same E19 label-audit-v2 rule, and the number of wrong action
labels corrected versus new wrong action labels introduced. The method can
add false alarms, so their reduction has to be measured.

## 2. Keep these groups separate

| Group | Objects | Purpose |
| --- | ---: | --- |
| Adapter training | 1,000 | Learn the adapter weights and compute loss weights. |
| Development | 250 | Choose a qualifying checkpoint from the fixed candidates. |
| Confirmation | 350 | Evaluate only the frozen checkpoint against baseline. |

Use the exact IDs in [E22_split_manifest.json](E22_split_manifest.json). All
three groups are object-disjoint; every partial view of an object stays in its
group. None of the 400 E20 or 1,100 E21 development objects enters these groups.
Official validation labels do not enter selection, training or scoring.
The split uses label coverage first (minimum 20 training and 5 per evaluation
group per action), followed by category proportion matching against the
remaining pool. Because of the coverage rule, this is not a random sample;
the rarest action estimates may still be noisy.

All objects come from official training. They are fresh for this adapter
experiment, but the released OpenAD checkpoint may already have seen them.
This is a supervised study of the 18 canonical actions; it does not establish
unseen-action or unseen-object generalization.

## 3. Build one model and smoke-test it

Fixed first-run recipe, implemented before examining E22 scores:

- Baseline: released partial-trained OpenAD PN2; canonical CLIP queries;
  no adapter and no background threshold. Freeze both encoders in evaluation
  mode. Use the same views, sampling seeds and point features for the baseline
  and adapter.
- Adapter: `f + Linear(64, 512)(GELU(Linear(512, 64)(f)))`. Initialize
  the last layer, including bias, to zero. Use the existing OpenAD cosine
  scoring and argmax over all 19 classes, including `none`. Do not add
  a threshold sweep or change prompts.
- First-run schedule: seed 20261115, 10 epochs, AdamW at learning rate 0.001
  and weight decay 0.0001, one object's four views per update, reshuffle objects
  deterministically per epoch. Train only the adapter. Use weighted 19-class
  cross-entropy: from adapter-training point counts only, set each relative
  weight to the square root of the median class count divided by that class's
  count, clipped to [0.5, 3]. Fail preflight if any class has zero support.
  Save epochs 2, 5 and 10 as the only development candidates.
- Smoke check on two adapter-training objects: zero-initialized adapter must
  match baseline logits and labels; verify finite loss, a nonzero adapter
  gradient and unchanged backbone parameters after an update. Use a separate
  smoke state; restart from initial weights for the real run. Before a full
  Colab run, repeat the smoke check on a real T4.
- Plan feature storage before extraction: 512-channel float32 point features
  are about 26.8 GB for all 1,600 objects at 8,192 points per object
  (16.8 GB for training alone). Stream by object or use verified disk shards. The existing E21 margin cache cannot train
  this adapter.

The numeric settings are a fixed starting recipe, not claimed optimal. Record
the final implementation and any pre-run changes before viewing the scores.

## 4. Train, select and freeze

Train only on the 1,000 training IDs. On development, compare checkpoints
from epochs 2, 5 and 10 with the unchanged baseline. A candidate qualifies only
if it strictly improves mIoU **and** strictly lowers background FPR. Choose the
highest development mIoU among qualifiers; break ties with lower FPR, then
earlier epoch. If no checkpoint qualifies, report that outcome and stop,
without using confirmation to choose another method.

Save the selected epoch and weights, data IDs, code and checkpoint hashes,
scores for all three candidates, and hardware/software versions. Freeze the
choice before opening confirmation results.

## 5. Confirm once and interpret

Run the locked candidate and canonical baseline on the same 350 objects.
Use 2,000 paired whole-object bootstrap resamples with seed 20261115.
Call the joint goal supported on this subset only if the 95% interval for
mIoU change is entirely above zero and the interval for background FPR
change is entirely below zero. Otherwise report the observed changes and
uncertainty without retuning. Official validation is a later, separate step;
those objects have already been examined in earlier experiments.

For the team: the runner can handle the eventual T4 smoke check and preserve
the logs; the analyst verifies exclusions and hashes, then measures how many
wrong-action points were corrected and whether alarms and recall improved.
