# T14 complete experiment results and improvements

Updated 21 November 2026. The strongest final result is **E24 on reused
official partial-view validation**: 18-action mIoU increased from 40.29%
to 40.75%, background-point false-positive rate fell from 28.61% to
27.44%, and foreground recall fell by only 0.73 percentage points (pp).
Paired intervals supported the two improvements and the 2 pp recall allowance.

This is a history of separate comparisons, not one cumulative learning
curve. Percentages below cannot be added. Older runs include different
models, query vocabularies, metrics, object subsets and devices.

## Final official-validation comparison

E20, E22 and E24 share exactly the same canonical per-object baseline counts
within each input setting. All use the same partial-trained OpenAD checkpoint.
The common partial-view baseline is mIoU18 **40.29%**, background FPR **28.61%**
and any-foreground recall **86.72%**. The full-shape baseline is **35.05%**,
**28.09%** and **75.36%**, respectively. Each setting contains 2,285 objects.

| Experiment | Input | Method mIoU18 | mIoU change (pp) | Method background FPR | FPR change (pp) | Recall change (pp) | Joint mIoU/FPR interval test |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| E20 | partial | 40.42% | +0.13 | 16.15% | -12.46 | -10.52 | Not met |
| E22 | partial | 40.52% | +0.23 | 25.94% | -2.67 | -1.74 | Not met |
| E24 | partial | 40.75% | +0.46 | 27.44% | -1.17 | -0.73 | Pass |
| E20 | full | 33.45% | -1.59 | 15.15% | -12.94 | -15.28 | Not met |
| E22 | full | 34.53% | -0.51 | 25.58% | -2.51 | -2.71 | Not met |
| E24 | full | 35.12% | +0.08 | 27.26% | -0.83 | -0.69 | Not met |

E24 is the final selected method for the project's primary partial-view
setting: a three-seed E23 E22-style epoch-10 ensemble with a fixed 0.5
subtraction from its background logit. It did not establish an mIoU gain on
full shapes. E20 lowered false positives more, but lost substantially more
foreground recall. The strongest false-alarm suppression is not automatically
the best result for the project.

The primary E24 changes and paired 95% intervals are:

| Outcome | Change | Paired 95% interval |
| --- | ---: | ---: |
| mIoU18 | +0.4635 pp | +0.1288 to +0.9787 pp |
| Background-point FPR | −1.1689 pp | −1.3713 to −0.9696 pp |
| Any-foreground recall | −0.7252 pp | −0.8640 to −0.5980 pp |

The benefit is modest and conditional on this fitted ensemble and reused
validation set. These intervals do not account for the entire adaptive
experiment history. Independent labeled evaluation is still needed for a
strong unseen-data generalization claim.

Sources: [E20](../e20/E20_Full_Validation_Results.md),
[E22](../e22/E22_Full_Validation_Results.md),
[E24](../e24/E24_Official_Results.md).

## E01 to E18 historical experiments

E01–E05 used earlier adapted OpenAD evaluation and replacement-name queries.
Their reported mIoU included the background class and must not be compared
directly with the modern canonical 18-action baseline. E08–E16 used an
unofficial Espresso-3D reimplementation with Affogato-pretrained weights;
their aIoU is a different metric from OpenAD mIoU.

| Experiment | What was tested | Measured result or improvement | Interpretation |
| --- | --- | --- | --- |
| E01 | Adapted OpenAD baseline, full and partial inputs | Reported full mIoU 14.4121%, partial 12.4964% under the historical setup. | Starting reproduction record, not the modern canonical baseline. |
| E02 | Selected failure inspection | Poor clothe, wrap and pour predictions; no aggregate improvement measured. | Qualitative diagnosis only. |
| E03 | One-object CPU check | Sample mIoU 0.5962%. | Feasibility, not a benchmark improvement. |
| E04 | Same one-object MPS check | Sample mIoU 0.5962%. | Device feasibility; no added research gain. |
| E05 | Broad MPS evaluation on 9,140 partial views | Historical point-pooled mIoU 12.5364%. | Reproduction/analysis baseline, not evidence of a successful method. |
| E06 | Unofficial model compatibility smoke | Tensor/device path ran with random weights and synthetic text. | No semantic accuracy measurement. |
| E07 | Single-case inference with Affogato weights in the unofficial implementation | Finite predictions on the selected vase/pour case. | Runnable inference, not a quantitative gain. |
| E08 | Three paraphrases on one selected vase | One phrase: aIoU 16.42% → 18.20% (+1.78 pp); ensemble 12.45%. | One positive qualitative-development example; averaging hurt. |
| E09 | Ten selected positive pour objects | aIoU 6.10% → 6.84% (+0.74 pp); paired interval +0.36 to +1.20 pp. | Small selected-positive development gain. |
| E10 | Twenty fresh positive pour objects | aIoU 9.47% → 9.99% (+0.52 pp); interval −0.31 to +1.35 pp. | Gain uncertain on the next group. |
| E11 | Twenty positive grab objects | aIoU 12.89% → 16.31% (recorded delta +3.43 pp); interval −1.67 to +10.06 pp. | Suggestive, imprecise action-specific effect. |
| E12 | Five actions, 20 positive objects each; CPU/MPS repeat | Original → selected phrase aIoU: grab 11.13 → 11.24; pour 11.92 → 12.84; wrap 6.83 → 6.94; accommodate 2.09 → 3.61; unlock 3.76 → 4.66 (%). | Action-specific gains; no universal prompt ensemble benefit. Device rerun is not an independent sample. |
| E13 | Forty fresh positive objects per action | Grab +5.85 pp (interval +1.59 to +11.00); pour +0.44; wrap −0.73; accommodate +0.34; unlock +0.56. | Grab gain supported; wrap worsened; other intervals crossed zero. |
| E14 | Twenty positive and 20 negative objects per action | Positive aIoU changes: grab +1.56, pour +0.47, wrap +0.41, accommodate +0.04, unlock −0.73 pp. At diagnostic threshold 0.5, accommodate alarms rose 6/20 → 13/20 negatives. | Positive localization gains can increase false alarms; positive-effect intervals were uncertain. |
| E15 | Threshold calibration | Calibrated thresholds collapsed to empty/background predictions; original prompt detected 0/20 positives for all tested actions. | Unsuccessful operating-point selection. |
| E16 | Accommodate operating-point study | aIoU 3.64% → 5.99% (+2.35 pp; interval +0.26 to +5.33). At diagnostic 0.5 threshold, negative alarms 4/20 → 19/20. The fixed alarm cap selected zero positive detections. | A localization gain, but no useful constrained operating point. |
| E17 | Canonical training-associated names vs replacement names on OpenAD | Partial mIoU18 about 10.76% → 40.39%; full 7.87% → 35.18% when switching to canonical names. | Vocabulary-sensitivity diagnosis, not a new trained model or an unseen-action result. |
| E18 | Earlier selected paraphrases transferred to OpenAD, 1,941 shapes | CPU unlock global IoU 0.09% → 12.36% versus original sentence; canonical word 3.65%. Positive-object mean IoU gain +8.40 pp (interval +5.69 to +11.42). Negative-object any-point alarms 0.34% → 1.61%. | Action-specific improvement with an alarm cost; the other four tested actions did not show a comparable gain. |

Historical sources:
[complete E01–E16 evidence map](../../research_archive/2026-10-11/ALL_EXPERIMENTS_PROPOSAL_MAP.md),
[E17 report](../../research_archive/2026-10-11/seen_query_comparison/RESULTS.md),
[E18 CPU report](../../research_archive/2026-10-11/E18_openad_prompt_transfer/RESULTS.md).
The E18 CPU and MPS values vary slightly; the row above uses the CPU report.

Affostruction was preflighted but inference was not completed. A teammate's
Affogato preview is a qualitative artifact. Neither supplies a verified
quantitative improvement in this experiment history.

## E19 to E24 modern experiments

| Experiment | Method and result | Outcome |
| --- | --- | --- |
| E19 | Frozen OpenAD prompt comparison on official partial views: canonical 40.29% mIoU18; one paraphrase 16.09%; three-map averaging 16.52%. Full-input canonical 35.05%, paraphrase 10.68%, averaging 11.71%. | Proposal's prompt-averaging hypothesis was not supported. Alarm suppression came with severe recall loss. |
| E20 | A single background rejection margin, b=0.75. Passed directional improvement on training-only confirmation, but official partial-view gain was only +0.13 pp and uncertain. | Rejection reduced alarms while losing recall; official joint criterion failed. |
| E21 | Action-specific thresholds with support restrictions. Global b=0.5 won selection; action-specific candidates did not improve selection mIoU. Confirmation gain +0.03 pp was uncertain. | No evidence that the tested action-specific calibration was better. No official-validation run. |
| E22 | Small supervised residual adapter with frozen OpenAD/CLIP. Epoch 5 passed training-only confirmation. Official partial-view mIoU +0.23 pp was uncertain despite lower background FPR. | Learning helped on confirmation; reliable joint transfer to official validation was not established. |
| E23 | Six matched recipes × three seeds. E22-style epoch 10 won development. Confirmation mIoU +1.28 pp and background FPR −11.40 pp passed the directional interval test, but recall fell 7.93 pp. | The original objective beat the paper-inspired adaptations on development. The practical recall rule failed. No E23 official-validation run. |
| E24 | Frozen E23 ensembles plus a fixed development-selected background offset. Epoch 10, offset 0.5 passed confirmation and the primary official partial-view test, including the recall guardrail. | Best-supported final balance under the project's criteria. Full-shape mIoU improvement remains uncertain. |

E19 single-paraphrase and three-map partial-view mIoU changes versus canonical
were −24.20 and −23.77 pp, respectively. This negative result motivated later
experiments; the final trained-adapter extension is not evidence that the
original prompt-only hypothesis succeeded.

Sources: [E19](../e19/E19_T4_Results_Analysis.md),
[E21](../e21/E21_T4_Results_Analysis.md),
[E22](../e22/E22_T4_Results.md),
[E23](../e23/E23_T4_Results.md),
[E24 confirmation](../e24/E24_Recall_Results.md).

## Confirmation results on different object groups

These are each paired against their own canonical baseline. The groups differ;
do not read their absolute mIoUs as a continuous progression.

| Experiment | Confirmation scope | mIoU18 baseline → method | mIoU change (pp) | Background FPR change (pp) | Recall change (pp) | Joint directional interval test |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| E20 | 200 training confirmation objects | 48.19% → 49.32% | +1.13 | -12.01 | -7.24 | Pass |
| E21 | 300 training confirmation objects | 49.52% → 49.55% | +0.03 | -8.54 | -5.59 | Not met |
| E22 | 350 training confirmation objects | 49.33% → 50.44% | +1.11 | -2.79 | -1.82 | Pass |
| E23 | 800 E23 confirmation objects | 50.02% → 51.30% | +1.28 | -11.40 | -7.93 | Pass |
| E24 | 800 different E24 confirmation objects | 48.26% → 51.45% | +3.18 | -1.11 | -0.50 | Pass |

The 2 pp recall limit was not an original E20 requirement. E23 explicitly
failed its stronger practical rule due to recall. E24 put the recall allowance
into development selection before the new confirmation. E21, E23 and E24
confirmation scores are not official-validation scores. All these groups are
within official training and may have been seen by the released backbone.

## What the technique comparison found

E23's per-method development winners were:

| Recipe | Epoch | mIoU18 | Background FPR | Foreground recall |
| --- | ---: | ---: | ---: | ---: |
| Canonical OpenAD | — | 48.32% | 28.31% | 89.07% |
| E22-style weighted cross-entropy | 10 | 49.83% | 17.83% | 81.53% |
| Distillation adaptation | 10 | 49.43% | 20.28% | 81.77% |
| Contrastive adaptation | 2 | 48.98% | 24.67% | 83.61% |
| Context adaptation | 2 | 48.89% | 22.72% | 82.31% |
| E23 split loss | 2 | 48.84% | 23.44% | 82.94% |
| Language adaptation (did not qualify) | 10 | 48.37% | 20.39% | 81.17% |

These were small controlled T14 adaptations, not reproductions of Aff3DFunc,
LM-AD, the ICRA distillation model or LASO. Only the locked E22-style winner
transferred to confirmation, so the leaderboard does not establish an
independent confirmation ranking of all methods.

## Final claim for the report or presentation

> We completed the prompt-strategy comparison and found that paraphrase
> averaging did not improve the canonical OpenAD baseline. Follow-up
> calibration and adapter experiments revealed a localization–recall trade-off.
> The final E24 configuration improved mIoU18 by 0.46 percentage points and
> reduced background false-positive rate by 1.17 points on reused official
> partial-view validation, while limiting foreground recall loss to 0.73
> points. Paired intervals supported both directional improvements and the
> 2-point recall allowance. Full-shape mIoU transfer remained uncertain.

The gains from different experiments cannot be added. The original low
replacement-name scores and final canonical scores use different vocabularies
and, for some historical records, different metric definitions; presenting
12.50% → 40.75% as the improvement of the final method would be misleading.
The fair final method comparison is **40.29% → 40.75%**.

Machine-readable modern metrics are in
[T14_Verified_Modern_Metrics.json](T14_Verified_Modern_Metrics.json);
[build_results.py](build_results.py) reproduces those paired tables from the
existing verified records.
