**Subsequent full validation:** [verified full-validation results](../E20_colab_T4_validation/README.md) are now available. The global adjustment reduced false positives but did not meet the joint validation criterion. The completed training-development evidence below is preserved unchanged.

# E20 T4 development results — verified

The T4 run reproduced the promising CPU development direction. Both 200-object phases completed. Calibration selected b=0.75, and confirmation used the exact locked calibration record on 200 different official-training objects. The joint directional interval criterion passed on this selected development confirmation group.

| T4 confirmation measure | Canonical baseline b=0 | Locked adjustment b=0.75 |
| --- | ---: | ---: |
| 18-action mIoU | 48.19% | 49.32% |
| 19-class mIoU (secondary) | 48.97% | 50.38% |
| Background-point false-positive rate | 32.12% | 20.11% |
| Any-foreground recall | 92.14% | 84.90% |
| Macro per-action negative-object any-point alarm rate | 2.815% | 2.195% |

The 18-action mIoU difference is **+1.13 percentage points**, with paired 95% object-bootstrap interval **[+0.31, +2.01] pp**. Background-point FPR changes by **-12.01 pp**, with interval **[-13.65, -10.59] pp**. Both intervals meet the predeclared directional criterion. These intervals use 2,000 paired whole-object resamples and are not intervals for the negative-object alarm macro average.

The calibration phase moved from 46.80% to 47.36% mIoU while background-point FPR moved from 29.20% to 17.97%. No confirmation or validation score selected the scalar.

## What this establishes

On the selected, category-balanced training confirmation group, the locked adjustment improves the localization/alarm tradeoff, though foreground recall also decreases. It is not a cost-free improvement for every point or class. Positive b only deletes weak action predictions and cannot repair wrong foreground rankings. All cached candidates were checked to add no action prediction or alarm relative to their paired baseline.

## What remains unestablished

These objects are from the official training split and may belong to checkpoint training. They are withheld from scalar fitting, not an unseen-object model test. The E19 full validation baseline of 40.29% is on different data; do not compare it with 49.32% here as a method gain. Category-balanced, label-aware selection is not a random population sample. There is one T4 seed/run. Both the model's generalization and the full-validation mIoU gain remain to be tested.

The next step is to keep the **T4-selected b=0.75 fixed** and compare b=0 with b=0.75 on the same full validation partial views, then the full-shape control with the same partial-trained checkpoint. Do not recalibrate or choose a new b from validation outcomes. Validation has already been examined in earlier studies, so that next analysis remains exploratory reused validation.

## Verification and provenance

I recomputed every calibration candidate and the confirmation results from the saved margins, foreground slots and labels, checked exact object manifests, input/code hashes, paired counts and alarm monotonicity, verified the confirmation's calibration-record hash, and recomputed both bootstrap intervals. All agree. The source ZIPs were treated as data; uploaded helper code was not executed.

Keep **T14-E20-20261114-200000-evidence-200647.zip** as the complete snapshot. The ZIP ending 200537 contains the same calibration result and no confirmation; it is not an independent repeat. Both original ZIPs and extracted final evidence are preserved at `/Users/yaminmyataung/Documents/ChatGPT/3D Vision Research/research_archive/2026-11-15/E20_colab_T4_development`. Machine-readable checks are in E20_T4_Verification.json.
