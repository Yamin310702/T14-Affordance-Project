**Later update:** the T4 development run was also verified; see [T4 results and next validation step](../E20_colab_T4_development/README.md). The CPU record below is preserved as the initial feasibility screen.

# E20: initial CPU development result

A new global background-margin calibration is promising on training-only development data. These results are not official validation scores, cannot be compared directly with E19's 40.29% validation baseline, and do not establish a final T4 improvement.

The point model, text encoder, canonical labels and checkpoint are frozen. At each point, increase the `none` logit by b. This removes weak foreground predictions without changing foreground action rankings. The fixed calibration grid and joint selection rule were written before E20 inference. Settings were not chosen using E19 validation scores or the confirmation outcome.

| Official-training group | 18-action mIoU: baseline → adjusted | Background-point FPR: baseline → adjusted |
| --- | ---: | ---: |
| Calibration | 46.80% → 47.36% | 29.20% → 17.97% |
| Locked confirmation | 48.19% → 49.32% | 32.12% → 20.11% |

Calibration selected **b=0.75**, then the same value was locked before evaluating the other 200 objects. On that locked confirmation group, the paired object-bootstrap 95% interval for the mIoU difference is **[+0.31, +2.01] percentage points**, and for background-point FPR difference is **[-13.65, -10.59] percentage points**. Both satisfy the predeclared directional interval criterion for this development check.

The macro average of per-action negative-object any-point alarm rates on confirmation changes from **2.815% to 2.195%**. All evaluated positive-b candidates were checked to add no foreground action point and no per-action object alarm relative to their paired baseline. This monotonicity does not guarantee an IoU gain; the observed IoU gain still needs validation.

## Scope and limitations

The two groups contain 200 different official-training objects each, selected deterministically for action coverage and category balance. All 18 actions are represented. No selected object overlaps validation; the original split contains 16,082 training objects and 2,285 validation objects. The confirmation objects were withheld from scalar selection, but may have been used during checkpoint training. This is not unseen-object model validation. Category-balanced, label-aware selection is not a random sample of the eventual validation population, and bootstrap intervals describe uncertainty within this selected object distribution.

This experiment used CPU and the local software stack. The T4 notebook regenerates calibration and confirmation on its own device/software and refuses a mismatched lock. Do not force the CPU value into a CUDA validation run and call it the same-stack protocol. The official validation set has been examined in earlier work and motivated this method; its future evaluation will remain exploratory reused validation.

## Next action in Colab

Open **T14_E20_Development_T4.ipynb**, select T4, upload **T14-E20-assets.zip** (about 50 MB), and run top to bottom. It uses readable helper cells, a small 200+200-object data package, the unchanged checkpoint, automatic upload checks and result exports. Neither the 1.64 GB backup nor the E19 validation ZIP is needed for this development stage. The notebook stops after training-only confirmation.

If T4 results remain promising, freeze the T4-selected b and evaluate a separate paired baseline-versus-adjusted comparison on official validation partial views and the full-shape control. Keep any unfavorable result. This next validation experiment has not yet run.

All four unit tests, both full 200-object CPU phases, input/source hashes, the b=0 equivalence checks and alarm monotonicity checks passed. The protocol and exact source snapshot are preserved in the E20 research archive. E19 evidence/results are unchanged. No Git push was performed.
