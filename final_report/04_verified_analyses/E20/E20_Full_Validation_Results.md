# E20 full T4 validation — verified results

Both full runs completed with the T4-selected **b=0.75 unchanged**. False positives fell substantially in both input settings. Partial-view mIoU increased only slightly and its paired interval crosses zero. Full-shape mIoU decreased, with its interval entirely below zero. **The predeclared strong joint validation criterion was not met in either setting.**

This completes the locked E20 experiment; it is not a software failure or a reason to silently retune the validation bias. The promising training-only confirmation did not transfer reliably to this validation population.

## Primary results

| Input | Baseline 18-action mIoU | Adjusted mIoU | Difference (pp), 95% interval |
| --- | ---: | ---: | ---: |
| Partial views | 40.29% | 40.42% | +0.13 [-0.21, +0.52] |
| Full-shape control | 35.05% | 33.45% | -1.59 [-1.99, -1.13] |

| Input | Baseline background-point FPR | Adjusted FPR | Difference (pp), 95% interval |
| --- | ---: | ---: | ---: |
| Partial views | 28.61% | 16.15% | -12.46 [-12.95, -11.96] |
| Full-shape control | 28.09% | 15.15% | -12.94 [-13.47, -12.43] |

Intervals use 2,000 paired object resamples, seed 20261115, carrying all views with each sampled object and recomputing the global metric. “pp” means percentage points. The primary IoU macro excludes `none`; all 18 actions are defined for all full-run conditions. Background-point FPR is the fraction of annotated `none` points assigned any foreground action.

For partial views, the data support a large false-positive reduction but do not establish an mIoU improvement. The interval permits a small decrease or a small increase; do not call this equivalence or proven preservation. For full shapes, the adjustment loses about 1.59 pp mIoU while reducing false positives.

## Secondary outcomes and costs

| Input | Any-foreground recall: baseline → adjusted | 19-class mIoU: baseline → adjusted | Macro action negative-object alarm rate: baseline → adjusted |
| --- | ---: | ---: | ---: |
| Partial views | 86.72% → 76.20% | 41.36% → 41.64% | 2.523% → 1.991% |
| Full-shape control | 75.36% → 60.07% | 36.06% → 34.61% | 1.998% → 1.475% |

Any-foreground recall counts a true foreground point as detected if any action is predicted, even a wrong action. It falls by 10.52 pp on partial views and 15.28 pp on full shapes. The secondary alarm column is an unweighted mean of the 18 per-action annotation-negative-object any-point rates; it has no new aggregate interval here and differs from background-point FPR. Per-action denominators and rates remain in the exported tables.

Every positive-b prediction was checked pointwise: it either keeps the baseline action or changes it to `none`. No new action alarm is added. Thus alarm reduction is expected for this conservative family; the substantive localization question is whether removed false positives outweigh the cost of missed true regions. That gain was not established here.

## Per-action localization

On partial views, 10 actions improve and 8 worsen. On full shapes, 8 improve and 10 worsen. These action differences are descriptive; no class-IoU intervals or multiplicity-adjusted claims are added.

| Action | Partial A | Partial adjusted | Difference (pp) | Full A | Full adjusted | Difference (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| grasp | 44.41% | 44.21% | -0.19 | 41.77% | 42.30% | +0.54 |
| contain | 39.68% | 37.74% | -1.94 | 36.92% | 33.45% | -3.47 |
| lift | 14.16% | 14.44% | +0.28 | 13.26% | 14.03% | +0.77 |
| openable | 27.36% | 23.28% | -4.08 | 20.24% | 16.84% | -3.40 |
| layable | 39.03% | 43.78% | +4.74 | 36.04% | 38.32% | +2.28 |
| sittable | 57.98% | 59.12% | +1.14 | 53.78% | 51.19% | -2.59 |
| support | 55.81% | 55.59% | -0.21 | 46.31% | 42.72% | -3.59 |
| wrap_grasp | 42.24% | 41.79% | -0.45 | 38.66% | 38.99% | +0.34 |
| pourable | 43.86% | 43.94% | +0.09 | 33.08% | 34.23% | +1.15 |
| move | 48.67% | 42.37% | -6.30 | 42.31% | 31.95% | -10.36 |
| displaY | 60.38% | 59.87% | -0.51 | 28.04% | 17.23% | -10.80 |
| pushable | 26.31% | 28.06% | +1.75 | 26.06% | 28.18% | +2.12 |
| pull | 3.89% | 2.89% | -1.00 | 1.60% | 1.43% | -0.16 |
| listen | 52.49% | 53.49% | +1.00 | 45.97% | 45.64% | -0.33 |
| wear | 36.27% | 36.66% | +0.39 | 37.22% | 36.93% | -0.29 |
| press | 33.75% | 39.45% | +5.71 | 32.46% | 29.99% | -2.47 |
| cut | 59.16% | 60.90% | +1.74 | 56.65% | 58.10% | +1.45 |
| stab | 39.75% | 39.99% | +0.24 | 40.48% | 40.59% | +0.10 |

The largest partial-view losses are `move` (−6.30 pp) and `openable` (−4.08 pp); larger gains include `press` (+5.71 pp) and `layable` (+4.75 pp). The largest full-shape losses include `displaY` (−10.80 pp) and `move` (−10.36 pp). A single global decision change affects actions unevenly. These diagnostics can motivate a separately declared training-only follow-up, but must not be used to tune this validation result and retain the E20 identity.

## Verification and provenance

- Partial evaluation: 2,285 objects, 9,140 views and 18,718,720 points. Full-shape control: the same 2,285 objects, 2,285 inputs and 4,679,680 points.
- Both use the same frozen partial-trained checkpoint, canonical names, geometry implementation, audit, seed and T4 environment. The full-shape input setting is a control, not a separately optimized model.
- The packaged calibration and confirmation JSONs are byte-identical to the previously verified T4 development records; their hash chain and b=0.75 lock are intact. No validation scalar selection occurred.
- Input identities, checkpoint and source/helper hashes match expected records. The baseline count arrays match the verified E19 canonical baseline exactly for every object and class in both input settings.
- I recomputed every baseline and adjusted point prediction from cached margins, foreground slots and labels, then verified paired counts, metrics, per-action tables, negative eligibility and both 2,000-draw intervals. All agree. Uploaded helper code was read as evidence and not executed.
- The same 14 contradictory object/action pairs are retained for localization and excluded only from action-negative alarm denominators. All cached eligibility masks agree with E19 label-audit v2.

## Which ZIP is the final evidence?

Keep **T14-E20-Validation-20261114-201924-evidence-204613.zip** as the complete snapshot. The ZIP ending `204602` has identical files and results; these are duplicate exports, not independent repeats. The ZIP ending `203731` contains completed partial validation but no full control. The ZIP ending `202813` contains only smoke checks. All originals have been archived.

## Research conclusion and next work

Use this conclusion: **“A training-selected global background-margin adjustment substantially reduced false positives. Its partial-view mIoU change was small and uncertain, while full-shape localization deteriorated. The proposed joint validation criterion was not met.”**

Keep E19 and E20 as completed experiments, including the development-to-validation gap. The next reporting step is representative point-cloud figures and a discussion of class-specific losses, missing regions, and retained/rejected false positives. The new caches contain predicted class slots, margins, labels and object offsets; reconstruct point coordinates from the hash-matched source dataset for such figures. Diagnostic object-level foreground micro-IoUs are saved only to help select gains and regressions; they are not the primary pooled macro metric.

If pursuing a new method, write a separate protocol and fit it using training/development data. Do not sweep new biases on this validation cache to select a winner and call it the locked E20. Any future result on this previously examined validation remains exploratory. An independent external/unused evaluation would be needed for a stronger generalization claim.

## Limits

There is one inference seed. Object-bootstrap intervals measure variation over objects, not independent model or sampling runs. Earlier validation results motivated E20, and the development subsets were category-balanced official-training objects potentially seen during checkpoint training. The transfer gap does not by itself establish its cause. Full/partial differences with a partial-trained checkpoint do not isolate occlusion causally. The 19-class metric is secondary; changing the primary metric after seeing results would not rescue the predeclared criterion. Annotation-negative is not independently verified physical impossibility.

Evidence archive: /Users/yaminmyataung/Documents/ChatGPT/3D Vision Research/research_archive/2026-11-15/E20_colab_T4_validation. Machine-readable checks: /Users/yaminmyataung/Documents/ChatGPT/3D Vision Research/output/e20/E20_Full_Validation_Verification.json. Source ZIPs and earlier development results are preserved unchanged.
