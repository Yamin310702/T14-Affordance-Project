# E19 T4 results: verified analysis

Both full validation runs completed on a Tesla T4 under **E19 label-audit v2**. Canonical label names produced substantially higher localization IoU than either paraphrase strategy. Paraphrases reduced most negative-object alarm estimates, but also sharply reduced foreground predictions and recall. These results do not meet the joint goal of higher mIoU and fewer false alarms.

## Main localization results

The primary measure is global point-pooled per-action IoU, macro-averaged over the **18 action classes**, excluding `none`. All 18 actions are defined in every full-run condition. These are recorded model results, not paper-reported benchmark scores.

| Condition | Partial views: mIoU | Full-shape control: mIoU |
| --- | ---: | ---: |
| A · Canonical names | 40.29% | 35.05% |
| B · One fixed paraphrase | 16.09% | 10.68% |
| C · Average of three maps | 16.52% | 11.71% |

| Contrast | Partial: difference [95% interval] | Full control: difference [95% interval] |
| --- | ---: | ---: |
| B − A | -24.20 pp [-25.66, -22.29] | -24.37 pp [-26.14, -22.25] |
| C − A | -23.77 pp [-25.17, -21.68] | -23.33 pp [-24.96, -21.15] |

Intervals use 2,000 paired resamples of whole objects, carrying all their views together and recomputing pooled IoU. Both C−A intervals lie below zero. C is descriptively above B by 0.43 pp on partial views and 1.04 pp on full inputs, but this does not recover the canonical baseline; no C−B interval was predeclared or computed here.

## What the lower false alarms mean

The protocol reports two measures per action on eligible annotation-negative objects: (1) the fraction with at least one predicted action point and (2) the mean fraction of points assigned that action. An eligible negative has no full-shape positive and no contradictory partial-view positive. These are annotation-relative errors, not verified physical action impossibility.

The following are **additional descriptive summaries**: an unweighted average of the 18 per-action rates. They have no newly computed aggregate confidence interval. Per-action rates, denominators and paired intervals remain the primary alarm evidence in the result files.

| Input / condition | Macro action any-point alarm rate | Macro action FP point fraction |
| --- | ---: | ---: |
| partial / A | 2.523% | 0.2258% |
| partial / B | 0.398% | 0.0178% |
| partial / C | 0.369% | 0.0225% |
| full / A | 1.998% | 0.2257% |
| full / B | 0.187% | 0.0060% |
| full / C | 0.165% | 0.0096% |

Alarm reductions are not uniform for every action and measure. For example, the full-control `stab` any-point alarm estimate increases slightly under C; its saved interval crosses zero. Do not describe the result as universally fewer alarms.

## Foreground suppression and missed regions

These additional diagnostics were derived directly from the saved TP/FP/FN arrays. “Any-foreground recall” counts an annotated foreground point as detected whenever it receives any foreground label, even if the action is wrong. “Background-point FPR” is the share of annotated `none` points assigned any foreground action. It differs from the negative-object action metrics above.

| Input / condition | All points predicted foreground | Any-foreground recall | Background-point FPR |
| --- | ---: | ---: | ---: |
| partial / A | 61.87% | 86.72% | 28.61% |
| partial / B | 12.05% | 20.34% | 0.94% |
| partial / C | 14.69% | 24.75% | 1.22% |
| full / A | 55.01% | 75.36% | 28.09% |
| full / B | 3.20% | 5.24% | 0.51% |
| full / C | 4.82% | 7.99% | 0.62% |

For partial views, A predicts foreground on 61.87% of points, compared with 14.69% for C. Any-foreground recall falls from 86.72% to 24.75%. This is consistent with much stronger background assignment accompanying lower alarms, rather than improved localization. Raw pointwise scores were not exported, so a specific internal scoring cause is not established.

## Per-action localization

Only `lift` has a higher IoU under C than A in each setting. The other 17 action IoUs are lower in each setting. These class differences are descriptive and do not have newly computed class-IoU intervals.

| Action | Partial A | Partial C | C−A (pp) | Full A | Full C | C−A (pp) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| grasp | 44.41% | 1.98% | -42.43 | 41.77% | 2.35% | -39.41 |
| contain | 39.68% | 0.00% | -39.68 | 36.92% | 0.00% | -36.92 |
| lift | 14.16% | 16.77% | +2.61 | 13.26% | 23.40% | +10.14 |
| openable | 27.36% | 2.65% | -24.71 | 20.24% | 2.26% | -17.98 |
| layable | 39.03% | 3.22% | -35.82 | 36.04% | 0.65% | -35.39 |
| sittable | 57.98% | 45.05% | -12.93 | 53.78% | 25.13% | -28.65 |
| support | 55.81% | 45.80% | -10.00 | 46.31% | 9.79% | -36.52 |
| wrap_grasp | 42.24% | 5.59% | -36.65 | 38.66% | 5.31% | -33.35 |
| pourable | 43.86% | 0.00% | -43.86 | 33.08% | 0.00% | -33.08 |
| move | 48.67% | 0.00% | -48.67 | 42.31% | 0.00% | -42.31 |
| displaY | 60.38% | 32.47% | -27.91 | 28.04% | 0.71% | -27.33 |
| pushable | 26.31% | 0.00% | -26.31 | 26.06% | 0.00% | -26.06 |
| pull | 3.89% | 0.10% | -3.79 | 1.60% | 0.00% | -1.60 |
| listen | 52.49% | 48.08% | -4.41 | 45.97% | 45.67% | -0.30 |
| wear | 36.27% | 9.96% | -26.31 | 37.22% | 7.21% | -30.01 |
| press | 33.75% | 0.01% | -33.74 | 32.46% | 0.00% | -32.46 |
| cut | 59.16% | 48.15% | -11.02 | 56.65% | 49.66% | -6.98 |
| stab | 39.75% | 37.50% | -2.26 | 40.48% | 38.70% | -1.78 |

## Evidence and reproducibility checks

- Full partial-view run: 2,285 objects, 9,140 views, 18,718,720 points.
- Full-shape control: the same 2,285 object IDs, 2,285 inputs, 4,679,680 points.
- Same frozen partial-trained checkpoint, fixed prompts, runner, geometry helper, dataset identities and audit eligibility in both input settings. No full-trained checkpoint is used in this control.
- Every packaged code hash matches the saved manifest, and prompts match the prewritten E19 file. Saved input hashes match the expected Mac asset identities. Large input files are excluded from the ZIP; they were not independently rehashed on the remote machine during this analysis.
- I recomputed all aggregate mIoUs and all saved paired mIoU intervals from object counts. I checked every per-object TP/FP/FN row, negative-object point fraction/alarm row, and recomputed every saved per-action alarm interval. All checks agree.
- The CUDA native-forward check reports identical canonical argmax labels, with maximum probability difference 3.58e−7 on the checked object. This verifies that checked path, not the full semantic equivalence of every paraphrase.
- The label audit records 14 conflicting pairs on 14 objects: support 8, openable 4, pull 1, wrap_grasp 1. Each remains in localization; only the pair is excluded from alarm denominators, identically across A/B/C and both inputs. The amendment is disclosed in the packaged protocol.
- Recorded evaluation-loop times are about 8.74 minutes for partial and 7.15 minutes for full. These include collection/metric work, exclude later bootstrap processing, and are not isolated forward latency or end-to-end runtime.

## Which ZIP to keep

Use **T14-E19-20261114-175818-labelaudit-v2-190953-evidence-192858.zip** as the complete evidence snapshot. The preceding v2 ZIP ending `192850` has identical result files; the later snapshot adds a final summary log. They are exports of the same experiment, not independent repeated trials. The v2 ZIP ending `192101` contains the completed partial run but no full control. The original ZIP ending `190953` preserves the failed pre-amendment partial attempt; the original ending `185632` contains only smoke checks. Keep these as provenance, not additional benchmark trials.

## What to do next

1. Close E19 as a completed exploratory comparison. Keep A as the reference strategy for this study. Do not select improved phrases from this validation set and relabel them as the original frozen E19.
2. In the report, state that these fixed paraphrases and their three-map average did not improve mIoU, despite reduced alarm estimates. This is an informative negative result about this particular protocol, not proof that every prompt ensemble fails.
3. If pursuing the joint goal in a later experiment, define a separate development-only calibration study with a locked localization/false-alarm criterion. Fit choices on training/development objects, freeze them, and disclose reused validation at evaluation. Do not silently tune the current results.
4. If qualitative figures are needed, first add a separate diagnostic export of pointwise predictions/coordinates. They cannot be reconstructed from per-object count tables alone.

## Interpretation limits

These data were examined in E01–E18, so E19 remains exploratory reused validation. The 18-action metric and label-aligned canonical vocabulary differ from older replacement-name 19-class baseline rows; the change from approximately 12% in those rows to 40.29% here is not an E19 method improvement. Both inputs use a partial-trained checkpoint, so partial/full differences do not isolate the causal effect of missing geometry. There is one recorded T4 seed/run: object-bootstrap intervals measure object-resampling uncertainty, not variability across independent training or inference seeds. No AUC, raw probability-map analysis, or unseen-category generalization is established.

Verified evidence: /Users/yaminmyataung/Documents/ChatGPT/3D Vision Research/research_archive/2026-11-15/E19_colab_T4_labelaudit_v2/evidence. Machine-readable checks: /Users/yaminmyataung/Documents/ChatGPT/3D Vision Research/output/e19/E19_T4_Verification.json. The supplied ZIPs were read as evidence; their helper code was not executed by this analysis.
